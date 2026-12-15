import asyncio
from contextlib import asynccontextmanager
import json
import threading
import time
from typing import Set
from uuid import uuid4

import cv2
import mediapipe as mp
import numpy as np
from fastapi import BackgroundTasks, FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

from sensors.vision import VisionSensor
from sensors.audio import AudioSensor, NO_SPEECH_YET_SEC
from sensors.transcriber import LiveTranscriber
from sensors.capture import MediaCaptureSource
from core.calibrator import BaselineCalibrator, SPEECH_WINDOW_SEC
from core.agent import SubtellAgent
from core.storage import CloudStorage

# Only the HUD's own page may read responses, so other websites can't read your call history.
HUD_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]

# A cup in front of the mouth makes lip tension jump. Ignore the jump for about 1s,
# then accept it, so a mouth that really changed is never ignored for good.
MAX_OCCLUDED_FRAMES = 10


class SubtellEngine:
    def __init__(self, initial_mode: str = "solo"):
        self.mode = initial_mode
        self.source_lock = threading.Lock()
        self.capture = MediaCaptureSource(mode=initial_mode)

        self.vision = VisionSensor(target_fps=10)
        self.audio = AudioSensor(sample_rate=16000, chunk_duration=1.0)
        self.transcriber = LiveTranscriber(model_size="tiny.en")
        self.calibrator = BaselineCalibrator(warmup_samples=15)
        self.agent = SubtellAgent(friction_threshold=62, cooldown_sec=30)
        self.storage = CloudStorage()

        self.running = False
        self.clients: Set[WebSocket] = set()
        self.session_id = str(uuid4())
        self.session_events = []

        self.vision_thread = None
        self.audio_thread = None

        self._clear_vision_state()
        self._clear_audio_state()
        self.latest_transcript = ""

    def _clear_vision_state(self):
        self.vision.reset()
        self.latest_vision = {}  # empty = no face in view
        self.prev_tension = None
        self.occluded_frames = 0

    def _steady_tension(self, tension: float) -> float:
        """Coffee/cup occlusion guard."""
        prev = self.prev_tension
        if prev is not None and abs(tension - prev) > 0.65 and self.occluded_frames < MAX_OCCLUDED_FRAMES:
            self.occluded_frames += 1
            return prev
        self.occluded_frames = 0
        self.prev_tension = tension
        return tension

    def _clear_audio_state(self):
        self.audio.reset()
        self.latest_audio = {
            "is_speaking": False,
            "silence_gap_sec": NO_SPEECH_YET_SEC,
            "pitch_hz": 0.0,
        }

    def switch_mode(self, new_mode: str):
        if new_mode not in ("solo", "call"):
            raise ValueError("Mode must be 'solo' or 'call'")
        if new_mode == self.mode:
            return

        with self.source_lock:
            self.capture.release()
            self.capture = MediaCaptureSource(mode=new_mode)
            self.mode = new_mode
            # Reset baseline memory because we are now observing a different person!
            self.calibrator = BaselineCalibrator(warmup_samples=15)
            self._clear_vision_state()
            self._clear_audio_state()
            self.latest_transcript = ""
            print(f"🔄 Switched capture mode to: {new_mode.upper()}")

    def reset_session(self):
        """Start a fresh call: forget recorded moments, the learned baseline and recent words."""
        with self.source_lock:
            self.session_id = str(uuid4())
            self.session_events = []
            self.calibrator = BaselineCalibrator(warmup_samples=15)
            self._clear_vision_state()
            self._clear_audio_state()
            self.latest_transcript = ""
            if hasattr(self.transcriber, "recent_phrases"):
                self.transcriber.recent_phrases.clear()
            self.agent.reset()
        print("🧹 Session reset — ready for a new call.")

    def _vision_worker(self):
        while self.running:
            loop_start = time.time()
            with self.source_lock:
                frame = self.capture.read_video_frame()

            if frame is None:
                time.sleep(0.05)
                continue

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            timestamp_ms = int((time.time() - self.vision.start_time) * 1000)
            results = self.vision.face_landmarker.detect_for_video(mp_image, timestamp_ms)

            if results.face_landmarks:
                cues = self.vision.analyze(results.face_landmarks[0])
                cues["tension"] = self._steady_tension(cues["tension"])
                # gaze, tension, freeze, brow_pinch, blink_burst
                self.latest_vision = cues
            else:
                self.latest_vision = {}  # don't keep scoring the last expression we saw

            elapsed = time.time() - loop_start
            if elapsed < self.vision.frame_interval:
                time.sleep(self.vision.frame_interval - elapsed)

    def _audio_worker(self):
        audio_buffer = []
        while self.running:
            try:
                with self.source_lock:
                    capture_ref = self.capture

                chunk = capture_ref.read_audio_chunk(
                    num_samples=self.audio.chunk_samples,
                    sample_rate=self.audio.sample_rate,
                )
                if not self.running:
                    break

                self.latest_audio = self.audio.analyze_chunk(chunk)

                audio_buffer.append(chunk)
                if len(audio_buffer) >= 2:
                    combined = np.concatenate(audio_buffer)
                    audio_buffer.clear()
                    self.latest_transcript = self.transcriber.transcribe_chunk(combined)
            except Exception as e:
                if self.running:
                    print(f"[Audio Worker Warning] {e}")
                time.sleep(0.2)

    async def broadcast(self, payload: dict):
        dead = set()
        msg = json.dumps(payload)
        for ws in self.clients:
            try:
                await ws.send_text(msg)
            except Exception:
                dead.add(ws)
        self.clients -= dead

    async def fusion_loop(self):
        while self.running:
            await asyncio.sleep(0.5)

            face = self.latest_vision
            pitch = self.latest_audio["pitch_hz"]
            pause = self.latest_audio["silence_gap_sec"]

            self.calibrator.update(face, pitch)
            status = self.calibrator.get_spike_scores(face, pitch, pause)

            nudge_payload = None
            if status["calibrated"]:
                if pause <= SPEECH_WINDOW_SEC:  # never nudge while the person is just listening
                    transcript = self.latest_transcript
                    # Run the (blocking) LLM call off the event loop so the WebSocket and
                    # HTTP endpoints stay responsive while Groq is thinking.
                    decision = await asyncio.to_thread(
                        self.agent.evaluate,
                        friction_score=status["friction_score"],
                        spikes=status["spikes"],
                        transcript=transcript,
                        mode=self.mode,
                    )
                    if decision:
                        event = {
                            "timestamp": time.strftime("%H:%M:%S"),
                            "mode": self.mode,
                            "friction_score": status["friction_score"],
                            "said": transcript[-160:],
                            **decision,
                        }
                        self.session_events.append(event)
                        nudge_payload = event
                        print(f"\n🚨 LIVE NUDGE [{self.mode.upper()}]: {decision['nudge']} ({decision['reason']})\n")

            await self.broadcast({
                "type": "telemetry",
                "mode": self.mode,
                "calibrated": status["calibrated"],
                "progress": status.get("progress", "ready"),
                "friction_score": status["friction_score"],
                "nudge": nudge_payload,
            })

    def start(self):
        if self.running:
            return
        self.running = True
        self.session_events = []
        self.vision_thread = threading.Thread(target=self._vision_worker, daemon=True)
        self.audio_thread = threading.Thread(target=self._audio_worker, daemon=True)
        self.vision_thread.start()
        self.audio_thread.start()
        print(f"🚀 Subtell Engine LIVE in [{self.mode.upper()}] mode")

    def stop(self):
        self.running = False
        if self.vision_thread and self.vision_thread.is_alive():
            self.vision_thread.join(timeout=1.5)
        with self.source_lock:
            self.capture.release()
        self.vision.face_landmarker.close()
        print("🛑 Subtell Engine stopped.")


engine = SubtellEngine(initial_mode="solo")


@asynccontextmanager
async def lifespan(app: FastAPI):
    engine.start()
    fusion_task = asyncio.create_task(engine.fusion_loop())
    yield
    engine.stop()
    fusion_task.cancel()


app = FastAPI(title="Subtell Local Multimodal Engine", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=HUD_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/mode/{new_mode}")
def set_mode(new_mode: str):
    try:
        engine.switch_mode(new_mode)
        return {"status": "ok", "mode": engine.mode}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/debrief")
def debrief(background: BackgroundTasks):
    # Plain `def` -> FastAPI runs it in a worker thread, so the Groq call doesn't block telemetry.
    session_id, mode = engine.session_id, engine.mode
    result = engine.agent.generate_debrief(list(engine.session_events))
    # Saved after the response is sent, so a slow or missing cloud never delays the summary.
    background.add_task(engine.storage.save_debrief, session_id, mode, result)
    return result


@app.get("/history")
def history(limit: int = Query(20, ge=1, le=100)):
    return engine.storage.get_history(limit)


@app.post("/reset")
def reset():
    engine.reset_session()
    return {"status": "ok", "mode": engine.mode}


@app.get("/health")
def health():
    return {"status": "running", "mode": engine.mode, "events_recorded": len(engine.session_events)}


@app.get("/summary")
def get_summary():
    return {"total_nudges": len(engine.session_events), "events": engine.session_events}


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    engine.clients.add(websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        engine.clients.discard(websocket)


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
