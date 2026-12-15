import asyncio
from contextlib import asynccontextmanager
import json
import queue
import threading
import time
from typing import Set
from uuid import uuid4

import numpy as np
from fastapi import BackgroundTasks, FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

from sensors.vision import VisionSensor
from sensors.audio import AudioSensor, CHUNK_SEC, NO_SPEECH_YET_SEC
from sensors.transcriber import LiveTranscriber
from sensors.capture import MediaCaptureSource
from core.calibrator import BaselineCalibrator, SPEECH_WINDOW_SEC
from core.agent import SubtellAgent
from core.storage import CloudStorage

# Only the HUD's own page may read responses, so other websites can't read your call history.
HUD_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]

FUSION_TICK_SEC = 0.2
WHISPER_CHUNK_SEC = 2.0


class SubtellEngine:
    def __init__(self, initial_mode: str = "solo"):
        self.mode = initial_mode
        self.source_lock = threading.Lock()
        self.capture = MediaCaptureSource(mode=initial_mode)

        self.vision = VisionSensor(target_fps=15)
        self.audio = AudioSensor()
        self.transcriber = LiveTranscriber(model_size="tiny.en")
        self.agent = SubtellAgent(friction_threshold=62, cooldown_sec=30)
        self.storage = CloudStorage()

        self.running = False
        self.clients: Set[WebSocket] = set()
        self.session_id = str(uuid4())
        self.session_events = []

        self.vision_thread = None
        self.audio_thread = None
        self.transcript_thread = None
        self.whisper_queue = queue.Queue(maxsize=2)
        self._start_fresh()

    def _start_fresh(self):
        """Forget everything learned or heard so far. Anything still running for the old
        session notices that `self.calibrator` was replaced and drops its result."""
        self.calibrator = BaselineCalibrator(warmup_samples=15)
        self.vision.reset()
        self.latest_vision = {}  # empty = no face in view
        self.audio.reset()
        self.latest_audio = {
            "timestamp": time.time(),
            "is_speaking": False,
            "speech_start": None,
            "speech_end": None,
            "silence_gap_sec": NO_SPEECH_YET_SEC,
            "pitch_hz": 0.0,
            "volume": 0.0,
            "phrase": None,
        }
        self.whisper_buffer = []
        self.transcriber.recent_phrases.clear()
        self.latest_transcript = ""
        self.pending_nudge = None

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
            self._start_fresh()
            print(f"🔄 Switched capture mode to: {new_mode.upper()}")

    def reset_session(self):
        """Start a fresh call: forget recorded moments, the learned baseline and recent words."""
        with self.source_lock:
            self.session_id = str(uuid4())
            self.session_events = []
            self._start_fresh()
            self.agent.reset()
        print("🧹 Session reset — ready for a new call.")

    def _vision_worker(self):
        while self.running:
            loop_start = time.time()
            session = self.calibrator
            try:
                with self.source_lock:
                    frame = self.capture.read_video_frame()
                    frame_time = time.time()

                if frame is None:
                    time.sleep(0.05)
                    continue

                reading = self.vision.read_frame(frame, frame_time)
                if session is self.calibrator:
                    self.latest_vision = reading
            except Exception as e:
                if self.running:
                    print(f"[Vision Worker Warning] {e}")
                time.sleep(0.2)

            elapsed = time.time() - loop_start
            if elapsed < self.vision.frame_interval:
                time.sleep(self.vision.frame_interval - elapsed)

    def _audio_worker(self):
        """Reads 50ms chunks. Nothing slow may run here, or the pause timing would lag."""
        chunks_per_whisper = round(WHISPER_CHUNK_SEC / CHUNK_SEC)
        while self.running:
            try:
                with self.source_lock:
                    capture_ref = self.capture
                session = self.calibrator

                item = capture_ref.read_audio_chunk()
                if item is None:  # the source was just switched
                    time.sleep(0.02)
                    continue
                chunk, chunk_time = item
                voice = self.audio.analyze_chunk(chunk, chunk_time)
                if session is not self.calibrator:
                    continue
                self.latest_audio = voice

                buffer = self.whisper_buffer
                buffer.append(chunk)
                if len(buffer) >= chunks_per_whisper:
                    self.whisper_buffer = []
                    if self.whisper_queue.full():
                        self.whisper_queue.get_nowait()  # Whisper is behind: skip the oldest
                    self.whisper_queue.put_nowait((session, np.concatenate(buffer)))
            except Exception as e:
                if self.running:
                    print(f"[Audio Worker Warning] {e}")
                time.sleep(0.2)

    def _transcript_worker(self):
        while self.running:
            try:
                session, audio = self.whisper_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            if session is not self.calibrator:
                continue
            try:
                text = self.transcriber.transcribe_chunk(audio)
                if session is self.calibrator:
                    self.latest_transcript = text
                else:  # the call was reset while Whisper was busy
                    self.transcriber.recent_phrases.clear()
            except Exception as e:
                print(f"[Transcript Worker Warning] {e}")

    async def broadcast(self, payload: dict):
        dead = set()
        msg = json.dumps(payload)
        for ws in self.clients:
            try:
                await ws.send_text(msg)
            except Exception:
                dead.add(ws)
        self.clients -= dead

    async def _consider_nudge(self, session, status: dict):
        """Ask the agent about this moment. Runs on the side, so telemetry never waits for Groq."""
        transcript, mode = self.latest_transcript, self.mode
        try:
            decision = await asyncio.to_thread(
                self.agent.evaluate,
                friction_score=status["friction_score"],
                cues=status["cues"],
                independent_cues=status["independent_cues"],
                transcript=transcript,
                mode=mode,
            )
        except Exception as e:
            print(f"[Agent Warning] {e}")
            return
        if not decision or session is not self.calibrator:
            return
        event = {
            "timestamp": time.strftime("%H:%M:%S"),
            "mode": mode,
            "friction_score": status["friction_score"],
            "said": transcript[-160:],
            **decision,
        }
        self.session_events.append(event)
        self.pending_nudge = event
        print(f"\n🚨 LIVE NUDGE [{mode.upper()}]: {decision['nudge']} ({decision['reason']})\n")

    async def fusion_loop(self):
        nudge_task = None
        while self.running:
            await asyncio.sleep(FUSION_TICK_SEC)
            session, voice = self.calibrator, self.latest_audio
            try:
                status = session.process(time.time(), self.latest_vision, voice)
            except Exception as e:  # one bad reading must not stop the HUD for good
                print(f"[Fusion Warning] {e}")
                continue

            if (
                status["friction_score"] >= self.agent.friction_threshold
                and status["independent_cues"] >= 2
                and voice["silence_gap_sec"] <= SPEECH_WINDOW_SEC  # never while just listening
                and (nudge_task is None or nudge_task.done())
            ):
                nudge_task = asyncio.create_task(self._consider_nudge(session, status))

            nudge, self.pending_nudge = self.pending_nudge, None
            await self.broadcast({
                "type": "telemetry",
                "mode": self.mode,
                "calibrated": status["calibrated"],
                "progress": status.get("progress", "ready"),
                "friction_score": status["friction_score"],
                "nudge": nudge,
            })

    def start(self):
        if self.running:
            return
        self.running = True
        self.session_events = []
        self.vision_thread = threading.Thread(target=self._vision_worker, daemon=True)
        self.audio_thread = threading.Thread(target=self._audio_worker, daemon=True)
        self.transcript_thread = threading.Thread(target=self._transcript_worker, daemon=True)
        self.vision_thread.start()
        self.audio_thread.start()
        self.transcript_thread.start()
        print(f"🚀 Subtell Engine LIVE in [{self.mode.upper()}] mode")

    def stop(self):
        self.running = False
        if self.vision_thread and self.vision_thread.is_alive():
            self.vision_thread.join(timeout=1.5)
        with self.source_lock:
            self.capture.release()
        if self.audio_thread and self.audio_thread.is_alive():
            self.audio_thread.join(timeout=1.0)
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
