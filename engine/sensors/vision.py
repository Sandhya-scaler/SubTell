import ssl
import threading
import time
import urllib.request
from collections import deque
from pathlib import Path

import certifi
import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision as mp_vision

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "face_landmarker.task"

# --- Brow pinch: inner-brow gap divided by the distance between the outer eye corners ---
# A relaxed face measures roughly 0.33 and a lowered, pinched brow roughly 0.30.
BROW_GAP_PINCHED = 0.20  # scores 1.0
BROW_GAP_WIDE = 0.40     # scores 0.0

# --- Blinks: Eye Aspect Ratio (EAR) compared with the person's own open eyes ---
# Open-eye EAR differs a lot between people, so a fixed cut-off would not work for everyone.
LEFT_EYE = (33, 160, 158, 133, 153, 144)
RIGHT_EYE = (362, 385, 387, 263, 373, 380)
EYE_CLOSED_RATIO = 0.70     # below 70% of open-eye EAR = closed
EYE_REOPENED_RATIO = 0.80   # back above 80% = open again
MAX_BLINK_SEC = 0.6         # longer than this is looking down or resting the eyes
BLINK_WINDOW_SEC = 3.0
NORMAL_BLINKS = 2           # up to 2 blinks in 3s is ordinary and scores 0.0
BURST_BLINKS = 4            # 4 or more in 3s scores 1.0

FREEZE_SMOOTHING_FRAMES = 10  # about 1s: a freeze is sustained stillness, not one still frame


def _ensure_model() -> Path:
    if not MODEL_PATH.exists():
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading face landmarker model to {MODEL_PATH} ...")
        ssl_ctx = ssl.create_default_context(cafile=certifi.where())
        with urllib.request.urlopen(MODEL_URL, context=ssl_ctx) as resp:
            MODEL_PATH.write_bytes(resp.read())
    return MODEL_PATH


class VisionSensor:
    def __init__(self, target_fps: int = 10):
        self.target_fps = target_fps
        self.frame_interval = 1.0 / target_fps
        options = mp_vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(_ensure_model())),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.6,
            min_face_presence_confidence=0.6,
            min_tracking_confidence=0.6,
        )
        self.face_landmarker = mp_vision.FaceLandmarker.create_from_options(options)
        self.start_time = time.time()
        self._state_lock = threading.Lock()
        self.reset()

    def reset(self):
        """Forget movement and blink history (new call, or a different person being observed)."""
        with self._state_lock:
            self.prev_nose = None
            self.freeze_history = deque(maxlen=FREEZE_SMOOTHING_FRAMES)
            self.ear_history = deque(maxlen=self.target_fps * 4)
            self.eyes_closed_since = None
            self.blink_times = deque()

    def analyze(self, landmarks) -> dict:
        """All facial cues for one frame, each from 0.0 to 1.0. Call once per frame."""
        with self._state_lock:
            self.freeze_history.append(self._compute_head_freeze(landmarks))
            return {
                "gaze": self._compute_gaze_away(landmarks),
                "tension": self._compute_lip_tension(landmarks),
                "freeze": float(np.mean(self.freeze_history)),
                "brow_pinch": self._compute_brow_pinch(landmarks),
                "blink_burst": self._compute_blink_rate(landmarks),
            }

    def _compute_gaze_away(self, landmarks) -> float:
        outer = np.array([landmarks[33].x, landmarks[33].y])
        inner = np.array([landmarks[133].x, landmarks[133].y])
        iris = np.array([landmarks[468].x, landmarks[468].y])

        eye_width = np.linalg.norm(inner - outer) + 1e-6
        iris_pos = np.linalg.norm(iris - outer) / eye_width
        deviation = abs(iris_pos - 0.50)
        return float(np.clip(deviation / 0.25, 0.0, 1.0))

    def _compute_lip_tension(self, landmarks) -> float:
        left_corner = np.array([landmarks[61].x, landmarks[61].y])
        right_corner = np.array([landmarks[291].x, landmarks[291].y])
        top_lip = np.array([landmarks[13].x, landmarks[13].y])
        bottom_lip = np.array([landmarks[14].x, landmarks[14].y])

        mouth_width = np.linalg.norm(right_corner - left_corner) + 1e-6
        mouth_open = np.linalg.norm(bottom_lip - top_lip)
        ratio = mouth_open / mouth_width

        tension = 1.0 - np.clip(ratio / 0.12, 0.0, 1.0)
        return float(tension)

    def _compute_head_freeze(self, landmarks) -> float:
        nose = np.array([landmarks[1].x, landmarks[1].y])
        if self.prev_nose is None:
            self.prev_nose = nose
            return 0.0

        movement = np.linalg.norm(nose - self.prev_nose)
        self.prev_nose = nose
        freeze_score = 1.0 - np.clip(movement / 0.015, 0.0, 1.0)
        return float(freeze_score)

    @staticmethod
    def _distance(landmarks, a: int, b: int) -> float:
        return float(np.hypot(landmarks[a].x - landmarks[b].x, landmarks[a].y - landmarks[b].y))

    def _compute_brow_pinch(self, landmarks) -> float:
        """Inner eyebrows drawn together (worry or doubt), independent of distance to the camera."""
        eye_span = self._distance(landmarks, 33, 263) + 1e-6
        gap = self._distance(landmarks, 107, 336) / eye_span
        return float(np.clip((BROW_GAP_WIDE - gap) / (BROW_GAP_WIDE - BROW_GAP_PINCHED), 0.0, 1.0))

    def _eye_aspect_ratio(self, landmarks, eye) -> float:
        outer, top_1, top_2, inner, bottom_2, bottom_1 = eye
        height = self._distance(landmarks, top_1, bottom_1) + self._distance(landmarks, top_2, bottom_2)
        return height / (2.0 * self._distance(landmarks, outer, inner) + 1e-6)

    def _compute_blink_rate(self, landmarks) -> float:
        """Count blinks over the last 3 seconds and score sudden bursts. Ordinary blinking scores 0."""
        now = time.monotonic()
        ear = (self._eye_aspect_ratio(landmarks, LEFT_EYE) + self._eye_aspect_ratio(landmarks, RIGHT_EYE)) / 2.0
        self.ear_history.append(ear)

        if len(self.ear_history) >= self.target_fps:  # about 1s to learn what "open" looks like
            # The upper quartile stays at the open-eye level even while the person blinks a lot
            open_ear = float(np.percentile(self.ear_history, 75))
            if self.eyes_closed_since is None:
                if ear < open_ear * EYE_CLOSED_RATIO:
                    self.eyes_closed_since = now
            elif ear > open_ear * EYE_REOPENED_RATIO:
                if now - self.eyes_closed_since <= MAX_BLINK_SEC:
                    self.blink_times.append(now)
                self.eyes_closed_since = None

        while self.blink_times and now - self.blink_times[0] > BLINK_WINDOW_SEC:
            self.blink_times.popleft()
        return float(np.clip((len(self.blink_times) - NORMAL_BLINKS) / (BURST_BLINKS - NORMAL_BLINKS), 0.0, 1.0))

    def run_webcam_test(self):
        cap = cv2.VideoCapture(0)
        print("🎥 Vision Sensor active! Look at your camera. Press 'q' on the video window to stop.")

        try:
            while cap.isOpened():
                loop_start = time.time()
                ret, frame = cap.read()
                if not ret:
                    break

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                timestamp_ms = int((time.time() - self.start_time) * 1000)
                results = self.face_landmarker.detect_for_video(mp_image, timestamp_ms)

                if results.face_landmarks:
                    cues = self.analyze(results.face_landmarks[0])
                    print(" | ".join(f"{name}: {value:.2f}" for name, value in cues.items()))
                    for row, (name, value) in enumerate(cues.items()):
                        cv2.putText(
                            frame, f"{name}: {value:.2f}", (20, 40 + row * 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 180), 2
                        )

                cv2.imshow("Subtell - Vision Sensor", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

                elapsed = time.time() - loop_start
                if elapsed < self.frame_interval:
                    time.sleep(self.frame_interval - elapsed)
        finally:
            cap.release()
            cv2.destroyAllWindows()
            self.face_landmarker.close()


if __name__ == "__main__":
    sensor = VisionSensor(target_fps=10)
    sensor.run_webcam_test()
