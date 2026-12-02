import ssl
import time
import urllib.request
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
        self.prev_nose = None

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
                    lm = results.face_landmarks[0]
                    gaze = self._compute_gaze_away(lm)
                    tension = self._compute_lip_tension(lm)
                    freeze = self._compute_head_freeze(lm)

                    status = (
                        f"GazeAway: {gaze:.2f} | "
                        f"LipTension: {tension:.2f} | "
                        f"HeadFreeze: {freeze:.2f}"
                    )
                    print(status)
                    cv2.putText(
                        frame, status, (20, 40),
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
