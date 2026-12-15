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

# --- Lips ---
LIPS_APART_RATIO = 0.08     # inner-lip gap / inner-lip width: above this the mouth is open
LIP_SMOOTHING_SEC = 0.35    # saying "m", "b" or "p" presses the lips for less than 0.1s
OCCLUSION_JUMP = 0.65       # a cup in front of the mouth makes the reading jump...
OCCLUSION_HOLD_SEC = 1.0    # ...so ignore such a jump for up to this long

# --- Brow pinch: inner-brow gap divided by the distance between the outer eye corners ---
# A relaxed face measures roughly 0.33 and a lowered, pinched brow roughly 0.30.
BROW_GAP_PINCHED = 0.20     # scores 1.0
BROW_GAP_WIDE = 0.40        # scores 0.0

# --- Gaze: an eye opening is about 30mm wide and the eyeball's radius about 12mm ---
EYE_WIDTH_PER_RADIUS = 2.5

# --- Head turned away ---
# Seen from the side, every distance on the face is distorted, so one head turn would look like
# several cues. The nose tip then leaves the middle of the line between the eyes (0.5 = facing
# the camera). 0.32 off-centre is a turn of roughly 40 degrees.
TURNED_NOSE_OFFSET = 0.32
TURNED_GAZE_DEG = 30.0

# --- Blinks ---
# EAR is compared with the person's own open eyes, because open-eye EAR varies a lot
# between people. The eyeBlink blendshapes are the second opinion.
LEFT_EYE = (33, 160, 158, 133, 153, 144)
RIGHT_EYE = (362, 385, 387, 263, 373, 380)
EYE_CLOSED_AT = 0.45        # 0 = fully open, 1 = fully closed
EYE_REOPENED_AT = 0.30
MAX_BLINK_SEC = 0.6         # longer than this is looking down or resting the eyes
BLINK_WINDOW_SEC = 3.0
NORMAL_BLINKS = 2           # up to 2 blinks in 3s is ordinary and scores 0.0
BURST_BLINKS = 4            # 4 or more in 3s scores 1.0

HEAD_SMOOTHING_SEC = 0.4


def _ensure_model() -> Path:
    if not MODEL_PATH.exists():
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading face landmarker model to {MODEL_PATH} ...")
        ssl_ctx = ssl.create_default_context(cafile=certifi.where())
        with urllib.request.urlopen(MODEL_URL, context=ssl_ctx) as resp:
            MODEL_PATH.write_bytes(resp.read())
    return MODEL_PATH


def _mean_since(history: deque, oldest: float) -> float:
    while history and history[0][0] < oldest:
        history.popleft()
    return float(np.mean([value for _, value in history])) if history else 0.0


class FaceMetrics:
    """The geometry and timing behind each facial cue. Needs no camera or model."""

    def __init__(self, target_fps: int = 15):
        self.target_fps = target_fps
        self._lock = threading.Lock()
        self.reset()

    def reset(self):
        """Forget movement and blink history (new call, or a different person being observed)."""
        with self._lock:
            self.last_time = None
            self.last_nose = None
            self.speeds = deque()
            self.lip_readings = deque()
            self.last_press = None
            self.jump_since = None
            self.ear_history = deque(maxlen=self.target_fps * 4)
            self.eyes_closed_since = None
            self.blink_times = deque()
            self.last_gaze = (0.0, 0.0)

    def analyze(self, landmarks, blendshapes: dict, aspect: float, timestamp: float) -> dict:
        """
        All readings for one frame. Call once per frame, in order.
        `aspect` is frame width / height: landmarks are scaled to 0-1 on both axes, so
        comparing a height with a width is only correct after undoing that.
        """
        points = np.array([(lm.x * aspect, lm.y) for lm in landmarks])
        with self._lock:
            eye_span = float(np.linalg.norm(points[33] - points[263])) + 1e-6
            # A long gap (face left the view) makes frame-to-frame comparisons meaningless
            if self.last_time is not None and timestamp - self.last_time > 0.5:
                self.last_nose, self.eyes_closed_since = None, None
                self.speeds.clear()
                self.lip_readings.clear()

            nose_offset = self._nose_offset(points)
            if abs(nose_offset) > TURNED_NOSE_OFFSET:
                # Turning away is one cue: looking away. Nothing else is measurable.
                self.last_time = None
                self.last_nose, self.eyes_closed_since = None, None
                self.speeds.clear()
                self.lip_readings.clear()
                return {
                    "timestamp": timestamp,
                    "face_turned": True,
                    "gaze_x": float(np.copysign(TURNED_GAZE_DEG, nose_offset)),
                    "gaze_y": self.last_gaze[1],
                }

            blinks, eyes_closed = self._blinks(points, blendshapes, timestamp)
            if not eyes_closed:  # a closing lid drags the iris points along
                self.last_gaze = self._gaze_angles(points)
            reading = {
                "timestamp": timestamp,
                "face_turned": False,
                "lip_press": self._lip_press(points, blendshapes, timestamp),
                "lip_thickness": self._lip_thickness(points, eye_span),
                "lips_closed": self._lip_gap_ratio(points) < LIPS_APART_RATIO / 2,
                "gaze_x": self.last_gaze[0],
                "gaze_y": self.last_gaze[1],
                "blinks_3s": blinks,
                "blink_burst": float(np.clip(
                    (blinks - NORMAL_BLINKS) / (BURST_BLINKS - NORMAL_BLINKS), 0.0, 1.0)),
                "head_speed": self._head_speed(points, eye_span, timestamp),
                "brow_pinch": self._brow_pinch(points, eye_span),
            }
            self.last_time = timestamp
            return reading

    @staticmethod
    def _distance(points, a: int, b: int) -> float:
        return float(np.linalg.norm(points[a] - points[b]))

    @staticmethod
    def _nose_offset(points) -> float:
        eye_line = points[263] - points[33]
        return float(np.dot(points[1] - points[33], eye_line) / (np.dot(eye_line, eye_line) + 1e-9)) - 0.5

    # ---- Lips
    def _lip_gap_ratio(self, points) -> float:
        return self._distance(points, 13, 14) / (self._distance(points, 78, 308) + 1e-6)

    def _lip_thickness(self, points, eye_span: float) -> float:
        return (self._distance(points, 0, 13) + self._distance(points, 14, 17)) / eye_span

    def _lip_press(self, points, blendshapes: dict, now: float) -> float:
        """Closed lips alone are just a resting mouth. Pressing needs the blendshapes to agree."""
        closed = float(np.clip(1.0 - self._lip_gap_ratio(points) / LIPS_APART_RATIO, 0.0, 1.0))
        press = (blendshapes.get("mouthPressLeft", 0.0) + blendshapes.get("mouthPressRight", 0.0)) / 2
        value = closed * press

        if self.last_press is not None and abs(value - self.last_press) > OCCLUSION_JUMP:
            self.jump_since = self.jump_since or now
            if now - self.jump_since < OCCLUSION_HOLD_SEC:
                value = self.last_press
            else:
                self.jump_since = None
        else:
            self.jump_since = None
        self.last_press = value
        self.lip_readings.append((now, value))
        return _mean_since(self.lip_readings, now - LIP_SMOOTHING_SEC)

    # ---- Eyes
    def _gaze_angles(self, points):
        """
        Degrees the eyes are turned sideways and up/down, relative to the eye corners.
        Averaging both eyes cancels their mirrored shape: looking at the camera gives about 0.
        """
        offsets = []
        for left, right, iris in ((33, 133, 468), (362, 263, 473)):
            along = points[right] - points[left]
            width = float(np.linalg.norm(along)) + 1e-6
            along = along / width
            across = np.array([-along[1], along[0]])
            shift = points[iris] - (points[left] + points[right]) / 2
            offsets.append((np.dot(shift, along) / width, np.dot(shift, across) / width))
        sideways, vertical = np.mean(offsets, axis=0) * EYE_WIDTH_PER_RADIUS
        return (
            float(np.degrees(np.arcsin(np.clip(sideways, -1, 1)))),
            float(np.degrees(np.arcsin(np.clip(vertical, -1, 1)))),
        )

    def _eye_aspect_ratio(self, points, eye) -> float:
        outer, top_1, top_2, inner, bottom_2, bottom_1 = eye
        height = self._distance(points, top_1, bottom_1) + self._distance(points, top_2, bottom_2)
        return height / (2.0 * self._distance(points, outer, inner) + 1e-6)

    def _blinks(self, points, blendshapes: dict, now: float):
        """(blinks in the last 3s, whether the eyes are closed right now)"""
        ear = (self._eye_aspect_ratio(points, LEFT_EYE) + self._eye_aspect_ratio(points, RIGHT_EYE)) / 2
        self.ear_history.append(ear)
        closed = False
        if len(self.ear_history) >= self.target_fps:  # about 1s to learn what "open" looks like
            # The upper quartile stays at the open-eye level even while the person blinks a lot
            open_ear = float(np.percentile(self.ear_history, 75)) + 1e-6
            by_shape = float(np.clip((1.0 - ear / open_ear) / 0.6, 0.0, 1.0))
            by_model = (blendshapes.get("eyeBlinkLeft", 0.0) + blendshapes.get("eyeBlinkRight", 0.0)) / 2
            closure = (by_shape + by_model) / 2
            if self.eyes_closed_since is None:
                if closure > EYE_CLOSED_AT:
                    self.eyes_closed_since = now
            elif closure < EYE_REOPENED_AT:
                if now - self.eyes_closed_since <= MAX_BLINK_SEC:
                    self.blink_times.append(now)
                self.eyes_closed_since = None
            closed = self.eyes_closed_since is not None
        while self.blink_times and now - self.blink_times[0] > BLINK_WINDOW_SEC:
            self.blink_times.popleft()
        return len(self.blink_times), closed

    # ---- Head and brow
    def _head_speed(self, points, eye_span: float, now: float) -> float:
        """Nose-tip speed in eye-spans per second, so distance to the camera doesn't matter."""
        nose = points[1]
        if self.last_nose is not None and now > self.last_time:
            speed = float(np.linalg.norm(nose - self.last_nose)) / eye_span / (now - self.last_time)
            self.speeds.append((now, speed))
        self.last_nose = nose
        return _mean_since(self.speeds, now - HEAD_SMOOTHING_SEC)

    def _brow_pinch(self, points, eye_span: float) -> float:
        """Inner eyebrows drawn together (worry or doubt)."""
        gap = self._distance(points, 107, 336) / eye_span
        return float(np.clip((BROW_GAP_WIDE - gap) / (BROW_GAP_WIDE - BROW_GAP_PINCHED), 0.0, 1.0))


class VisionSensor:
    def __init__(self, target_fps: int = 15):
        self.frame_interval = 1.0 / target_fps
        self.metrics = FaceMetrics(target_fps)
        options = mp_vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(_ensure_model())),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.6,
            min_face_presence_confidence=0.6,
            min_tracking_confidence=0.6,
            output_face_blendshapes=True,
        )
        self.face_landmarker = mp_vision.FaceLandmarker.create_from_options(options)
        self.start_time = time.monotonic()

    def reset(self):
        self.metrics.reset()

    def read_frame(self, frame, timestamp: float) -> dict:
        """Facial readings for one BGR frame taken at `timestamp`, or {} when no face is visible."""
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        video_ms = int((time.monotonic() - self.start_time) * 1000)
        found = self.face_landmarker.detect_for_video(image, video_ms)
        if not found.face_landmarks:
            return {}
        blendshapes = {}
        if found.face_blendshapes:
            blendshapes = {shape.category_name: shape.score for shape in found.face_blendshapes[0]}
        height, width = frame.shape[:2]
        return self.metrics.analyze(found.face_landmarks[0], blendshapes, width / height, timestamp)

    def run_webcam_test(self):
        cap = cv2.VideoCapture(0)
        print("🎥 Vision Sensor active! Look at your camera. Press 'q' on the video window to stop.")

        try:
            while cap.isOpened():
                loop_start = time.time()
                ret, frame = cap.read()
                if not ret:
                    break

                reading = self.read_frame(frame, time.time())
                reading.pop("timestamp", None)
                if reading:
                    print(" | ".join(f"{name}: {float(value):.2f}" for name, value in reading.items()))
                for row, (name, value) in enumerate(reading.items()):
                    cv2.putText(
                        frame, f"{name}: {float(value):.2f}", (20, 40 + row * 30),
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
    VisionSensor().run_webcam_test()
