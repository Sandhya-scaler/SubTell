import cv2
import mss
import numpy as np
import sounddevice as sd


class MediaCaptureSource:
    """
    Abstraction layer that lets Subtell switch cleanly between:
    - 'solo': Local webcam + microphone (for solo testing)
    - 'call': Screen capture (Zoom/Meet window) + BlackHole virtual audio
    """

    def __init__(self, mode: str = "solo"):
        self.mode = mode
        self.cap = None
        self.sct = None
        self.audio_device_index = None

        if self.mode == "solo":
            self.cap = cv2.VideoCapture(0)
        elif self.mode == "call":
            self.sct = mss.mss()
            self.audio_device_index = self._find_blackhole_device()
        else:
            raise ValueError("Mode must be 'solo' or 'call'")

    def _find_blackhole_device(self):
        """Automatically finds BlackHole 2ch audio input index on macOS."""
        devices = sd.query_devices()
        for idx, dev in enumerate(devices):
            if "BlackHole" in dev["name"] and dev["max_input_channels"] > 0:
                print(f"🎧 Found macOS virtual audio device: {dev['name']} (index {idx})")
                return idx
        print("⚠️ BlackHole not found—falling back to default Mac microphone.")
        return None

    def read_video_frame(self):
        """Returns a BGR frame (same format as OpenCV) regardless of source."""
        if self.mode == "solo":
            if self.cap and self.cap.isOpened():
                ret, frame = self.cap.read()
                return frame if ret else None
            return None

        # 'call' mode: Grab the center region of the primary monitor where video calls sit
        monitor = self.sct.monitors[1]
        region = {
            "top": int(monitor["height"] * 0.15),
            "left": int(monitor["width"] * 0.15),
            "width": int(monitor["width"] * 0.70),
            "height": int(monitor["height"] * 0.70),
        }
        screenshot = np.array(self.sct.grab(region))
        # Convert BGRA (screen format) -> BGR (OpenCV/MediaPipe format)
        return cv2.cvtColor(screenshot, cv2.COLOR_BGRA2BGR)

    def read_audio_chunk(self, num_samples: int, sample_rate: int = 16000) -> np.ndarray:
        """Records 1 chunk from either mic ('solo') or Zoom/Meet output ('call')."""
        recording = sd.rec(
            num_samples,
            samplerate=sample_rate,
            channels=1,
            dtype="float32",
            device=self.audio_device_index,
        )
        sd.wait()
        return recording.flatten()

    def release(self):
        if self.cap:
            self.cap.release()
        if self.sct:
            self.sct.close()
