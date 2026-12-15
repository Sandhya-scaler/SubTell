import queue
import threading
import time

import cv2
import mss
import numpy as np
import sounddevice as sd

# Virtual "loopback" inputs that carry what you hear on a call, best match first.
LOOPBACK_DEVICE_NAMES = (
    "BlackHole",     # macOS
    "CABLE Output",  # Windows, VB-Audio Virtual Cable
    "Stereo Mix",    # Windows, built in on some sound cards
)


class MicrophoneStream:
    """
    One input stream that stays open and delivers a (samples, end time) pair every 50ms.
    Nothing is lost between chunks, unlike opening a new recording each time.
    """

    def __init__(self, device, sample_rate: int = 16000, chunk_samples: int = 800):
        self.device = device
        self.sample_rate = sample_rate
        self.chunk_samples = chunk_samples
        self.chunks = queue.Queue(maxsize=200)  # 10s, in case the reader is briefly busy
        self.stream = None
        self.closed = False
        self._lock = threading.Lock()

    def _on_audio(self, indata, frames, time_info, status):
        item = (indata[:, 0].copy(), time.time())
        try:
            self.chunks.put_nowait(item)
        except queue.Full:
            pass  # the reader is stuck: drop audio rather than grow without limit

    def _open(self):
        with self._lock:
            if self.closed or self.stream is not None:
                return
            stream = sd.InputStream(
                samplerate=self.sample_rate,
                blocksize=self.chunk_samples,
                channels=1,
                dtype="float32",
                device=self.device,
                callback=self._on_audio,
            )
            stream.start()
            self.stream = stream

    def _stop(self):
        with self._lock:
            stream, self.stream = self.stream, None
        if stream is not None:
            stream.close()

    def read(self, timeout: float = 2.0):
        """Next (samples, end time), or None once closed."""
        self._open()
        deadline = time.monotonic() + timeout
        while not self.closed:
            try:
                return self.chunks.get(timeout=0.1)
            except queue.Empty:
                if time.monotonic() > deadline:
                    self._stop()  # reopened by the next read
                    raise RuntimeError("No sound data from the audio device, reconnecting")
        return None

    def close(self):
        self.closed = True
        self._stop()


class MediaCaptureSource:
    """
    Abstraction layer that lets Subtell switch cleanly between:
    - 'solo': Local webcam + microphone (for solo testing)
    - 'call': Screen capture (Zoom/Meet window) + loopback audio
              (BlackHole on macOS, VB-CABLE or Stereo Mix on Windows)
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
            self.audio_device_index = self._find_loopback_device()
        else:
            raise ValueError("Mode must be 'solo' or 'call'")
        self.microphone = MicrophoneStream(device=self.audio_device_index)

    def _find_loopback_device(self):
        """Finds the input that carries call audio on macOS or Windows (None = default mic)."""
        devices = list(sd.query_devices())
        for wanted in LOOPBACK_DEVICE_NAMES:
            for idx, dev in enumerate(devices):
                if wanted.lower() in dev["name"].lower() and dev["max_input_channels"] > 0:
                    print(f"🎧 Found call audio device: {dev['name']} (index {idx})")
                    return idx
        print(
            "⚠️ No call audio device found (BlackHole on macOS, VB-CABLE or Stereo Mix on Windows). "
            "Falling back to the default microphone."
        )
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

    def read_audio_chunk(self):
        """Next 50ms from the mic ('solo') or call audio ('call') as (samples, end time)."""
        return self.microphone.read()

    def release(self):
        self.microphone.close()
        if self.cap:
            self.cap.release()
        if self.sct:
            self.sct.close()
