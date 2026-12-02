from collections import deque
import numpy as np


class BaselineCalibrator:
    """
    Learns a speaker's 'normal' baseline during the first 20 seconds,
    then calculates how much their current behavior spikes above their normal.
    """

    def __init__(self, warmup_samples: int = 20, window_size: int = 120):
        self.warmup_samples = warmup_samples
        self.pitch_history = deque(maxlen=window_size)
        self.gaze_history = deque(maxlen=window_size)
        self.tension_history = deque(maxlen=window_size)

    @property
    def is_calibrated(self) -> bool:
        return len(self.gaze_history) >= self.warmup_samples

    def update(self, gaze: float, tension: float, pitch_hz: float):
        self.gaze_history.append(gaze)
        self.tension_history.append(tension)
        if pitch_hz > 0:  # Only record pitch when the person is actively speaking
            self.pitch_history.append(pitch_hz)

    def _z_score(self, value: float, history: deque) -> float:
        if len(history) < 5 or value <= 0:
            return 0.0
        mean = float(np.mean(history))
        std = float(np.std(history)) + 1e-5
        z = (value - mean) / std
        # Convert Z-score (0 to 3 standard deviations) into a clean 0.0 - 1.0 spike score
        return float(np.clip(z / 2.5, 0.0, 1.0))

    def get_spike_scores(self, gaze: float, tension: float, pitch_hz: float, pause_sec: float) -> dict:
        if not self.is_calibrated:
            return {
                "calibrated": False,
                "progress": f"{len(self.gaze_history)}/{self.warmup_samples}",
                "friction_score": 0,
            }

        gaze_spike = self._z_score(gaze, self.gaze_history)
        tension_spike = self._z_score(tension, self.tension_history)
        pitch_spike = self._z_score(pitch_hz, self.pitch_history)
        # Pauses longer than 1.2 seconds scale up toward 1.0
        pause_spike = float(np.clip((pause_sec - 0.8) / 1.5, 0.0, 1.0))

        # Weighted Multimodal Friction Score (0 to 100)
        raw_friction = (
            0.35 * pause_spike
            + 0.30 * pitch_spike
            + 0.20 * gaze_spike
            + 0.15 * tension_spike
        )
        friction_score = int(round(raw_friction * 100))

        return {
            "calibrated": True,
            "friction_score": friction_score,
            "spikes": {
                "pause": round(pause_spike, 2),
                "pitch": round(pitch_spike, 2),
                "gaze": round(gaze_spike, 2),
                "tension": round(tension_spike, 2),
            },
        }
