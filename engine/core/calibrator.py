from collections import deque
import numpy as np

# --- Pause rules (seconds since the last speech) ---
PAUSE_MIN_SEC = 0.7      # shorter gaps are normal breathing between words
PAUSE_FULL_SEC = 2.0     # from here the pause counts fully
PAUSE_MAX_SEC = 3.0      # after this it starts to look like listening, not hesitating
SPEECH_WINDOW_SEC = 3.5  # beyond this the person is simply quiet: pause_spike = 0

# --- Friction decay once nobody is speaking ---
SILENCE_DECAY_AFTER_SEC = 3.0
DECAY_PER_TICK = 0.6     # applied on every fusion tick (0.5s)

# --- Minimum standard deviations ---
# Someone who sits very still while calibrating has a near-zero spread, which would
# otherwise turn a blink into a huge Z-score.
MIN_STD_FACE = 0.08      # gaze and lip tension (0-1 scale)
MIN_STD_PITCH_HZ = 18.0


class BaselineCalibrator:
    """
    Learns a speaker's 'normal' baseline during the warm-up samples, then
    calculates how much their current behavior spikes above their normal.
    """

    def __init__(self, warmup_samples: int = 20, window_size: int = 120):
        self.warmup_samples = warmup_samples
        self.pitch_history = deque(maxlen=window_size)
        self.gaze_history = deque(maxlen=window_size)
        self.tension_history = deque(maxlen=window_size)
        self._friction = 0.0
        self._last_pitch_spike = 0.0

    @property
    def is_calibrated(self) -> bool:
        return len(self.gaze_history) >= self.warmup_samples

    def update(self, gaze: float, tension: float, pitch_hz: float):
        self.gaze_history.append(gaze)
        self.tension_history.append(tension)
        if pitch_hz > 0:  # Only record pitch when the person is actively speaking
            self.pitch_history.append(pitch_hz)

    def _z_score(self, value: float, history: deque, min_std: float) -> float:
        if len(history) < 5 or value <= 0:
            return 0.0
        mean = float(np.mean(history))
        std = max(float(np.std(history)), min_std)
        z = (value - mean) / std
        # Convert the Z-score into a clean 0.0 - 1.0 spike score (2.5 deviations = 1.0)
        return float(np.clip(z / 2.5, 0.0, 1.0))

    @staticmethod
    def _pause_spike(pause_sec: float) -> float:
        """Only a mid-turn pause right after speaking counts; quiet listening scores 0."""
        if pause_sec < PAUSE_MIN_SEC or pause_sec > SPEECH_WINDOW_SEC:
            return 0.0
        if pause_sec <= PAUSE_MAX_SEC:
            return float(min((pause_sec - PAUSE_MIN_SEC) / (PAUSE_FULL_SEC - PAUSE_MIN_SEC), 1.0))
        # Ease out between 3.0s and 3.5s instead of dropping off a cliff
        return float((SPEECH_WINDOW_SEC - pause_sec) / (SPEECH_WINDOW_SEC - PAUSE_MAX_SEC))

    def get_spike_scores(self, gaze: float, tension: float, pitch_hz: float, pause_sec: float) -> dict:
        """Call once per fusion tick: the friction score decays a step per call during silence."""
        if not self.is_calibrated:
            return {
                "calibrated": False,
                "progress": f"{len(self.gaze_history)}/{self.warmup_samples}",
                "friction_score": 0,
            }

        gaze_spike = self._z_score(gaze, self.gaze_history, MIN_STD_FACE)
        tension_spike = self._z_score(tension, self.tension_history, MIN_STD_FACE)
        pause_spike = self._pause_spike(pause_sec)

        # Nobody has pitch while silent, so carry the last spoken pitch into the pause that
        # follows it. Without this, "strained voice, then a pause" could never add up.
        if pitch_hz > 0:
            self._last_pitch_spike = self._z_score(pitch_hz, self.pitch_history, MIN_STD_PITCH_HZ)
        elif pause_sec > SILENCE_DECAY_AFTER_SEC:
            self._last_pitch_spike = 0.0
        pitch_spike = self._last_pitch_spike

        if pause_sec > SILENCE_DECAY_AFTER_SEC:
            # Nobody is talking: face movement alone is not friction, so ease back to calm.
            self._friction *= DECAY_PER_TICK
            if self._friction < 1.0:
                self._friction = 0.0
        else:
            # Weighted Multimodal Friction Score (0 to 100)
            self._friction = 100 * (
                0.35 * pause_spike
                + 0.30 * pitch_spike
                + 0.20 * gaze_spike
                + 0.15 * tension_spike
            )

        return {
            "calibrated": True,
            "friction_score": int(round(self._friction)),
            "spikes": {
                "pause": round(pause_spike, 2),
                "pitch": round(pitch_spike, 2),
                "gaze": round(gaze_spike, 2),
                "tension": round(tension_spike, 2),
            },
        }
