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
MIN_STD_FACE = 0.08      # every facial cue (0-1 scale)
MIN_STD_PITCH_HZ = 18.0

# --- Z-score to spike ---
# Everyone varies by about one standard deviation all the time. Scoring that would let several
# tiny wobbles add up to a false alarm during an ordinary pause.
Z_NORMAL = 1.0           # up to here the spike is 0.0
Z_FULL = 2.5             # from here the spike is 1.0

FACE_CUES = ("gaze", "tension", "freeze", "brow_pinch", "blink_burst")

# --- Friction points per cue (the total is capped at 100) ---
# No cue reaches the "Slight Hesitation" label (58) alone: it always takes a cluster.
WEIGHT_PAUSE = 35
WEIGHT_PITCH = 30
WEIGHT_GAZE = 20
WEIGHT_TENSION = 15      # only the stronger of tension and freeze is added, see below
WEIGHT_FREEZE = 10
WEIGHT_BROW = 15
WEIGHT_BLINK = 10


class BaselineCalibrator:
    """
    Learns a speaker's 'normal' baseline during the warm-up samples, then
    calculates how much their current behavior spikes above their normal.
    """

    def __init__(self, warmup_samples: int = 20, window_size: int = 120):
        self.warmup_samples = warmup_samples
        self.pitch_history = deque(maxlen=window_size)
        self.face_history = {cue: deque(maxlen=window_size) for cue in FACE_CUES}
        self._samples = 0
        self._friction = 0.0
        self._last_pitch_spike = 0.0

    @property
    def is_calibrated(self) -> bool:
        return self._samples >= self.warmup_samples

    def update(self, face: dict, pitch_hz: float):
        """`face` holds the cues from VisionSensor.analyze, or is empty while no face is visible."""
        self._samples += 1
        for cue, history in self.face_history.items():
            if cue in face:
                history.append(face[cue])
        if pitch_hz > 0:  # Only record pitch when the person is actively speaking
            self.pitch_history.append(pitch_hz)

    def _z_score(self, value: float, history: deque, min_std: float) -> float:
        if len(history) < 5 or value <= 0:
            return 0.0
        mean = float(np.mean(history))
        std = max(float(np.std(history)), min_std)
        z = (value - mean) / std
        return float(np.clip((z - Z_NORMAL) / (Z_FULL - Z_NORMAL), 0.0, 1.0))

    @staticmethod
    def _pause_spike(pause_sec: float) -> float:
        """Only a mid-turn pause right after speaking counts; quiet listening scores 0."""
        if pause_sec < PAUSE_MIN_SEC or pause_sec > SPEECH_WINDOW_SEC:
            return 0.0
        if pause_sec <= PAUSE_MAX_SEC:
            return float(min((pause_sec - PAUSE_MIN_SEC) / (PAUSE_FULL_SEC - PAUSE_MIN_SEC), 1.0))
        # Ease out between 3.0s and 3.5s instead of dropping off a cliff
        return float((SPEECH_WINDOW_SEC - pause_sec) / (SPEECH_WINDOW_SEC - PAUSE_MAX_SEC))

    def get_spike_scores(self, face: dict, pitch_hz: float, pause_sec: float) -> dict:
        """Call once per fusion tick: the friction score decays a step per call during silence."""
        if not self.is_calibrated:
            return {
                "calibrated": False,
                "progress": f"{self._samples}/{self.warmup_samples}",
                "friction_score": 0,
            }

        # A cue that is missing (no face in view) scores 0
        spikes = {
            cue: self._z_score(face.get(cue, 0.0), history, MIN_STD_FACE)
            for cue, history in self.face_history.items()
        }
        # Must be unusual for this person AND a real burst, not just one blink more than usual
        spikes["blink_burst"] = min(spikes["blink_burst"], face.get("blink_burst", 0.0))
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
            # Simply finishing a sentence closes the mouth AND stills the head, so those two
            # share one slot. Adding both would make every ordinary pause look tense.
            stillness = max(WEIGHT_TENSION * spikes["tension"], WEIGHT_FREEZE * spikes["freeze"])
            self._friction = min(100.0, (
                WEIGHT_PAUSE * pause_spike
                + WEIGHT_PITCH * pitch_spike
                + WEIGHT_GAZE * spikes["gaze"]
                + stillness
                + WEIGHT_BROW * spikes["brow_pinch"]
                + WEIGHT_BLINK * spikes["blink_burst"]
            ))

        return {
            "calibrated": True,
            "friction_score": int(round(self._friction)),
            "spikes": {
                "pause": round(pause_spike, 2),
                "pitch": round(pitch_spike, 2),
                **{cue: round(value, 2) for cue, value in spikes.items()},
            },
        }
