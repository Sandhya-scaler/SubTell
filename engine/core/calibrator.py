from collections import deque

import numpy as np

# --- Baseline: 15 samples, one every 0.6s, so about 9 seconds ---
SAMPLE_EVERY_SEC = 0.6
MIN_HISTORY = 5

# --- Pause rules (seconds since the last speech) ---
PAUSE_MIN_SEC = 0.7      # shorter gaps are normal breathing between words
PAUSE_FULL_SEC = 1.5     # from here the pause counts fully
PAUSE_MAX_SEC = 3.0      # beyond this the person is listening, not hesitating
SPEECH_WINDOW_SEC = 3.5  # no tips at all this long after the last speech

# --- Fusion ---
FUSION_WINDOW_SEC = 1.5  # cues must fire this close together to count as a cluster
FIRE_AT = 0.45           # a cue this strong (0-1) becomes a trigger
MAX_VISION_AGE_SEC = 0.5
DECAY_PER_SEC = 0.36     # the score keeps 36% of itself every second once nothing supports it

# --- Minimum standard deviations ---
# Someone who sits very still while calibrating has a near-zero spread, which would
# otherwise turn a tiny movement into a huge Z-score.
MIN_STD_FACE = 0.08      # every facial cue (0-1 scale), and the voice fading (0-1 scale)
MIN_STD_PITCH_HZ = 18.0
MIN_STD_SLOPE = 4.0      # semitones per second

# --- Z-score to strength ---
# Everyone varies by about one standard deviation all the time, so that much scores 0.
Z_NORMAL = 1.0
Z_FULL = 2.5

# --- Single cues ---
GAZE_AWAY_DEG = 15.0
GAZE_FULL_DEG = 25.0
FREEZE_FULL_RATIO = 0.10   # head speed / usual speed while speaking
FREEZE_NONE_RATIO = 0.35
MIN_USUAL_HEAD_SPEED = 0.08  # eye-spans per second: a person who never moves can't "freeze"
UPTALK_MIN_SLOPE = 5.0     # semitones per second
UPTALK_FULL_SLOPE = 15.0

# --- Points ---
# A cluster starts at CLUSTER_BASE, and each independent cue adds its points x strength.
# Any two cues stay below 75, so "High Tension" always takes at least three.
CLUSTER_BASE = 48
CUE_POINTS = {
    "lip_press": 14,
    "pause": 12,
    "pitch": 12,
    "brow_pinch": 12,
    "gaze": 10,
    "blink_burst": 10,
    "voice_drop": 8,
    "uptalk": 6,
    "freeze": 6,
}

# Cues that go together by nature count once. Everyone's head settles when they stop
# talking, and a rising ending also raises the average pitch.
SAME_SIGNAL = {"freeze": "pause", "uptalk": "pitch"}

# Everyone also ends a turn like this: the voice fades or rises, then it goes quiet. These cues
# alone raise the score but stay "Calm & Clear" until a facial cue or a raised voice joins in.
TURN_ENDING_CUES = {"pause", "freeze", "voice_drop", "uptalk"}
TURN_ENDING_MAX = 55

# Sentences naturally start on a high note, so only a pitch that stays raised counts
PITCH_HOLD_SEC = 1.2
PITCH_HOLD_READINGS = 5


def _ramp(value: float, start: float, full: float) -> float:
    """0.0 at `start`, 1.0 at `full` (works in both directions)."""
    return float(np.clip((value - start) / (full - start), 0.0, 1.0))


class BaselineCalibrator:
    """
    Learns what is normal for one person, turns readings into timestamped cue triggers,
    and raises the friction score only when independent cues fire within the same 1.5 seconds.
    """

    def __init__(self, warmup_samples: int = 15, window_size: int = 120):
        self.warmup_samples = warmup_samples
        self.history = {
            name: deque(maxlen=window_size)
            for name in (
                "lip_press", "lip_thickness", "brow_pinch", "blink_burst", "gaze_x", "gaze_y",
                "speaking_head_speed", "pitch_hz", "volume", "energy_drop", "pitch_slope",
            )
        }
        self.triggers = deque()  # (timestamp, cue_name, score)
        self.recent_pitch = deque()  # (timestamp, hz)
        self._samples = 0
        self._last_sample_at = None
        self._last_phrase_at = None
        self._last_tick = None
        self._friction = 0.0

    @property
    def is_calibrated(self) -> bool:
        return self._samples >= self.warmup_samples

    # ------------------------------------------------------------------ baseline

    def _learn(self, now: float, vision: dict, audio: dict):
        if self._last_sample_at is not None and now - self._last_sample_at < SAMPLE_EVERY_SEC - 1e-6:
            return
        self._last_sample_at = now
        self._samples += 1
        for name in ("lip_press", "brow_pinch", "blink_burst", "gaze_x", "gaze_y"):
            if name in vision:
                self.history[name].append(vision[name])
        if vision.get("lips_closed"):
            self.history["lip_thickness"].append(vision["lip_thickness"])
        if audio["is_speaking"]:
            if "head_speed" in vision:
                self.history["speaking_head_speed"].append(vision["head_speed"])
            pitch = self._held_pitch()
            if pitch:
                self.history["pitch_hz"].append(pitch)
            if audio["volume"] > 0:
                self.history["volume"].append(audio["volume"])

    def _usual(self, name: str):
        """The person's typical value, or None while there is too little to go by."""
        history = self.history[name]
        return float(np.median(history)) if len(history) >= MIN_HISTORY else None

    def _z_strength(self, value: float, name: str, min_std: float) -> float:
        history = self.history[name]
        if len(history) < MIN_HISTORY:
            return 0.0
        z = (value - float(np.mean(history))) / max(float(np.std(history)), min_std)
        return _ramp(z, Z_NORMAL, Z_FULL)

    # ------------------------------------------------------------------ cues

    @staticmethod
    def _pause_strength(gap: float) -> float:
        """Only a mid-turn pause right after speaking counts. Quiet listening scores 0."""
        if not PAUSE_MIN_SEC <= gap <= PAUSE_MAX_SEC:
            return 0.0
        return 0.5 + 0.5 * _ramp(gap, PAUSE_MIN_SEC, PAUSE_FULL_SEC)

    def _held_pitch(self):
        """Typical pitch of the last moments of speech, or None if there is too little."""
        if len(self.recent_pitch) < PITCH_HOLD_READINGS:
            return None
        return float(np.median([hz for _, hz in self.recent_pitch]))

    def _face_cues(self, vision: dict, gap: float) -> dict:
        cues = {}
        centre = self._usual("gaze_x"), self._usual("gaze_y")
        if None not in centre:
            # Measured from where this person usually looks, so a camera above the screen is fine
            away = float(np.hypot(vision["gaze_x"] - centre[0], vision["gaze_y"] - centre[1]))
            if away > GAZE_AWAY_DEG:
                cues["gaze"] = 0.5 + 0.5 * _ramp(away, GAZE_AWAY_DEG, GAZE_FULL_DEG)
        if vision["face_turned"]:
            return cues  # the rest of the face can't be measured from the side

        cues["brow_pinch"] = self._z_strength(vision["brow_pinch"], "brow_pinch", MIN_STD_FACE)
        # Must be unusual for this person AND a real burst, not just one extra blink
        cues["blink_burst"] = min(
            self._z_strength(vision["blink_burst"], "blink_burst", MIN_STD_FACE), vision["blink_burst"]
        )

        press = self._z_strength(vision["lip_press"], "lip_press", MIN_STD_FACE)
        thickness = self._usual("lip_thickness")
        thinner = 0.0
        if thickness:  # pressed lips also roll inwards and look thinner than usual
            thinner = _ramp(vision["lip_thickness"] / thickness, 0.97, 0.80)
        cues["lip_press"] = press * (0.7 + 0.3 * thinner)

        usual_speed = self._usual("speaking_head_speed")
        if usual_speed and usual_speed >= MIN_USUAL_HEAD_SPEED and 0 < gap <= PAUSE_MAX_SEC:
            cues["freeze"] = _ramp(vision["head_speed"] / usual_speed, FREEZE_NONE_RATIO, FREEZE_FULL_RATIO)
        return cues

    def _phrase_cues(self, phrase: dict) -> dict:
        """How a phrase ended: fading away or rising like a question."""
        cues = {}
        drop, volume = phrase["energy_drop"], self._usual("volume")
        if drop is not None:
            # Most voices fade a little at the end, so this only fires beyond the person's habit
            if volume and phrase["end_volume"] < volume:
                cues["voice_drop"] = self._z_strength(drop, "energy_drop", MIN_STD_FACE)
            self.history["energy_drop"].append(drop)

        slope = phrase["pitch_slope"]
        if slope > UPTALK_MIN_SLOPE:
            uptalk = 0.5 + 0.5 * _ramp(slope, UPTALK_MIN_SLOPE, UPTALK_FULL_SLOPE)
            if len(self.history["pitch_slope"]) >= MIN_HISTORY:
                uptalk = min(uptalk, self._z_strength(slope, "pitch_slope", MIN_STD_SLOPE))
            cues["uptalk"] = uptalk
        self.history["pitch_slope"].append(slope)
        return cues

    def _add_triggers(self, timestamp: float, cues: dict):
        for name, strength in cues.items():
            if strength >= FIRE_AT:
                self.triggers.append((timestamp, name, round(strength, 2)))

    # ------------------------------------------------------------------ fusion

    def process(self, now: float, vision: dict, audio: dict) -> dict:
        """
        Call once per fusion tick with the latest readings. `vision` is {} when no face is visible.
        Returns the friction score and the cues that are currently firing.
        """
        if vision and now - vision["timestamp"] > MAX_VISION_AGE_SEC:
            vision = {}  # the camera stalled: don't score an old expression
        elapsed = 0.0 if self._last_tick is None else max(0.0, now - self._last_tick)
        self._last_tick = now
        gap = audio["silence_gap_sec"]

        # Score against the baseline first, then learn, so a cue can't hide itself
        new_triggers = []
        if vision:
            new_triggers.append((vision["timestamp"], self._face_cues(vision, gap)))
        while self.recent_pitch and now - self.recent_pitch[0][0] > PITCH_HOLD_SEC:
            self.recent_pitch.popleft()
        if audio["is_speaking"] and audio["pitch_hz"] > 0:
            self.recent_pitch.append((now, audio["pitch_hz"]))
            pitch = self._held_pitch()
            if pitch:
                strength = self._z_strength(pitch, "pitch_hz", MIN_STD_PITCH_HZ)
                new_triggers.append((audio["timestamp"], {"pitch": strength}))
        new_triggers.append((now, {"pause": self._pause_strength(gap)}))
        phrase = audio["phrase"]
        if phrase and phrase["timestamp"] != self._last_phrase_at:
            self._last_phrase_at = phrase["timestamp"]
            new_triggers.append((phrase["timestamp"], self._phrase_cues(phrase)))
        self._learn(now, vision, audio)

        if not self.is_calibrated:
            return {
                "calibrated": False,
                "progress": f"{self._samples}/{self.warmup_samples}",
                "friction_score": 0,
                "independent_cues": 0,
                "cues": {},
            }

        target = 0.0
        if gap > PAUSE_MAX_SEC:
            self.triggers.clear()  # nobody is talking: a face on its own is not hesitation
        else:
            for timestamp, cues in new_triggers:
                self._add_triggers(timestamp, cues)
            self.triggers = deque(t for t in self.triggers if now - t[0] <= FUSION_WINDOW_SEC)
            target = self._cluster_score()

        self._friction = max(target, self._friction * DECAY_PER_SEC ** elapsed)
        if self._friction < 1.0:
            self._friction = 0.0

        cues = self._strongest_cues()
        return {
            "calibrated": True,
            "friction_score": int(round(self._friction)),
            "independent_cues": len(self._independent(cues)),
            "cues": cues,
        }

    def _strongest_cues(self) -> dict:
        strongest = {}
        for _, name, strength in self.triggers:
            strongest[name] = max(strength, strongest.get(name, 0.0))
        return strongest

    @staticmethod
    def _independent(cues: dict) -> dict:
        """Points per independent signal, keeping the stronger cue of a pair that belongs together."""
        points = {}
        for name, strength in cues.items():
            signal = SAME_SIGNAL.get(name, name)
            points[signal] = max(points.get(signal, 0.0), CUE_POINTS[name] * strength)
        return points

    def _cluster_score(self) -> float:
        cues = self._strongest_cues()
        points = self._independent(cues)
        if len(points) < 2:
            return 0.0
        limit = TURN_ENDING_MAX if set(cues) <= TURN_ENDING_CUES else 100
        return float(min(limit, CLUSTER_BASE + sum(points.values())))
