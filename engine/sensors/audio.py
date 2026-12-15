import threading
import time
from collections import deque

import librosa
import numpy as np
from faster_whisper.vad import VadOptions, get_speech_timestamps

SAMPLE_RATE = 16000
CHUNK_SEC = 0.05  # 800 samples at 16 kHz

# Reported as the silence gap until someone has actually spoken, so the quiet
# seconds after launch are never mistaken for a pause in the middle of a sentence.
NO_SPEECH_YET_SEC = 999.0

# --- Stage 1: energy + zero-crossing check on every 50ms chunk (far below 1ms) ---
SPEECH_RMS = 0.012
MIN_ZCR, MAX_ZCR = 0.008, 0.35  # lower is rumble, higher is mostly hiss (a deep voice is about 0.012)
START_CHUNKS = 2               # 100ms of speech-like sound opens a segment
HANGOVER_SEC = 0.25            # gaps shorter than this sit inside a word or phrase

# --- Stage 2: confirm that a segment really is a voice (about 1ms, 4 times a second) ---
# A beep or a hum passes stage 1. If it counted as speech, the quiet after it would
# look like someone stopping mid-sentence.
CONFIRM_EVERY_SEC = 0.25
CONFIRM_WINDOW_SEC = 0.5
VAD_OPTIONS = VadOptions(min_speech_duration_ms=100, min_silence_duration_ms=100, speech_pad_ms=0)

# --- Voice features ---
PITCH_WINDOW_SEC = 0.8
PITCH_EVERY_SEC = 0.2
PHRASE_END_SEC = 0.4     # questions often dip first, so the final part is also checked alone
MIN_RISE_SEMITONES = 2.0
ENERGY_WINDOW_CHUNKS = 20  # 1.0s of 50ms chunks


def find_voice_end(samples: np.ndarray):
    """Seconds from the start of `samples` to the end of the last voice in it, or None."""
    found = get_speech_timestamps(samples, VAD_OPTIONS, sampling_rate=SAMPLE_RATE)
    return min(found[-1]["end"], len(samples)) / SAMPLE_RATE if found else None


class AudioSensor:
    """Turns a stream of 50ms chunks into speech timing, pitch, volume and phrase endings."""

    def __init__(self, confirm_voice=find_voice_end):
        self.sample_rate = SAMPLE_RATE
        self.chunk_samples = int(SAMPLE_RATE * CHUNK_SEC)
        self.confirm_voice = confirm_voice
        self._lock = threading.Lock()
        self.reset()
        # The first call compiles or loads things for up to a second. Do it before going live.
        warmup = np.zeros(int(PITCH_WINDOW_SEC * SAMPLE_RATE), dtype=np.float32)
        self._pitch_contour(warmup)
        self.confirm_voice(warmup)

    def reset(self):
        """Forget earlier speech (new call, or a different person being observed)."""
        with self._lock:
            self.recent = deque(maxlen=int(2.0 / CHUNK_SEC))  # (end time, rms, samples)
            self.speech_start = None
            self.speech_end = None
            self.phrase = None
            self.pitch_hz = 0.0
            self.volume = 0.0
            self._streak = 0
            self._last_pitch_at = 0.0
            self._close_segment()

    def _close_segment(self):
        self._segment_start = None
        self._confirmed = False
        self._rejected = False
        self._last_loud = None
        self._last_voice = None
        self._last_check = 0.0

    def analyze_chunk(self, chunk: np.ndarray, timestamp: float = None) -> dict:
        """`timestamp` is when the chunk ended. Returns a snapshot of the voice right now."""
        now = time.time() if timestamp is None else timestamp
        chunk = np.asarray(chunk, dtype=np.float32)
        rms = float(np.sqrt(np.mean(chunk ** 2)))
        zcr = float(np.mean(np.diff(np.signbit(chunk).astype(np.int8)) != 0))
        loud = rms > SPEECH_RMS

        with self._lock:
            self.recent.append((now, rms, chunk))
            self._streak = self._streak + 1 if loud and MIN_ZCR < zcr < MAX_ZCR else 0

            if self._segment_start is None and self._streak >= START_CHUNKS:
                self._segment_start = now - START_CHUNKS * CHUNK_SEC
                self._last_check = self._segment_start
            if self._segment_start is not None:
                if loud:
                    self._last_loud = now
                self._follow_segment(now)

            speaking = self._confirmed
            if speaking:
                gap = 0.0
            elif self.speech_end is None:
                gap = NO_SPEECH_YET_SEC
            else:
                # While a new sound is first being checked, hold the clock. Otherwise someone
                # who resumes after a short breath would seem to pause a little longer.
                checking = self._segment_start is not None and not self._rejected
                gap = max(0.0, (self._segment_start if checking else now) - self.speech_end)

            return {
                "timestamp": now,
                "is_speaking": speaking,
                "speech_start": self.speech_start,
                "speech_end": self.speech_end,
                "silence_gap_sec": round(gap, 3),
                "pitch_hz": round(self.pitch_hz, 1) if speaking else 0.0,
                "volume": round(self.volume, 4) if speaking else 0.0,
                "phrase": self.phrase,
            }

    # ------------------------------------------------------------------ speech segments

    def _follow_segment(self, now: float):
        went_quiet = now - self._last_loud >= HANGOVER_SEC - 1e-6
        if went_quiet:
            if not self._confirmed:
                self._check_voice(self._last_loud)
            if self._confirmed:
                # Trailing noise (a click after the last word) must not stretch the speech
                trailing_noise = self._last_loud - self._last_voice > CONFIRM_EVERY_SEC + 0.1
                self._finish_speech(self._last_voice if trailing_noise else self._last_loud)
            self._close_segment()
            return

        if now - self._last_check >= CONFIRM_EVERY_SEC - 1e-6:
            self._last_check = now
            heard = self._check_voice(now)
            if not heard and now - self._segment_start >= CONFIRM_WINDOW_SEC - 0.05:
                if self._confirmed:  # the voice stopped but a fan or music carries on
                    self._finish_speech(self._last_voice)
                self._close_segment()
                return

        if self._confirmed and now - self._last_pitch_at >= PITCH_EVERY_SEC - 1e-6:
            self._last_pitch_at = now
            self._update_voice(now)

    def _samples_between(self, start: float, end: float) -> np.ndarray:
        picked = [c for t, _, c in self.recent if start + 1e-6 < t <= end + 1e-6]
        return np.concatenate(picked) if picked else np.zeros(0, dtype=np.float32)

    def _check_voice(self, until: float) -> bool:
        start = max(self._segment_start, until - CONFIRM_WINDOW_SEC)
        samples = self._samples_between(start, until)
        voice_end = self.confirm_voice(samples) if len(samples) else None
        if voice_end is None:
            self._rejected = True
            return False
        self._last_voice = until - len(samples) / SAMPLE_RATE + voice_end
        if not self._confirmed:
            self._confirmed = True
            self.speech_start = self._segment_start
        return True

    def _finish_speech(self, end: float):
        self.speech_end = end
        levels = [(t, rms) for t, rms, _ in self.recent if self.speech_start < t <= end + 1e-6]
        levels = [rms for _, rms in levels[-ENERGY_WINDOW_CHUNKS:]]
        energy_drop = None
        if len(levels) >= ENERGY_WINDOW_CHUNKS * 0.8:  # too short to judge otherwise
            energy_drop = self._energy_drop(levels)
        contour = self._pitch_contour(
            self._samples_between(max(self.speech_start, end - PITCH_WINDOW_SEC), end)
        )
        self.phrase = {
            "timestamp": end,
            "energy_drop": energy_drop,
            "end_volume": float(np.mean(levels[-6:])) if levels else 0.0,
            "pitch_slope": self._uptalk_slope(*contour),
        }

    # ------------------------------------------------------------------ voice features

    def _update_voice(self, now: float):
        start = max(self.speech_start, now - PITCH_WINDOW_SEC)
        _, f0 = self._pitch_contour(self._samples_between(start, now))
        if len(f0):
            self.pitch_hz = float(np.median(f0))
        levels = [rms for t, rms, _ in self.recent if t > start and rms > SPEECH_RMS]
        if levels:
            self.volume = float(np.mean(levels))

    @staticmethod
    def _energy_drop(levels: list) -> float:
        """0.0 = the last 0.3s is as loud as the first half of the window, 1.0 = faded to nothing."""
        head = float(np.mean(levels[: len(levels) // 2])) + 1e-9
        return float(np.clip(1.0 - np.mean(levels[-6:]) / head, 0.0, 1.0))

    @staticmethod
    def _pitch_contour(samples: np.ndarray):
        """Times (s) and F0 (Hz) of the voiced parts only."""
        empty = np.zeros(0), np.zeros(0)
        if len(samples) < 2048:
            return empty
        f0 = librosa.yin(samples, fmin=75, fmax=350, sr=SAMPLE_RATE, frame_length=1024, hop_length=320)
        rms = librosa.feature.rms(y=samples, frame_length=1024, hop_length=320)[0]
        n = min(len(f0), len(rms))
        f0, rms, times = f0[:n], rms[:n], np.arange(n) * 320 / SAMPLE_RATE
        voiced = (rms > max(SPEECH_RMS * 0.7, 0.2 * float(rms.max()))) & (f0 > 78) & (f0 < 345)
        if not voiced.any():
            return empty
        # Pitch trackers sometimes jump an octave. Nobody's voice does that within a phrase.
        semitones = 12 * np.log2(f0 / np.median(f0[voiced]))
        voiced &= np.abs(semitones) < 9
        return times[voiced], f0[voiced]

    @staticmethod
    def _uptalk_slope(times: np.ndarray, f0: np.ndarray) -> float:
        """Pitch slope at the end of a phrase in semitones per second. Positive = rising."""
        if len(f0) < 8:
            return 0.0
        semitones = 12 * np.log2(f0 / np.median(f0))
        slopes = [float(np.polyfit(times, semitones, 1)[0])]
        last = times > times[-1] - PHRASE_END_SEC
        if last.sum() >= 8:
            slope = float(np.polyfit(times[last], semitones[last], 1)[0])
            if slope * (times[last][-1] - times[last][0]) >= MIN_RISE_SEMITONES:
                slopes.append(slope)
        return round(max(slopes), 2)

    def run_mic_test(self):
        from sensors.capture import MicrophoneStream

        print("🎙️ Audio Sensor active! Speak, pause, and change your tone. (Press Ctrl+C to stop)")
        stream = MicrophoneStream(device=None)
        try:
            count = 0
            while True:
                chunk = stream.read()
                if chunk is None:
                    continue
                voice = self.analyze_chunk(*chunk)
                count += 1
                if count % 10 == 0:
                    print(
                        f"Speaking: {str(voice['is_speaking']):<5} | "
                        f"PauseGap: {voice['silence_gap_sec']:>6.2f}s | "
                        f"Pitch: {voice['pitch_hz']:>5.1f} Hz | Volume: {voice['volume']:.4f} | "
                        f"Last phrase: {voice['phrase']}"
                    )
        except KeyboardInterrupt:
            print("\nStopped Audio Sensor.")
        finally:
            stream.close()


if __name__ == "__main__":  # run with: venv/bin/python -m sensors.audio
    AudioSensor().run_mic_test()
