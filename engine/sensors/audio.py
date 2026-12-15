import time
import librosa
import numpy as np
import sounddevice as sd
from faster_whisper.vad import VadOptions, get_speech_timestamps

# Reported as the silence gap until someone has actually spoken, so the quiet
# seconds after launch are never mistaken for a pause in the middle of a sentence.
NO_SPEECH_YET_SEC = 999.0

# Any voice in the chunk counts, as long as it lasts at least 0.1s
VAD_OPTIONS = VadOptions(min_speech_duration_ms=100, min_silence_duration_ms=100, speech_pad_ms=0)


class AudioSensor:
    def __init__(self, sample_rate: int = 16000, chunk_duration: float = 1.0):
        self.sample_rate = sample_rate
        self.chunk_samples = int(sample_rate * chunk_duration)
        self.silence_threshold = 0.012
        self.last_speech_time = None  # None = nobody has spoken yet

    def reset(self):
        """Forget earlier speech (new call, or a different person being observed)."""
        self.last_speech_time = None

    def _has_voice(self, audio_data: np.ndarray) -> bool:
        """Typing, a door or a fan can be loud too. If they counted as speech, the quiet after
        them would look like someone stopping mid-sentence."""
        samples = audio_data.astype(np.float32)
        return bool(get_speech_timestamps(samples, VAD_OPTIONS, sampling_rate=self.sample_rate))

    def analyze_chunk(self, audio_data: np.ndarray) -> dict:
        rms_energy = float(np.sqrt(np.mean(audio_data ** 2)))
        # The volume check is nearly free, so the voice detector only runs on audible chunks
        is_speaking = rms_energy > self.silence_threshold and self._has_voice(audio_data)

        if is_speaking:
            self.last_speech_time = time.time()
            silence_gap = 0.0

            f0 = librosa.yin(
                audio_data,
                fmin=75,
                fmax=350,
                sr=self.sample_rate,
            )
            valid_f0 = f0[(f0 > 75) & (f0 < 350)]
            pitch_hz = float(np.median(valid_f0)) if len(valid_f0) > 0 else 0.0
        else:
            last = self.last_speech_time
            silence_gap = NO_SPEECH_YET_SEC if last is None else round(time.time() - last, 2)
            pitch_hz = 0.0

        return {
            "is_speaking": is_speaking,
            "silence_gap_sec": silence_gap,
            "pitch_hz": round(pitch_hz, 1),
            "energy": round(rms_energy, 4),
        }

    def run_mic_test(self):
        print("🎙️ Audio Sensor active! Speak, pause, and change your tone. (Press Ctrl+C to stop)")
        try:
            while True:
                recording = sd.rec(
                    self.chunk_samples,
                    samplerate=self.sample_rate,
                    channels=1,
                    dtype="float32",
                )
                sd.wait()
                audio_mono = recording.flatten()
                metrics = self.analyze_chunk(audio_mono)
                print(
                    f"Speaking: {str(metrics['is_speaking']):<5} | "
                    f"PauseGap: {metrics['silence_gap_sec']:>4.2f}s | "
                    f"Pitch: {metrics['pitch_hz']:>5.1f} Hz | "
                    f"Energy: {metrics['energy']:.4f}"
                )
        except KeyboardInterrupt:
            print("\nStopped Audio Sensor.")


if __name__ == "__main__":
    sensor = AudioSensor()
    sensor.run_mic_test()
