from collections import deque
import numpy as np
from faster_whisper import WhisperModel


class LiveTranscriber:
    """
    Runs a tiny local Whisper model on Mac CPU to keep only the
    last 15 seconds of conversation in memory (privacy-first).
    """

    def __init__(self, model_size: str = "tiny.en"):
        print(f"Loading local Whisper ({model_size})...")
        self.model = WhisperModel(model_size, device="cpu", compute_type="int8")
        self.recent_phrases = deque(maxlen=5)  # Keeps ~15 seconds of context

    def transcribe_chunk(self, audio_data: np.ndarray) -> str:
        # Skip silent audio to save Mac CPU
        if float(np.sqrt(np.mean(audio_data ** 2))) < 0.012:
            return self.get_recent_context()

        segments, _ = self.model.transcribe(
            audio_data,
            beam_size=1,
            language="en",
            vad_filter=True,
        )
        text = " ".join(seg.text.strip() for seg in segments).strip()
        if text:
            self.recent_phrases.append(text)

        return self.get_recent_context()

    def get_recent_context(self) -> str:
        return " ".join(self.recent_phrases)


if __name__ == "__main__":
    import sounddevice as sd

    transcriber = LiveTranscriber("tiny.en")
    print("🗣️ Say a sentence into your Mac mic (recording 4 seconds)...")
    audio = sd.rec(int(4 * 16000), samplerate=16000, channels=1, dtype="float32").flatten()
    sd.wait()
    print("Heard:", transcriber.transcribe_chunk(audio))
