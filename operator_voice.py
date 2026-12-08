"""On-demand microphone capture and offline English transcription for Robot Eye."""

from math import gcd
from pathlib import Path
from threading import Event, Lock, Thread

import numpy as np


MODEL_PATH = Path(__file__).resolve().parent / "models" / "speech" / "base.pt"
LISTEN_SECONDS = 15
DESK_CONTEXT = (
    "This is a desk camera. On the desk there may be a pen, a pencil case, "
    "a mouse, a doll, and tools."
)


def capture_microphone(stop, on_listening):
    """Read the default input at its native sample rate until released or timed out."""
    import sounddevice as sd

    device = sd.query_devices(kind="input")
    rate = round(device["default_samplerate"])
    blocks = []
    overflows = []

    def collect(indata, frames, time_info, status):
        blocks.append(bytes(indata))
        if status.input_overflow:
            overflows.append(True)

    with sd.RawInputStream(samplerate=rate, channels=1, dtype="int16", callback=collect):
        if not stop.is_set():
            on_listening(device["name"])
            stop.wait(LISTEN_SECONDS)
    if overflows and len(overflows) >= max(2, len(blocks) // 3):
        raise ValueError("The microphone dropped much of the recording. Please try again.")
    return b"".join(blocks), rate


def prepare_audio(pcm, rate):
    """Convert a short mono 16-bit recording to Whisper's 16 kHz waveform."""
    from scipy.signal import resample_poly

    if rate <= 0 or len(pcm) % 2:
        raise ValueError("The microphone returned an invalid recording.")
    audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
    if len(audio) < rate * .22:
        raise ValueError("The recording was too short. Record the question again.")
    # Screen out blank recordings before the language model can invent a prompt.
    step = max(1, round(rate * .02))
    blocks = audio[:len(audio) // step * step].reshape(-1, step)
    energy = np.sqrt(np.mean(blocks ** 2, axis=1))
    if np.count_nonzero(energy > .002) < 5:
        raise ValueError("I couldn’t hear speech. Check the microphone and try again.")
    if rate != 16000:
        factor = gcd(rate, 16000)
        audio = resample_poly(audio, 16000 // factor, rate // factor)
    return np.asarray(audio, dtype=np.float32)


class OfflineTranscriber:
    def __init__(self, model_path=MODEL_PATH):
        self.model_path = Path(model_path)
        self.model = None
        self._load_lock = Lock()

    def prepare(self):
        """Allow startup and the first real recording to share one CPU model."""
        with self._load_lock:
            if self.model is not None:
                return
            if not self.model_path.is_file():
                raise FileNotFoundError(f"Voice model missing: {self.model_path}")
            import whisper

            self.model = whisper.load_model(str(self.model_path), device="cpu")

    def transcribe(self, pcm, rate):
        audio = prepare_audio(pcm, rate)
        self.prepare()
        result = self.model.transcribe(
            audio, language="en", fp16=False, temperature=0, condition_on_previous_text=False,
            initial_prompt=DESK_CONTEXT, verbose=None,
        )
        speech = [
            segment["text"].strip() for segment in result["segments"]
            if segment["no_speech_prob"] < .65 and segment["avg_logprob"] > -1.1
        ]
        text = " ".join(speech).strip()
        if not text:
            raise ValueError("I couldn’t make out a question. Please record it again.")
        return text


class VoiceRecorder:
    """Deliver (event, text) from a background worker; the UI queues those events."""

    def __init__(self, callback, *, capture=capture_microphone, transcriber=None):
        self.callback = callback
        self.capture = capture
        self.transcriber = transcriber if transcriber is not None else OfflineTranscriber()
        self._lock = Lock()
        self._closed = False
        self._stop = None

    def start(self):
        with self._lock:
            if self._closed or self._stop is not None:
                return False
            self._stop = stop = Event()
            Thread(target=self._record, args=(stop,), name="robot-eye-voice", daemon=True).start()
        return True

    def stop(self):
        with self._lock:
            if self._stop is not None:
                self._stop.set()

    def close(self):
        with self._lock:
            self._closed = True
            if self._stop is not None:
                self._stop.set()

    def _emit(self, kind, text):
        with self._lock:
            if self._closed:
                return False
        self.callback(kind, text)
        return True

    def _record(self, stop):
        try:
            pcm, rate = self.capture(stop, lambda name: self._emit("listening", name))
            if not self._emit("transcribing", ""):
                return
            text = self.transcriber.transcribe(pcm, rate)
            kind = "transcript"
        except Exception as exc:
            kind, text = "error", str(exc) or type(exc).__name__
        finally:
            with self._lock:
                self._stop = None
        self._emit(kind, text)
