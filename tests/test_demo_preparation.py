"""Offline checks for preparing the demo without a microphone or camera."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import Mock, patch

from operator_runtime import OperatorRuntime
from operator_voice import OfflineTranscriber


class DemoPreparationTests(unittest.TestCase):
    def test_first_transcription_shares_in_flight_cpu_model_load(self):
        loading, release = Event(), Event()
        model = Mock()
        model.transcribe.return_value = {"segments": [{"text": "my hand", "no_speech_prob": 0, "avg_logprob": 0}]}

        def load(path, device):
            loading.set()
            self.assertTrue(release.wait(3))
            return model

        whisper = Mock()
        whisper.load_model.side_effect = load
        with TemporaryDirectory() as temp:
            path = Path(temp) / "whisper.pt"
            path.touch()
            transcriber = OfflineTranscriber(path)
            with patch.dict(sys.modules, whisper=whisper), patch("operator_voice.prepare_audio"), ThreadPoolExecutor(2) as pool:
                preparing = pool.submit(transcriber.prepare)
                self.assertTrue(loading.wait(3))
                recognizing = pool.submit(transcriber.transcribe, b"test", 16000)
                release.set()
                preparing.result(3)
                self.assertEqual(recognizing.result(3), "my hand")
            whisper.load_model.assert_called_once_with(str(path), device="cpu")
            model.transcribe.assert_called_once()

    def test_ready_events_report_each_real_load_without_a_user_command(self):
        runtime = OperatorRuntime(0)
        voice = Mock()
        with (patch.object(runtime, "_capture"), patch.object(runtime, "_hands"), patch.object(runtime, "_control"),
              patch.object(runtime.stop, "wait", return_value=True),
              patch("operator_runtime.OpenVision") as vision, patch("operator_runtime.HeldObjectRecognizer") as recognizer):
            vision.return_value.backend = "test"
            vision.return_value.fallback_reason = ""
            runtime.start(prepare_voice=voice)
            for worker in runtime.workers:
                worker.join(3)
                self.assertFalse(worker.is_alive())
            runtime.close()
            recognizer.assert_called_once_with(vision.return_value)
            recognizer.return_value.grip.prepare.assert_called_once_with()
            voice.assert_called_once_with()
            self.assertTrue(runtime.commands.empty())
        events = []
        while not runtime.events.empty():
            kind, message, _ = runtime.events.get_nowait()
            if kind == "ready":
                events.append(message)
        self.assertCountEqual(events, ["Whisper speech model ready", "CLIP held-object verifier ready"])

    def test_failed_or_cancelled_warmup_cannot_report_ready(self):
        runtime = OperatorRuntime(0)
        runtime._prepare_model("Whisper", Mock(side_effect=FileNotFoundError("missing")))
        kind, message, _ = runtime.events.get_nowait()
        self.assertEqual((kind, message), ("engine", "Whisper warmup unavailable: missing"))
        runtime.stop.set()
        prepare = Mock()
        runtime._prepare_model("CLIP", prepare)
        prepare.assert_not_called()
        self.assertTrue(runtime.events.empty())
