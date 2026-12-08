"""Recording lifecycle, silence handling and audio preprocessing without a live mic."""

import unittest
from threading import Event
from unittest.mock import Mock

import numpy as np

from operator_voice import OfflineTranscriber, VoiceRecorder, prepare_audio


class VoiceTests(unittest.TestCase):
    def test_silence_never_loads_recognition_engine(self):
        transcriber = OfflineTranscriber("missing.pt")
        with self.assertRaisesRegex(ValueError, "couldn’t hear"):
            transcriber.transcribe(bytes(32000), 16000)
        self.assertIsNone(transcriber.model)

    def test_device_audio_is_resampled_from_44k_to_16k(self):
        t = np.arange(44100) / 44100
        pcm = (9000 * np.sin(2 * np.pi * 470 * t)).astype("<i2").tobytes()
        waveform = prepare_audio(pcm, 44100)
        self.assertEqual(waveform.dtype, np.float32)
        self.assertEqual(waveform.shape, (16000,))
        self.assertAlmostEqual(float(np.abs(waveform).max()), 9000 / 32768, places=2)

    def test_button_opens_mic_once_and_submits_one_final_transcript(self):
        listening, finished = Event(), Event()
        calls = []

        def capture(stop, notify):
            notify("USB microphone")
            listening.set()
            self.assertTrue(stop.wait(2))
            return b"clip", 44100

        def notify(event, text):
            calls.append((event, text))
            if event == "transcript":
                finished.set()

        recognizer = Mock()
        recognizer.transcribe.return_value = "What is in my hand?"
        recorder = VoiceRecorder(notify, capture=capture, transcriber=recognizer)
        self.assertEqual(calls, [])
        self.assertTrue(recorder.start())
        self.assertTrue(listening.wait(2))
        self.assertFalse(recorder.start())
        recorder.stop()
        self.assertTrue(finished.wait(2))
        self.assertEqual(calls, [
            ("listening", "USB microphone"), ("transcribing", ""), ("transcript", "What is in my hand?"),
        ])
        recognizer.transcribe.assert_called_once_with(b"clip", 44100)
        recorder.close()
        self.assertFalse(recorder.start())

    def test_closing_during_recording_discards_speech(self):
        listening, released = Event(), Event()

        def capture(stop, notify):
            notify("test")
            listening.set()
            stop.wait(2)
            released.set()
            return b"", 16000

        notify, decoder = Mock(), Mock()
        recorder = VoiceRecorder(notify, capture=capture, transcriber=decoder)
        recorder.start()
        self.assertTrue(listening.wait(2))
        recorder.close()
        self.assertTrue(released.wait(2))
        notify.assert_called_once_with("listening", "test")
        decoder.transcribe.assert_not_called()

    def test_microphone_failure_returns_error_and_allows_retry(self):
        failed = Event()
        notify = Mock(side_effect=lambda kind, text: failed.set() if kind == "error" else None)
        recorder = VoiceRecorder(notify, capture=Mock(side_effect=OSError("Microphone unavailable")))
        for _ in range(2):
            failed.clear()
            self.assertTrue(recorder.start())
            self.assertTrue(failed.wait(2))
            notify.assert_called_with("error", "Microphone unavailable")
        recorder.close()


if __name__ == "__main__":
    unittest.main()
