"""Camera-at-submit timing without a microphone, camera, or GUI surface."""

import unittest
from queue import Queue
from unittest.mock import Mock, patch

import operator_app


class VoiceExposureTests(unittest.TestCase):
    def test_manual_auto_and_cancelled_recordings_use_only_their_own_frame(self):
        ui = Mock(closing=False, voice_phase="idle")
        runtime = Mock()
        runtime.snapshot.return_value = (None, {"state": "IDLE"})
        runtime.events = Queue()
        manual, auto, late, typed = (object() for _ in range(4))

        with (patch.object(operator_app, "QApplication") as app,
              patch.object(operator_app, "QTimer") as timer,
              patch.object(operator_app, "OperatorUI", return_value=ui) as view,
              patch.object(operator_app, "OperatorRuntime", return_value=runtime),
              patch.object(operator_app, "VoiceRecorder") as record,
              patch.object(operator_app, "WindowsSpeaker", return_value=Mock(supported=False))):
            def exercise():
                dispatch = view.call_args.args[0]
                receive = record.call_args.args[0]
                refresh = timer.return_value.timeout.connect.call_args.args[0]
                def update(phase, *args):
                    ui.voice_phase = phase
                def submit(transcript):
                    update("idle")
                    dispatch("submit", transcript)
                ui.update_voice.side_effect = update
                ui.submit_transcript.side_effect = submit

                for button, exposure in [(True, manual), (False, auto)]:
                    dispatch("voice")
                    receive("listening", "test mic")
                    refresh()
                    runtime.fresh_exposure.return_value = exposure
                    if button:
                        dispatch("voice")
                        runtime.fresh_exposure.return_value = late
                    receive("transcribing", "")
                    runtime.fresh_exposure.return_value = late
                    receive("transcript", "Try again what is in my hand.")
                    refresh()
                    self.assertIs(runtime.command.call_args.args[2], exposure)

                dispatch("voice")
                receive("listening", "test mic")
                refresh()
                receive("transcribing", "")
                runtime.fresh_exposure.return_value = typed
                dispatch("find", "What am I holding?")
                receive("transcript", "This recorded command was superseded.")
                refresh()
                self.assertEqual(runtime.command.call_args.args, ("find", "What am I holding?", typed))
                self.assertEqual(runtime.command.call_count, 3)
                return 0

            app.instance.return_value.exec.side_effect = exercise
            self.assertEqual(operator_app.main([]), 0)
