import unittest
from unittest.mock import Mock

from operator_narration import SpokenReplies, WindowsSpeaker


class SpokenReplyTests(unittest.TestCase):
    def setUp(self):
        self.speaker = Mock(supported=True)
        self.errors = []
        self.replies = SpokenReplies(self.speaker, self.errors.append)

    def test_only_fresh_spoken_question_can_report_an_outcome_once(self):
        found = {"search_outcome": "NOT FOUND", "answer": "I couldn't find the case in the desk range."}
        self.replies.observe(found)
        first = self.replies.start_question()
        second = self.replies.start_question()
        self.replies.observe(found | {"voice_token": first})
        self.replies.observe({"voice_token": second, "answer": "Searching…"})
        self.speaker.say.assert_not_called()
        for _ in range(3):
            self.replies.observe(found | {"voice_token": second})
        self.speaker.say.assert_called_once_with(found["answer"])

    def test_centered_follows_can_reply_immediately_and_offcenter_follows_wait(self):
        data = dict(query_action="track", state="TRACKING", target_id=3, label="hand", box=(0, 0, 100, 100),
                    answer="I see your hand. Checking its position.", voice_token=self.replies.start_question())
        self.replies.observe(data, 10)
        self.replies.observe(data, 11)
        self.speaker.say.assert_not_called()
        centered = data | {"following_centered": True, "answer": "I'm following your hand. It's in the middle of the frame."}
        self.replies.observe(centered, 12)
        self.replies.observe(centered, 13)
        self.speaker.say.assert_called_once_with(centered["answer"])
        self.speaker.say.reset_mock()
        data["voice_token"] = self.replies.start_question()
        self.replies.observe(data, 20)
        self.replies.observe(data | {"state": "LOST", "box": None}, 22)
        self.replies.observe(data, 25)
        self.speaker.say.assert_not_called()
        self.replies.observe(data, 28)
        self.speaker.say.assert_called_once_with("I'm tracking your hand.")

    def test_cancel_or_mute_discards_pending_recognition(self):
        token = self.replies.start_question()
        self.speaker.silence.return_value = True
        self.assertTrue(self.replies.cancel())
        self.replies.observe(dict(voice_token=token, held_state="detected", answer="You're holding a pen."))
        self.replies.enabled = False
        token = self.replies.start_question()
        self.replies.observe(dict(voice_token=token, reply_notice=True, answer="Tracking stopped."))
        self.speaker.say.assert_not_called()

    def test_device_failure_keeps_screen_answer_and_blocks_retries(self):
        token = self.replies.start_question()
        self.speaker.say.side_effect = RuntimeError("audio output unavailable")
        data = dict(voice_token=token, held_state="detected", answer="You're holding a pen.")
        self.assertIsNone(self.replies.observe(data))
        self.assertFalse(self.replies.enabled)
        self.assertEqual(len(self.errors), 1)
        self.replies.observe(data)
        self.speaker.say.assert_called_once()

    def test_local_speaker_cancels_in_progress_audio_synchronously(self):
        speaker = WindowsSpeaker()
        speaker.voice = Mock()
        speaker.voice.WaitUntilDone.return_value = False
        self.assertTrue(speaker.silence())
        speaker.voice.Speak.assert_called_once_with("", 2 | 16)
        speaker.voice.WaitUntilDone.return_value = True
        self.assertFalse(speaker.silence())
