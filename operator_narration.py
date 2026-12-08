"""Short spoken answers for voice requests in the local operator console."""

import importlib.util
import sys
from time import monotonic


class WindowsSpeaker:
    """Use the Windows speech queue on the Qt thread; Speak returns immediately."""

    def __init__(self):
        self.supported = sys.platform == "win32" and importlib.util.find_spec("win32com") is not None
        self.voice = None

    def say(self, text):
        if self.voice is None:
            from win32com.client import Dispatch
            self.voice = Dispatch("SAPI.SpVoice")
        # SAPI asynchronous plain text. A detector label is never speech markup.
        self.voice.Speak(text, 1 | 16)

    def silence(self):
        if self.voice is None or self.voice.WaitUntilDone(0):
            return False
        # Purge queued/current audio synchronously before opening the microphone.
        self.voice.Speak("", 2 | 16)
        return True


class SpokenReplies:
    def __init__(self, speaker, on_error):
        self.speaker = speaker
        self.on_error = on_error
        self.enabled = speaker.supported
        self.sequence = 0
        self.pending = None
        self.follow_target = None
        self.follow_since = None

    def cancel(self):
        self.pending = self.follow_target = self.follow_since = None
        try:
            return self.speaker.silence()
        except Exception as exc:
            self._failed(exc)
            return False

    def _failed(self, exc):
        self.enabled = False
        self.pending = None
        self.on_error(f"Spoken replies unavailable: {exc}")

    def start_question(self):
        self.sequence += 1
        self.pending = self.sequence if self.enabled else None
        self.follow_target = self.follow_since = None
        return self.sequence

    def observe(self, data, now=None):
        """Choose one outcome from the matching spoken turn, even across retargets."""
        if self.pending is None or data.get("voice_token") != self.pending:
            return None
        answer = data.get("answer") or ""
        if not answer:
            return None
        ready = (data.get("reply_notice") or data.get("search_outcome")
                 or data.get("held_state") in ("detected", "error") or data.get("following_centered"))
        if not ready:
            following = (data.get("query_action") == "track" and data.get("target_id") is not None
                         and data.get("state") in ("LOCKED", "TRACKING") and data.get("box") is not None)
            if not following:
                self.follow_target = self.follow_since = None
                return None
            now = monotonic() if now is None else now
            if self.follow_target != data["target_id"]:
                self.follow_target, self.follow_since = data["target_id"], now
            if now - self.follow_since < 2.5:
                return None
            label = data.get("label") or data.get("query")
            if not label:
                return None
            subject = "your hand" if label == "hand" else f"the {label}"
            answer = f"I'm tracking {subject}."
        self.pending = None
        try:
            self.speaker.say(answer)
        except Exception as exc:
            self._failed(exc)
            return None
        return answer
