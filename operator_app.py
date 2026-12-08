"""Native Robot Eye operator console for the mounted camera or a camera-only station."""

import argparse
from datetime import datetime
import json
from pathlib import Path
from queue import Empty, Queue
import sys
from time import monotonic

import cv2
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from operator_narration import SpokenReplies, WindowsSpeaker
from operator_runtime import OperatorRuntime
from operator_ui import OperatorUI
from operator_voice import VoiceRecorder


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=1)
    parser.add_argument("--port", help="Optional Uno port for the bounded desk survey")
    parser.add_argument("--intent", default="")
    parser.add_argument("--prepare-demo", action="store_true", help="Preload the local speech and held-object models.")
    parser.add_argument("--backend", choices=["auto", "cuda", "mps", "onnx", "cpu"], default="auto")
    parser.add_argument(
        "--record",
        type=Path,
        help="Save operator events and the first acquired target to a new directory",
    )
    args = parser.parse_args(argv)
    log = None
    if args.record:
        args.record.mkdir(parents=True, exist_ok=True)
        try:
            log = (args.record / "session.jsonl").open("x", encoding="utf-8", buffering=1)
        except FileExistsError:
            parser.error("This recording already exists. Choose a fresh directory.")
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("Robot Eye")
    runtime = OperatorRuntime(args.camera, args.port, args.backend)
    presented = None
    voice_events = Queue()
    def voice_event(kind, text):
        # The worker emits this at capture completion, before Whisper runs.
        exposure = runtime.fresh_exposure() if kind == "transcribing" else None
        voice_events.put((kind, text, exposure))

    recorder = VoiceRecorder(voice_event)
    voice_frame = None
    voice_superseded = False
    submitting_voice = False
    speaker = WindowsSpeaker()
    replies = SpokenReplies(speaker, lambda message: runtime.event("audio", message))

    def open_microphone():
        if ui.closing or ui.voice_phase != "loading":
            return
        if voice_superseded or not recorder.start():
            ui.update_voice("idle")

    def dispatch(action, value=None):
        nonlocal voice_superseded, voice_frame
        if action == "speak_replies":
            replies.enabled = bool(value and speaker.supported)
            if not replies.enabled:
                replies.cancel()
            return
        if action == "voice":
            if ui.voice_phase == "listening":
                voice_frame = runtime.fresh_exposure()
                recorder.stop()
                ui.update_voice("transcribing")
            elif ui.voice_phase in ("idle", "error"):
                was_speaking = replies.cancel()
                voice_frame = None
                voice_superseded = False
                ui.update_voice("loading")
                if was_speaking:
                    QTimer.singleShot(200, open_microphone)
                else:
                    open_microphone()
            return
        if action == "submit" and submitting_voice:
            runtime.command("voice_submit", (replies.start_question(), value), voice_frame)
            return
        if action != "pause":
            replies.cancel()
        if action != "pause" and ui.voice_phase in ("loading", "listening", "transcribing"):
            # A deliberately typed command takes precedence over pending speech.
            voice_superseded = True
            voice_frame = None
            recorder.stop()
        if action == "quit":
            runtime.stop.set()
            app.quit()
        elif action == "click":
            hit = ui.viewport.hit_at(value)
            if hit:
                runtime.command("select_id", hit.get("id", hit.get("target_id")), presented)
        else:
            capture = runtime.fresh_exposure() if action in ("submit", "find", "track", "reset") else None
            runtime.command(action, value, presented if action in ("roi", "lock") else capture)

    ui = OperatorUI(dispatch)
    ui.speak_replies.setChecked(replies.enabled)
    if not speaker.supported:
        ui.speak_replies.setEnabled(False)
        ui.speak_replies.setToolTip("Audio replies require Windows speech support. Answers appear on screen.")
    timer = QTimer()
    last_seq = -1
    last_sample = 0.0
    started = monotonic()
    saved = False
    last_preview = 0.0
    recorded_poses = set()

    def write(record):
        if log:
            log.write(json.dumps(record, ensure_ascii=False, default=float) + "\n")

    def refresh():
        nonlocal last_seq, last_sample, saved, presented, last_preview, submitting_voice, voice_frame
        while True:
            try:
                kind, message, exposure = voice_events.get_nowait()
            except Empty:
                break
            if voice_superseded:
                if kind in ("transcript", "error"):
                    ui.update_voice("idle")
            elif kind == "transcript":
                runtime.event("voice", message)
                submitting_voice = True
                try:
                    ui.submit_transcript(message)
                finally:
                    submitting_voice = False
                    voice_frame = None
            else:
                if kind == "transcribing" and voice_frame is None:
                    voice_frame = exposure
                elif kind == "error":
                    voice_frame = None
                ui.update_voice(kind, message)
                if kind in ("listening", "error"):
                    runtime.event("microphone", message)
        while True:
            try:
                kind, message, stamp = runtime.events.get_nowait()
            except Empty:
                break
            ui.add_event(kind, message, stamp[11:19])
            write(dict(type="event", time=stamp, kind=kind, message=message))
        frame, data = runtime.snapshot()
        if ui.voice_phase == "idle":
            spoken = replies.observe(data)
            if spoken:
                runtime.event("spoken", spoken)
            if not replies.enabled and ui.speak_replies.isChecked():
                ui.speak_replies.setChecked(False)
        changed = frame is not None and frame.seq != last_seq
        ui.update_frame(frame.image if changed else None, data)
        if changed:
            presented, last_seq = frame, frame.seq
        now = monotonic()
        if log and changed and now - last_preview >= 2:
            # Replace the last complete view so an operator can inspect the
            # native feed during setup, including before the first detection.
            pending = args.record / "current-view.pending.jpg"
            if cv2.imwrite(str(pending), frame.image, [cv2.IMWRITE_JPEG_QUALITY, 87]):
                try:
                    pending.replace(args.record / "current-view.jpg")
                except PermissionError:
                    pass  # A reader can briefly hold the destination on Windows.
            last_preview = now
        sample_interval = .12 if data.get("query") in ("pen", "hand") else 1.0
        if log and (changed or data.get("fps") == 0) and now - last_sample >= sample_interval:
            last_sample = now
            write(dict(type="sample", seconds=round(now - started, 2), **data))
        angle = data.get("pan_deg")
        if (
            log
            and frame
            and data.get("settled")
            and data.get("observations")
            and angle is not None
            and angle not in recorded_poses
        ):
            cv2.imwrite(str(args.record / f"view-{angle:03d}.jpg"), frame.image)
            recorded_poses.add(angle)
            if not saved:
                ui.video.grab().save(str(args.record / "live-viewport.jpg"), "JPG", 90)
                ui.console.grab().save(str(args.record / "live-console.png"))
        if log and not saved and data["state"] in ("LOCKED", "TRACKING") and data.get("box") and frame:
            if data.get("latency_ms") is not None:
                ui.viewport.repaint()
                ui.console.repaint()
                ok_camera = ui.video.grab().save(str(args.record / "live-viewport.jpg"), "JPG", 90)
                ok_console = ui.console.grab().save(str(args.record / "live-console.png"))
                if ok_camera and ok_console:
                    saved = True
                    write(dict(type="first_lock", time=datetime.now().astimezone().isoformat(), **data))

    if args.intent:
        ui.query.setText(args.intent)
        runtime.command("submit", args.intent)
    timer.timeout.connect(refresh)
    timer.start(33)
    try:
        ui.show()
        runtime.start(recorder.transcriber.prepare if args.prepare_demo else None)
        return app.exec()
    finally:
        timer.stop()
        recorder.close()
        replies.cancel()
        runtime.close()
        if log:
            log.close()


if __name__ == "__main__":
    raise SystemExit(main())
