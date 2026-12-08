"""Camera-free interaction and image-coordinate regressions for the Qt console."""

import os
import unittest
from unittest.mock import patch

import numpy as np

try:
    from PySide6.QtCore import QPoint, QPointF, QRectF, Qt
    from PySide6.QtGui import QPainter
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
except ImportError:
    QApplication = None
else:
    from operator_ui import OperatorUI


@unittest.skipIf(QApplication is None, "PySide6 GUI dependencies unavailable")
class OperatorUITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict(os.environ, {"QT_QPA_PLATFORM": "offscreen"}):
            cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.calls = []
        self.ui = OperatorUI(lambda action, payload: self.calls.append((action, payload)))
        self.ui.show()
        self.app.processEvents()

    def tearDown(self):
        self.ui.close()
        self.app.processEvents()

    def test_commands_focus_and_status(self):
        self.assertFalse(self.ui.lock.isEnabled())
        self.assertFalse(self.ui.find.isEnabled())
        self.assertTrue(self.ui.pause_pan.isHidden())
        self.ui.query.setText("where is my mouse?")
        QTest.keyClick(self.ui.query, Qt.Key.Key_Return)
        self.ui.query.setText("find my mouse")
        self.ui.track.click()
        self.ui.find.click()
        box = (20, 30, 90, 80)
        self.ui.update_frame(
            None,
            {
                "state": "LOCKED",
                "label": "computer mouse",
                "box": box,
                "target_id": 5,
                "confidence": 0.893,
                "fps": 29.7,
                "latency_ms": 95,
                "velocity": (11, -1),
                "zone": "bottom left",
                "motor": True,
            },
        )
        self.assertEqual(self.ui.details["box"].text(), "20, 30, 70, 50")
        self.assertEqual(self.ui.details["id"].text(), "ID-05")
        self.assertEqual(self.ui.metrics["confidence"].text(), "0.89")
        self.assertEqual(self.ui.state.text(), "LOCKED")
        self.ui.lock.click()
        self.ui.clear.click()
        self.ui.reset.click()
        self.ui.pause_pan.click()
        self.assertEqual(
            self.calls,
            [
                ("submit", "where is my mouse?"),
                ("track", "my mouse"),
                ("find", "my mouse"),
                ("lock", None),
                ("clear", None),
                ("reset", None),
                ("pause", None),
            ],
        )
        self.ui.update_frame(None, {"state": "SEARCHING", "motor": True, "motor_paused": True})
        self.assertEqual(self.ui.pause_pan.text(), "Resume pan")
        self.assertEqual(self.ui.metrics["confidence"].text(), "—")
        self.ui.add_event("command", "Find my mouse", "16:01:00")
        self.assertEqual(self.ui.log.item(0, 0).text(), "16:01:00")
        self.assertEqual(self.ui.log.item(0, 2).text(), "Find my mouse")
        self.ui.console.close()
        self.assertEqual(self.calls.count(("quit", None)), 1)
        self.assertFalse(self.ui.console.isVisible())

    def test_voice_button_and_shortcut_submit_through_the_typed_command_path(self):
        self.ui.query.setText("find a cup")
        self.assertEqual(self.calls, [])
        self.assertTrue(self.ui.voice_status.isHidden())
        self.ui.voice.click()
        self.assertEqual(self.calls, [("voice", None)])
        self.ui.update_voice("loading")
        self.assertFalse(self.ui.voice.isEnabled())
        self.ui.update_voice("listening")
        self.assertEqual(self.ui.voice.text(), "Send voice")
        self.assertIn("Listening", self.ui.voice_status.text())
        self.ui.query.setFocus()
        modifiers = Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier
        QTest.keyClick(self.ui.query, Qt.Key.Key_Space, modifiers)
        self.assertEqual(self.calls, [("voice", None), ("voice", None)])
        self.assertEqual(self.ui.query.text(), "find a cup")
        self.ui.update_voice("transcribing")
        self.ui.voice.click()
        self.assertEqual(len(self.calls), 2)
        self.ui.submit_transcript("  what is in my hand  ")
        self.assertEqual(self.calls[-1], ("submit", "what is in my hand"))
        self.assertEqual(self.ui.query.text(), "what is in my hand")

        self.assertEqual(self.ui.voice.text(), "Record voice")
        self.assertTrue(self.ui.voice_status.isHidden())
        self.ui.submit_transcript("   ")
        self.assertEqual(len(self.calls), 3)
        self.assertTrue(self.ui.voice.isEnabled())
        self.assertIn("No words", self.ui.voice_status.text())
        self.ui.update_voice("error", "Microphone access is disabled.")
        self.assertEqual(self.ui.voice_status.text(), "Microphone access is disabled.")
        self.assertEqual(self.ui.query.text(), "what is in my hand")

    def test_speak_replies_toggle_is_separate_from_recording(self):
        self.assertTrue(self.ui.speak_replies.isChecked())
        self.ui.speak_replies.click()
        self.assertEqual(self.calls, [("speak_replies", False)])
        self.assertEqual(self.ui.voice_phase, "idle")
        self.ui.speak_replies.click()
        self.assertEqual(self.calls[-1], ("speak_replies", True))

    def test_full_view_shows_held_answer_for_confirmed_and_uncertain_evidence(self):
        self.ui.show_video()
        for response in ("You’re holding a pen.", "I can see your hand, but I can’t identify the item."):
            self.ui.update_frame(None, {"state": "ANSWERED", "query": "held object", "answer": response})
            self.assertEqual(self.ui.answer.text(), response)
            self.assertEqual(self.ui.video_answer.text(), response)
            self.assertFalse(self.ui.video_answer.isHidden())
            self.assertTrue(self.ui.video_hint.isHidden())
        self.ui.update_frame(None, {"state": "IDLE"})
        self.assertTrue(self.ui.video_answer.isHidden())
        self.assertFalse(self.ui.video_hint.isHidden())
        self.ui.video_voice.click()
        self.assertEqual(self.calls[-1], ("voice", None))
        self.ui.update_voice("listening")
        self.assertIn("Listening", self.ui.video_answer.text())
        self.assertEqual(self.ui.video_voice.text(), "Send voice")
        self.ui.update_voice("idle")
        frame = np.full((90, 160, 3), 48, np.uint8)
        self.ui.update_frame(frame, {"state": "ANSWERED", "held_state": "detected", "answer": "That’s a mouse."})
        self.assertEqual(self.ui.camera_activity.text(), "Question answered")

    def test_console_paints_live_frames_with_full_view_closed(self):
        preview = self.ui.console_viewport
        self.assertTrue(self.ui.console.isAncestorOf(preview))
        self.assertTrue(preview.isVisible())
        self.assertFalse(preview.visibleRegion().isEmpty())
        self.assertFalse(self.ui.video.isVisible())

        def assert_live_frame(level):
            frame = np.full((90, 160, 3), level, np.uint8)
            self.ui.update_frame(frame, {"state": "SEARCHING"})
            self.app.processEvents()
            self.assertEqual(self.ui.console_resolution.text(), "160 × 90")
            image = preview.grab().toImage()
            self.assertEqual(image.pixelColor(image.rect().center()).red(), level)

        assert_live_frame(30)
        assert_live_frame(180)
        self.ui.show_video()
        self.app.processEvents()
        self.assertTrue(self.ui.video.isVisible())
        self.ui.video.close()
        self.assertTrue(self.ui.console.isVisible())
        self.assertNotIn(("quit", None), self.calls)
        assert_live_frame(85)

    def test_click_and_drag_in_embedded_camera_use_source_coordinates(self):
        preview = self.ui.console_viewport
        frame = np.zeros((90, 160, 3), np.uint8)
        box = (40, 20, 110, 70)
        self.ui.update_frame(frame, {"state": "TRACKING", "target_id": 3, "label": "pen", "box": box})
        self.app.processEvents()
        rect = preview.image_rect()

        def pixel(x, y):
            return QPoint(round(rect.x() + x * rect.width() / 160), round(rect.y() + y * rect.height() / 90))

        overlay = preview.grab().toImage()
        corner = pixel(box[2], box[3])
        scale = overlay.devicePixelRatio()
        color = overlay.pixelColor(round(corner.x() * scale), round(corner.y() * scale))
        self.assertGreater(color.blue(), 120)
        self.assertGreater(color.green(), color.red())
        QTest.mouseClick(preview, Qt.MouseButton.LeftButton, pos=pixel(80, 45))
        self.assertEqual(self.calls[-1], ("click", (80, 45)))
        QTest.mousePress(preview, Qt.MouseButton.LeftButton, pos=pixel(100, 65))
        QTest.mouseMove(preview, pixel(45, 25))
        QTest.mouseRelease(preview, Qt.MouseButton.LeftButton, pos=pixel(45, 25))
        self.assertEqual(self.calls[-1], ("roi", (45, 25, 100, 65)))

    def test_pan_center_marker_and_status_for_object_and_hand_follow(self):
        image = np.zeros((120, 200, 3), np.uint8)
        data = dict(
            state="TRACKING", label="pen", target_id=3, box=(142, 66, 178, 94),
            motor=True, pan_deg=120, pan_error_px=60, pan_action="Panning right",
        )
        self.ui.show_video()
        self.ui.update_frame(image, data)
        self.app.processEvents()
        self.assertIn("Panning right", self.ui.camera_activity.text())
        self.assertEqual(self.ui.details["pan_offset"].text(), "60 px right")

        def blue_at(view, x, y):
            bounds = view.image_rect()
            overlay = view.grab().toImage()
            scale = overlay.devicePixelRatio()
            px = round((bounds.x() + x * bounds.width() / 200) * scale)
            py = round((bounds.y() + y * bounds.height() / 120) * scale)
            return max(overlay.pixelColor(px, py + dy).blue() for dy in (-1, 0, 1))

        for label in ("pen", "hand"):
            self.ui.update_frame(None, data | {"label": label})
            self.app.processEvents()
            self.assertFalse(self.ui.details["pan_offset"].isHidden())
            for view in (self.ui.console_viewport, self.ui.viewport):
                self.assertGreater(blue_at(view, 100, 60), 30)
                self.assertGreater(blue_at(view, 130, 70), 30)
        for change in (
            {"motor_paused": True}, {"motor": False},
            {"state": "SEARCHING"}, {"pan_error_px": None},
        ):
            with self.subTest(change=change):
                self.ui.update_frame(None, data | change)
                self.app.processEvents()
                self.assertTrue(self.ui.details["pan_offset"].isHidden())
                self.assertEqual(blue_at(self.ui.console_viewport, 130, 70), 0)

    def test_follow_crop_preserves_visible_pixels_clicks_and_rois_in_both_windows(self):
        frame = np.zeros((100, 200, 3), np.uint8)
        frame[45:55, 35:45, 2] = 200
        crop = (0, 30, 200, 90)
        box = (40, 35, 80, 70)
        data = dict(state="TRACKING", label="hand", target_id=2, display_crop=crop, box=box)
        self.ui.show_video()
        self.ui.update_frame(frame, data)
        self.app.processEvents()
        self.assertIn("vertical crop", self.ui.console_resolution.text())
        for view in (self.ui.console_viewport, self.ui.viewport):
            rect = view.image_rect()
            def pixel(x, y):
                return QPoint(round(rect.left() + x * rect.width() / 200),
                              round(rect.top() + (y - 30) * rect.height() / 60))

            self.assertEqual(view.source_point(rect.center()), (100, 60))
            self.assertEqual(view.source_point(QPointF(rect.center().x(), rect.top()-20), True)[1], 30)
            self.assertEqual(view.source_point(QPointF(rect.center().x(), rect.bottom()+20), True)[1], 89)
            painted = view.grab().toImage()
            p = pixel(43, 52)
            ratio = painted.devicePixelRatio()
            self.assertGreater(painted.pixelColor(round(p.x()*ratio), round(p.y()*ratio)).red(), 150)
            QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=pixel(60, 52))
            self.assertEqual(self.calls[-1], ("click", (60, 52)))
            QTest.mousePress(view, Qt.MouseButton.LeftButton, pos=pixel(35, 40))
            QTest.mouseRelease(view, Qt.MouseButton.LeftButton, pos=pixel(75, 68))
            self.assertEqual(self.calls[-1], ("roi", (35, 40, 75, 68)))
        self.ui.update_frame(None, data | {"state": "FOUND"})
        self.assertEqual(self.ui.viewport.source_rect().height(), 60)
        self.ui.update_frame(None, {"state": "LOST"})
        self.assertEqual(self.ui.viewport.source_rect().height(), 100)
        self.assertEqual(self.ui.console_viewport.source_point(self.ui.console_viewport.image_rect().center()), (100, 50))

    def test_hit_reverse_drag_and_letterbox_after_resizing(self):
        frame = np.zeros((320, 640, 3), dtype=np.uint8)
        candidates = [{"id": 6, "box": (215, 90, 430, 250)}, {"id": 7, "box": (300, 143, 350, 190)}]
        self.ui.update_frame(frame, {"state": "IDLE", "candidates": candidates})
        view = self.ui.viewport
        self.ui.show_video()
        self.ui.video.resize(650, 680)
        self.app.processEvents()
        rect = view.image_rect()
        self.assertGreater(rect.top(), 10)

        def pixel(x, y):
            return QPoint(round(rect.x() + x * rect.width() / 640), round(rect.y() + y * rect.height() / 320))

        self.assertEqual(view.hit_at((320, 160))["id"], 7)
        QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=pixel(320, 160))
        self.assertEqual(self.calls[-1][0], "click")
        self.assertLessEqual(max(abs(a - b) for a, b in zip(self.calls[-1][1], (320, 160))), 1)
        QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=QPoint(100, 2))
        QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=pixel(15, 25))
        self.assertEqual(len(self.calls), 1)
        QTest.mousePress(view, Qt.MouseButton.LeftButton, pos=pixel(310, 185))
        QTest.mouseMove(view, pixel(92, 6))
        QTest.mouseRelease(view, Qt.MouseButton.LeftButton, pos=pixel(92, 6))
        self.assertEqual(self.calls[-1][0], "roi")
        self.assertLessEqual(max(abs(a - b) for a, b in zip(self.calls[-1][1], (92, 6, 310, 185))), 1)
        self.ui.video.resize(720, 290)
        self.app.processEvents()
        rect = view.image_rect()
        self.assertGreater(rect.left(), 4)
        self.assertIsNone(view.source_point(QPointF(rect.left() - 3, rect.center().y())))
        self.assertEqual(view.source_point(rect.center()), (320, 160))

    def test_full_precision_readouts_and_iso_events(self):
        data = {
            "state": "TRACKING",
            "target_id": np.int32(125),
            "label": "black pen",
            "box": (1024, 460, 1218, 544),
            "confidence": 0.461,
            "latency_ms": 1367.1,
        }
        self.ui.update_frame(None, data)
        self.assertEqual(self.ui.details["box"].text(), "1024, 460, 194, 84")
        self.assertEqual(self.ui.details["id"].text(), "ID-125")
        self.assertEqual(self.ui.metrics["latency_ms"].text(), "1367")
        self.assertEqual(self.ui.metrics["confidence"].text(), "0.46")
        self.ui.add_event("acquire", "ID-125", "2026-12-08T17:24:18.120+09:00")
        self.assertEqual(self.ui.log.item(0, 0).text(), "17:24:18")

    def test_visible_names_render_in_both_views_and_location_answer_clears(self):
        frame = np.full((180, 320, 3), 55, np.uint8)
        items = [
            {"id": "scene:1", "label": "doll", "box": (25, 25, 80, 75)},
            {"id": "scene:2", "label": "pen", "box": (98, 80, 200, 90)},
            {"id": "scene:3", "label": "pen", "box": (135, 100, 240, 110)},
        ]
        self.ui.update_frame(frame, {"state": "IDLE", "candidates": items})
        self.assertEqual(self.ui.visible_objects.text(), "doll  ·  pen ×2")
        self.assertEqual(self.ui.camera_activity.text(), "Recognizing objects")
        self.assertTrue(self.ui.answer.isHidden())
        self.ui.show_video()
        self.app.processEvents()
        for view in (self.ui.viewport, self.ui.console_viewport):
            captions = []
            draw_text = QPainter.drawText

            def collect(painter, *args):
                captions.append(args[-1])
                return draw_text(painter, *args)

            with patch.object(QPainter, "drawText", collect):
                view.grab()
            self.assertCountEqual(captions, ["doll", "pen", "pen"])

        focused = dict(items[0], id=12, is_match=True)
        self.ui.update_frame(
            None,
            {
                "state": "TRACKING",
                "target_id": 12,
                "label": "doll",
                "box": focused["box"],
                "confidence": 0.66,
                "candidates": [focused, *items[1:]],
                "answer": "The doll is on the upper left.",
            },
        )
        self.assertEqual(self.ui.visible_objects.text(), "doll  ·  pen ×2")
        self.assertFalse(self.ui.answer.isHidden())
        self.assertEqual(self.ui.answer.text(), "The doll is on the upper left.")
        self.ui.update_frame(None, {"state": "IDLE", "candidates": []})
        self.assertTrue(self.ui.answer.isHidden())
        self.assertEqual(self.ui.visible_objects.text(), "—")

    def test_labels_for_overlapping_boxes_stay_in_image_and_separate(self):
        place = self.ui.viewport._caption_rect
        bounds = QRectF(15, 30, 250, 150)
        box = QRectF(12, 31, 100, 75)
        first = place(box, 60, 18, bounds, [])
        second = place(box, 60, 18, bounds, [first])
        self.assertTrue(bounds.contains(first) and bounds.contains(second))
        self.assertFalse(first.intersects(second))
