"""Native operator console and selection viewport. Coordinates use camera pixels."""

from collections import Counter
from datetime import datetime
import math
import sys
import time

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QFontMetrics, QImage, QKeySequence, QPainter, QPen, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)


BG, PANEL, BORDER = "#0B0F14", "#11161D", "#1E2631"
MUTED, TEXT = "#8B98A9", "#E6EDF3"
COLORS = {
    "IDLE": MUTED,
    "TRACKING": "#38BDF8",
    "LOCKED": "#10B981",
    "SEARCHING": "#F59E0B",
    "LOST": "#EF4444",
    "ANSWERED": "#10B981",
    "FOUND": "#10B981",
    "NOT FOUND": "#F59E0B",
}
EMPTY = "—"
STYLE = """
QMainWindow, QWidget#body, QScrollArea, QWidget#scrollBody {background:#0B0F14;color:#E6EDF3;}
QWidget {font-family:"Segoe UI";color:#E6EDF3;font-size:13px;}
QFrame#card,QFrame#details {background:#11161D;border:1px solid #1E2631;border-radius:6px;}
QLabel {background:transparent;}
QLabel[role=eyebrow] {color:#8B98A9;font-size:11px;font-weight:600;}
QLabel[role=title] {font-size:26px;font-weight:600;}
QLabel[role=section] {font-size:15px;font-weight:600;}
QLabel[role=muted] {color:#8B98A9;font-size:12px;}
QLabel[role=mono] {font-family:Consolas,monospace;}
QLabel[role=metric] {font:600 20px Consolas,monospace;}
QLabel[role=answer] {background:#112129;border-left:2px solid #38BDF8;color:#E6EDF3;padding:7px 10px;font-size:15px;font-weight:600;}
QLabel[role=unit] {color:#8B98A9;font:12px Consolas,monospace;}
QLineEdit {background:#101820;border:1px solid #334150;border-radius:5px;padding:8px 10px;selection-background-color:#115578;}
QLineEdit:focus {border-color:#38BDF8;}
QPushButton {color:#D7E0E8;background:#19212B;border:1px solid #2C3948;border-radius:4px;font-size:12px;font-weight:600;padding:6px 9px;}
QPushButton:hover {background:#223141;border-color:#537083;}
QPushButton:pressed {background:#0D161E;}
QPushButton:disabled {color:#647183;background:#131920;border-color:#202933;}
QPushButton#primary {background:#38BDF8;border:1px solid #38BDF8;color:#09202C;}
QPushButton#primary:hover {background:#74D1FB;}
QPushButton#primary:disabled {background:#243644;color:#7F94A2;border-color:#314452;}
QPushButton:focus {border-color:#76CFF8;}
QTableWidget {color:#C8D4DF;background:#0E141B;alternate-background-color:#10171F;border:1px solid #1E2631;border-radius:4px;
              gridline-color:#1E2631;selection-background-color:#1D3344;font:12px Consolas,monospace;}
QHeaderView::section {color:#8B98A9;background:#141C25;border:0;border-bottom:1px solid #26313F;padding:4px;text-align:left;font:10px "Segoe UI";}
QScrollBar:vertical {background:#0E141B;width:7px;}
QScrollBar::handle:vertical {background:#33414F;min-height:18px;border-radius:3px;}
QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical {height:0;}
QToolTip {color:#E6EDF3;background:#16202C;border:1px solid #334150;padding:4px;}
"""


def _label(value="", role=None):
    label = QLabel(value)
    label.setTextFormat(Qt.TextFormat.PlainText)
    if role:
        label.setProperty("role", role)
    return label


def _text(label, value):
    if label.text() != value:
        label.setText(value)


def _num(value, digits=0):
    try:
        val = float(value)
        if math.isfinite(val):
            return f"{val:.{digits}f}"
    except (ValueError, TypeError):
        pass
    return EMPTY


def _track_id(value):
    if value in (None, ""):
        return EMPTY
    return f"ID-{value:02d}" if isinstance(value, (int, np.integer)) else str(value)


def _valid_box(value):
    if value is None or len(value) != 4:
        return False
    x, y, right, bottom = value
    return all(math.isfinite(float(v)) for v in value) and right > x and bottom > y


def _pan_offset(data):
    value = data.get("pan_error_px")
    if (
        value is None
        or not data.get("motor")
        or data.get("motor_paused")
        or data.get("state") not in ("LOCKED", "TRACKING", "FOUND")
        or not _valid_box(data.get("box"))
    ):
        return None
    return float(value) if math.isfinite(float(value)) else None


class _Window(QMainWindow):
    def __init__(self, title, on_close=None):
        super().__init__()
        self.on_close = on_close
        self.setWindowTitle(title)
        self.setStyleSheet(STYLE)

    def closeEvent(self, event):
        event.accept()
        if self.on_close:
            self.on_close()


class _Viewport(QWidget):
    def __init__(self, command):
        super().__init__()
        self.command = command
        self.image = QImage()
        self.data = {}
        self.drag_start = self.drag_end = self.hover = None
        self.lock_start = 0.0
        self.lock_key = None
        self.setMouseTracking(True)
        self.setMinimumSize(220, 150)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)

    def present(self, frame, data):
        if frame is None and self.data == data:
            return
        if isinstance(frame, QImage):
            self.image = frame
        elif frame is not None:
            frame = np.ascontiguousarray(frame)
            h, w = frame.shape[:2]
            self.image = QImage(frame.data, w, h, frame.strides[0], QImage.Format.Format_BGR888).copy()
        self.data = data
        state = str(data.get("state", "IDLE")).upper()
        lock = (data.get("target_id"), data.get("label")) if state in ("LOCKED", "TRACKING", "FOUND") else None
        if lock != self.lock_key:
            self.lock_key = lock
            self.lock_start = time.monotonic()
            if lock is not None:
                QTimer.singleShot(330, self.update)
        self.update()

    def source_rect(self):
        full = QRectF(0, 0, self.image.width(), self.image.height())
        crop = self.data.get("display_crop")
        if self.lock_key is None or not _valid_box(crop):
            return full
        chosen = QRectF(QPointF(*crop[:2]), QPointF(*crop[2:])).intersected(full)
        return chosen if not chosen.isEmpty() else full

    def image_rect(self):
        if self.image.isNull():
            return QRectF()
        source = self.source_rect()
        scale = min(self.width() / source.width(), self.height() / source.height())
        w, h = source.width() * scale, source.height() * scale
        return QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h)

    def source_point(self, pos, clip=False):
        rect = self.image_rect()
        if rect.isEmpty() or (not clip and not rect.contains(pos)):
            return None
        source = self.source_rect()
        x = source.left() + (pos.x() - rect.left()) * source.width() / rect.width()
        y = source.top() + (pos.y() - rect.top()) * source.height() / rect.height()
        return (round(min(source.right() - 1, max(source.left(), x))),
                round(min(source.bottom() - 1, max(source.top(), y))))

    def visible_entries(self):
        active = self.data if self.lock_key and _valid_box(self.data.get("box")) else None
        if active is not None:
            yield active
        for item in self.data.get("candidates") or ():
            box = item.get("box")
            if _valid_box(box) and not (
                active is not None
                and (
                    tuple(box) == tuple(active["box"])
                    or (item.get("id") is not None and item["id"] == active.get("target_id"))
                )
            ):
                yield item

    def hit_at(self, point):
        """Return the smallest visible detection at a camera-space (x, y) point."""
        if point is None:
            return None
        x, y = point
        hits = [
            e
            for e in self.visible_entries()
            if e["box"][0] <= x <= e["box"][2] and e["box"][1] <= y <= e["box"][3]
        ]
        return min(
            hits, key=lambda e: (e["box"][2] - e["box"][0]) * (e["box"][3] - e["box"][1]), default=None
        )

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.source_point(event.position()) is not None:
            self.drag_start = self.drag_end = QPointF(event.position())
            self.update()

    def mouseMoveEvent(self, event):
        self.hover = self.source_point(event.position())
        if self.drag_start is not None:
            self.drag_end = QPointF(event.position())
        self.update()

    def mouseReleaseEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton or self.drag_start is None:
            return
        start, end = self.drag_start, QPointF(event.position())
        self.drag_start = self.drag_end = None
        a, b = self.source_point(start, True), self.source_point(end, True)
        if a is None or b is None:
            return
        dx, dy = abs(end.x() - start.x()), abs(end.y() - start.y())
        if max(dx, dy) <= QApplication.startDragDistance():
            if self.hit_at(a) is not None:
                self.command("click", a)
        elif min(dx, dy) >= 4 and min(abs(a[0] - b[0]), abs(a[1] - b[1])) >= 4:
            self.command("roi", (min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])))
        self.update()

    def leaveEvent(self, event):
        self.hover = None
        self.update()
        super().leaveEvent(event)

    def _bracket(self, p, r, color, width):
        arm = min(19, max(3, min(r.width(), r.height()) * 0.22))
        pen = QPen(color, width)
        pen.setCapStyle(Qt.PenCapStyle.SquareCap)
        p.setPen(pen)
        for x, y, dx, dy in (
            (r.left(), r.top(), 1, 1),
            (r.right(), r.top(), -1, 1),
            (r.left(), r.bottom(), 1, -1),
            (r.right(), r.bottom(), -1, -1),
        ):
            p.drawLine(QPointF(x, y), QPointF(x + dx * arm, y))
            p.drawLine(QPointF(x, y), QPointF(x, y + dy * arm))

    @staticmethod
    def _caption_rect(box, width, height, bounds, occupied):
        """Try adjacent corners first; reserve each name's space on the image."""
        width, height = min(width, bounds.width()), min(height, bounds.height())
        best, least_overlap = None, float("inf")
        for y in (box.top() - height - 2, box.top() + 2, box.bottom() + 2, box.bottom() - height - 2):
            for x in (box.left(), box.right() - width):
                x = max(bounds.left(), min(x, bounds.right() - width))
                y = max(bounds.top(), min(y, bounds.bottom() - height))
                place = QRectF(x, y, width, height)
                overlap = 0
                for used in occupied:
                    cross = used.intersected(place)
                    if not cross.isEmpty():
                        overlap += cross.width() * cross.height()
                if not overlap:
                    return place
                if overlap < least_overlap:
                    best, least_overlap = place, overlap
        return best

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#080B0E"))
        rect = self.image_rect()
        if rect.isEmpty():
            p.setPen(QColor(MUTED))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Waiting for camera")
            return
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        source = self.source_rect()
        p.drawImage(rect, self.image, source)
        p.setClipRect(rect)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        sx, sy = rect.width() / source.width(), rect.height() / source.height()

        def point(x, y):
            return QPointF(rect.x() + (x - source.left()) * sx, rect.y() + (y - source.top()) * sy)

        def mapped(box):
            return QRectF(point(*box[:2]), point(*box[2:])).normalized().intersected(rect)

        active = self.data.get("box") if self.lock_key else None
        hover = self.hit_at(self.hover)
        selected_id = self.data.get("selected_id")
        if _valid_box(active):
            r = mapped(active)
            color = QColor(COLORS.get(str(self.data.get("state")).upper(), COLORS["TRACKING"]))
            if self.data.get("display_crop") or _pan_offset(self.data) is not None:
                center = rect.center()
                axis_color = QColor(color)
                axis_color.setAlpha(165)
                p.setPen(QPen(axis_color, 1.2))
                p.drawLine(center - QPointF(0, 7), center + QPointF(0, 7))
                p.drawLine(center - QPointF(7, 0), center + QPointF(7, 0))
                p.drawLine(center, r.center())
            trail = self.data.get("trail") or ()
            for i in range(1, len(trail)):
                fade = QColor(color)
                fade.setAlpha(round(32 + 120 * i / len(trail)))
                p.setPen(QPen(fade, 1.25))
                p.drawLine(point(*trail[i - 1]), point(*trail[i]))
            self._bracket(p, r, color, 3.0 if time.monotonic() - self.lock_start < 0.32 else 2.0)
            c = r.center()
            p.setPen(QPen(color, 1.25))
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                p.drawLine(c + QPointF(3 * dx, 3 * dy), c + QPointF(8 * dx, 8 * dy))
            velocity = self.data.get("velocity")
            if velocity is not None:
                vx, vy = velocity[0] * sx * 0.18, velocity[1] * sy * 0.18
                norm = math.hypot(vx, vy)
                if norm >= 9:
                    unit = QPointF(vx / norm, vy / norm)
                    tip = c + unit * min(64, norm)
                    p.drawLine(c, tip)
                    wing = QPointF(-unit.y(), unit.x()) * 3.5
                    p.drawLine(tip, tip - unit * 7 + wing)
                    p.drawLine(tip, tip - unit * 7 - wing)
        p.setFont(QFont("Consolas", 9))
        metrics = QFontMetrics(p.font())
        captions = []
        occupied = []
        for item in self.visible_entries():
            r = mapped(item["box"])
            if r.isEmpty():
                continue
            title = str(item.get("label") or "")
            if item is self.data:
                color = QColor(COLORS.get(str(item.get("state")).upper(), COLORS["TRACKING"]))
                parts = [_track_id(item.get("target_id")), title]
                if item.get("confidence") is not None:
                    parts.append(_num(item["confidence"], 2))
                title = " · ".join(s for s in parts if s and s != EMPTY)
            else:
                color = QColor("#83CEEA" if item.get("is_match") else "#C5D5DE")
                if selected_id is not None and selected_id == item.get("id"):
                    color = QColor(COLORS["TRACKING"])
                if item is hover:
                    color = QColor(TEXT)
                self._bracket(p, r, color, 1.65 if item.get("is_match") else 1.2)
            if not title:
                continue
            title = metrics.elidedText(title, Qt.TextElideMode.ElideRight, max(1, int(rect.width()) - 16))
            pill = self._caption_rect(
                r, metrics.horizontalAdvance(title) + 14, metrics.height() + 6, rect, occupied
            )
            occupied.append(pill)
            captions.append((pill, title, color))
        # Names stay above the geometry; the focused name gets priority in a crowded frame.
        for pill, title, color in reversed(captions):
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(11, 15, 20, 222))
            p.drawRoundedRect(pill, 3, 3)
            p.setPen(color)
            p.drawText(pill.adjusted(7, 0, -4, 0), Qt.AlignmentFlag.AlignVCenter, title)
        if self.drag_start is not None and self.drag_end is not None:
            roi = QRectF(self.drag_start, self.drag_end).normalized().intersected(rect)
            p.setPen(QPen(QColor(COLORS["TRACKING"]), 1.3, Qt.PenStyle.DashLine))
            p.setBrush(QColor(56, 189, 248, 22))
            p.drawRect(roi)


class OperatorUI:
    """Call on the GUI thread; callbacks carry pixels in original camera coordinates."""

    def __init__(self, on_command):
        if QApplication.instance() is None:
            raise RuntimeError("Create a QApplication before constructing the console.")
        self.on_command = on_command
        self.closing = False
        self.data = {}
        self.voice_phase = "idle"
        self.console = _Window("Robot Eye | Operator console", self._close_windows)
        self.video = _Window("Robot Eye | Camera viewport")
        self.viewport = _Viewport(self._emit)
        self.console_viewport = _Viewport(self._emit)
        self.console_viewport.setAccessibleName("Live camera and target tracking")
        self._build_view()
        self._build_console()
        self._position()
        self.update_frame(None, {"state": "IDLE"})

    def _emit(self, action, payload=None):
        self.on_command(action, payload)

    def _build_view(self):
        root = QWidget(objectName="body")
        layout = QVBoxLayout(root)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.viewport, 1)
        bar = QWidget()
        bar.setStyleSheet("background:#11161D;")
        row = QHBoxLayout(bar)
        row.setContentsMargins(12, 7, 12, 7)
        self.video_info = _label("Camera", "muted")
        self.video_info.setToolTip("Camera source and native frame size")
        row.addWidget(self.video_info)
        row.addStretch()
        self.video_answer = _label("", "section")
        self.video_answer.setWordWrap(True)
        self.video_answer.setAccessibleName("Camera answer")
        row.addWidget(self.video_answer)
        self.video_hint = _label("Click a box to lock  ·  Drag to select a region", "muted")
        row.addWidget(self.video_hint)
        self.video_voice = self._button("Record voice", "voice")
        row.addWidget(self.video_voice)
        layout.addWidget(bar)
        self.video.setCentralWidget(root)

    def _button(self, text, action):
        button = QPushButton(text)
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        button.clicked.connect(lambda: self._emit(action))
        return button

    def _build_console(self):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        body = QWidget(objectName="scrollBody")
        body.setMinimumWidth(345)
        layout = QVBoxLayout(body)
        layout.setContentsMargins(20, 18, 20, 17)
        layout.setSpacing(8)
        heading = QHBoxLayout()
        heading.addWidget(_label("Operator console", "title"))
        heading.addStretch()
        self.state = _label("IDLE")
        self.state.setAlignment(Qt.AlignmentFlag.AlignCenter)
        heading.addWidget(self.state)
        layout.addLayout(heading)
        self.backend = _label("Vision engine", "muted")
        layout.addWidget(self.backend)
        layout.addSpacing(8)
        layout.addWidget(_label("Object query", "section"))
        self.query = QLineEdit()
        self.query.setAccessibleName("Natural-language object query")
        self.query.setPlaceholderText("What’s in my hand?")
        self.query.setClearButtonEnabled(True)
        self.query.returnPressed.connect(self._submit)
        query_row = QHBoxLayout()
        query_row.setSpacing(7)
        query_row.addWidget(self.query, 1)
        self.voice = self._button("Record voice", "voice")
        for window, button in ((self.console, self.voice), (self.video, self.video_voice)):
            shortcut = QShortcut(QKeySequence("Ctrl+Shift+Space"), window)
            shortcut.setAutoRepeat(False)
            shortcut.activated.connect(button.click)
        query_row.addWidget(self.voice)
        layout.addLayout(query_row)
        self.speak_replies = QCheckBox("Speak replies")
        self.speak_replies.setToolTip("Read answers to spoken questions through the Windows speakers.")
        self.speak_replies.setChecked(True)
        self.speak_replies.toggled.connect(lambda checked: self._emit("speak_replies", checked))
        layout.addWidget(self.speak_replies)
        self.voice_status = _label("", "muted")
        self.voice_status.setAccessibleName("Microphone status")
        self.voice_status.setWordWrap(True)
        layout.addWidget(self.voice_status)
        self.update_voice("idle")
        self.answer = _label("", "answer")
        self.answer.setAccessibleName("Answer to object query")
        self.answer.setWordWrap(True)
        layout.addWidget(self.answer)
        row = QHBoxLayout()
        row.setSpacing(7)
        self.find = QPushButton("Find object", objectName="primary")
        self.track = QPushButton("Track object")
        for button, action in ((self.find, "find"), (self.track, "track")):
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.clicked.connect(lambda checked=False, a=action: self._submit(a))
            row.addWidget(button, 1)
        layout.addLayout(row)
        actions = QHBoxLayout()
        actions.setSpacing(6)
        self.lock = self._button("Lock selected", "lock")
        self.clear = self._button("Clear target", "clear")
        self.reset = self._button("Reset search", "reset")
        for button in (self.lock, self.clear, self.reset):
            actions.addWidget(button, 1)
        layout.addLayout(actions)
        self.query.textChanged.connect(self._enable)
        layout.addSpacing(10)
        live_heading = QHBoxLayout()
        live_heading.addWidget(_label("Live telemetry", "section"))
        live_heading.addStretch()
        self.pause_pan = self._button("Pause pan", "pause")
        self.pause_pan.setToolTip("Pause or resume automatic camera pan")
        live_heading.addWidget(self.pause_pan)
        layout.addLayout(live_heading)
        metrics = QHBoxLayout()
        metrics.setSpacing(7)
        self.metrics = {}
        for key, caption, unit in (
            ("fps", "Camera", "fps"),
            ("latency_ms", "Inference", "ms"),
            ("confidence", "Confidence", ""),
        ):
            card = QFrame(objectName="card")
            col = QVBoxLayout(card)
            col.setSpacing(3)
            col.setContentsMargins(10, 8, 9, 9)
            col.addWidget(_label(caption, "muted"))
            digits = QHBoxLayout()
            digits.setSpacing(4)
            value = _label(EMPTY, "metric")
            self.metrics[key] = value
            value.setMinimumWidth(61 if key == "latency_ms" else 48)
            value.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
            digits.addWidget(value, 1)
            if unit:
                digits.addWidget(_label(unit, "unit"), alignment=Qt.AlignmentFlag.AlignBottom)
            col.addLayout(digits)
            metrics.addWidget(card, 1)
        layout.addLayout(metrics)
        panel = QFrame(objectName="details")
        grid = QGridLayout(panel)
        grid.setContentsMargins(12, 10, 12, 10)
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(5)
        self.details = {}
        for index, (key, caption) in enumerate(
            (
                ("label", "Target"),
                ("id", "Target ID"),
                ("box", "Box · x, y, w, h"),
                ("velocity", "Velocity · px/s"),
                ("last_seen", "Last seen"),
                ("zone", "Last seen zone"),
                ("pan_offset", "Horizontal offset"),
                ("guidance", "Search guidance"),
            )
        ):
            name = _label(caption, "muted")
            grid.addWidget(name, index, 0)
            if key == "pan_offset":
                self.pan_offset_caption = name
            value = _label(EMPTY, "mono")
            value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            value.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            if key == "guidance":
                value.setWordWrap(True)
            grid.addWidget(value, index, 1)
            self.details[key] = value
        grid.setColumnStretch(1, 1)
        layout.addWidget(panel)
        layout.addSpacing(9)
        layout.addWidget(_label("Event log", "section"))
        self.log = QTableWidget(0, 3)
        self.log.setAccessibleName("Timestamped system event log")
        self.log.setHorizontalHeaderLabels(["TIME", "EVENT", "DETAIL"])
        self.log.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.log.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.log.setAlternatingRowColors(True)
        self.log.setShowGrid(False)
        self.log.setWordWrap(False)
        self.log.verticalHeader().hide()
        self.log.verticalHeader().setDefaultSectionSize(25)
        self.log.horizontalHeader().setDefaultAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        )
        self.log.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        self.log.horizontalHeader().setStretchLastSection(True)
        self.log.setColumnWidth(0, 72)
        self.log.setColumnWidth(1, 76)
        self.log.setMinimumHeight(120)
        self.log.setMinimumWidth(0)
        layout.addWidget(self.log, 1)
        scroll.setWidget(body)
        scroll.setMinimumWidth(350)
        scroll.setMaximumWidth(470)

        feed = QWidget(objectName="body")
        camera_layout = QVBoxLayout(feed)
        camera_layout.setContentsMargins(16, 18, 0, 16)
        heading = QHBoxLayout()
        heading.addWidget(_label("Live camera", "title"))
        heading.addStretch()
        self.console_resolution = _label("", "muted")
        self.console_resolution.setToolTip("Full camera frame, fitted to this window")
        heading.addWidget(self.console_resolution)
        pop_out = QPushButton("Open full view")
        pop_out.clicked.connect(self.show_video)
        heading.addWidget(pop_out)
        camera_layout.addLayout(heading)
        camera_layout.addWidget(self.console_viewport, 1)
        objects = QHBoxLayout()
        objects.addWidget(_label("Visible objects", "muted"), 0, Qt.AlignmentFlag.AlignTop)
        self.visible_objects = _label(EMPTY)
        self.visible_objects.setAccessibleName("Visible objects")
        self.visible_objects.setWordWrap(True)
        objects.addWidget(self.visible_objects, 1)
        camera_layout.addLayout(objects)
        self.camera_activity = _label("Opening camera…", "mono")
        self.camera_activity.setWordWrap(True)
        camera_layout.addWidget(self.camera_activity)

        main = QWidget(objectName="body")
        columns = QHBoxLayout(main)
        columns.setContentsMargins(0, 0, 0, 0)
        columns.setSpacing(8)
        columns.addWidget(feed, 2)
        columns.addWidget(scroll, 1)
        self.console.setCentralWidget(main)

    def _position(self):
        area = QApplication.primaryScreen().availableGeometry()
        console_width = min(1440, area.width() - 32)
        console_height = min(810, area.height() - 64)
        self.console.setGeometry(
            area.x() + (area.width() - console_width) // 2,
            area.y() + (area.height() - console_height) // 2,
            console_width,
            console_height,
        )
        video_width = min(1200, console_width)
        self.video.resize(video_width, min(console_height, round(video_width * 9 / 16) + 34))

    def show(self):
        self.console.showNormal()
        self.console.show()
        if sys.platform == "win32":
            import ctypes

            dark = ctypes.c_int(1)
            for window in (self.video, self.console):
                ctypes.windll.dwmapi.DwmSetWindowAttribute(
                    int(window.winId()), 20, ctypes.byref(dark), ctypes.sizeof(dark)
                )
        self.console.raise_()
        self.console.activateWindow()
        self.query.setFocus()

    def show_video(self):
        self.video.showNormal()
        self.video.raise_()
        self.video.activateWindow()

    def _close_windows(self):
        if self.closing:
            return
        self.closing = True
        self.console.close()
        self.video.close()
        self._emit("quit")

    def close(self):
        self._close_windows()

    def update_voice(self, phase, message=""):
        """Update microphone controls on the GUI thread; camera updates are independent."""
        if self.closing:
            return
        self.voice_phase = phase
        busy = phase in ("loading", "transcribing")
        listening = phase == "listening"
        caption = "Send voice" if listening else "Record voice"
        for button in (self.voice, self.video_voice):
            button.setText(caption)
            button.setAccessibleName(caption)
            button.setEnabled(not busy)
            button.setToolTip(caption + " (Ctrl+Shift+Space)")
            button.setStyleSheet("background:#3A2024;border-color:#C5626B;color:#FFF0F1;" if listening else "")
        status = {
            "idle": "",
            "loading": "Opening microphone…",
            "listening": "Listening… Click Send voice when you finish.",
            "transcribing": "Transcribing…",
            "error": message or "Microphone unavailable. Type your question or try again.",
        }.get(phase, message)
        _text(self.voice_status, status)
        self.voice_status.setToolTip(message if listening else "")
        self.voice_status.setStyleSheet("color:#FBBF77;" if phase == "error" else "")
        self.voice_status.setVisible(bool(status))
        self._video_message()

    def _video_message(self):
        message = self.data.get("answer") or ""
        if self.voice_phase != "idle":
            message = self.voice_status.text()
        _text(self.video_answer, message)
        self.video_answer.setVisible(bool(message))
        self.video_hint.setVisible(not message)

    def submit_transcript(self, text):
        """Route a completed recording through the same submit path as Enter."""
        if self.closing:
            return
        phrase = text.strip()
        if not phrase:
            self.update_voice("error", "No words heard. Click Record voice and try again.")
            return
        self.update_voice("idle")
        self.query.setText(phrase)
        self._submit()

    def _submit(self, action=None):
        phrase = self.query.text().strip()
        if not phrase:
            return
        first, _, rest = phrase.partition(" ")
        if action is None:
            self._emit("submit", phrase)
            return
        if first.casefold() in ("track", "find") and rest.strip():
            phrase = rest.strip()
        self._emit(action, phrase)

    def _enable(self):
        has_query = bool(self.query.text().strip())
        self.find.setEnabled(has_query)
        self.track.setEnabled(has_query)
        self.lock.setEnabled(
            any(_valid_box(entry.get("box")) for entry in self.data.get("candidates") or ())
            or (self.viewport.lock_key is not None and _valid_box(self.data.get("box")))
        )
        has_target = bool(
            self.data.get("label") or self.data.get("query") or self.data.get("state", "IDLE") != "IDLE"
        )
        self.clear.setEnabled(has_target)
        self.reset.setEnabled(has_target or has_query)

    def update_frame(self, frame, data):
        self.data = dict(data or {})
        self.viewport.present(frame, self.data)
        self.console_viewport.present(self.viewport.image if frame is not None else None, self.data)
        names = Counter(
            item["label"] for item in self.console_viewport.visible_entries() if item.get("label")
        )
        counts = [name if n == 1 else f"{name} ×{n}" for name, n in sorted(names.items())]
        _text(self.visible_objects, "  ·  ".join(counts) or EMPTY)
        answer = self.data.get("answer") or ""
        _text(self.answer, answer)
        self.answer.setVisible(bool(answer))
        self._video_message()
        state = str(self.data.get("state", "IDLE")).upper()
        target = self.data.get("label") or self.data.get("query") or ""
        if self.viewport.image.isNull():
            activity = self.data.get("guidance") if self.data.get("fps") == 0 else "Opening camera…"
        elif self.data.get("fps") == 0:
            activity = "Camera stream interrupted"
        elif str(self.data.get("backend", "")).startswith("Loading "):
            activity = "Camera live · loading object recognition…"
        elif self.data.get("backend") == "Detector unavailable":
            activity = "Object recognition unavailable · see the event log"
        elif self.data.get("held_state"):
            activity = {
                "checking": "Checking your hand",
                "no_hand": "Waiting for a hand in view",
                "uncertain": "Checking the held item",
                "ambiguous": "Checking the held item",
                "detected": "Question answered",
                "error": "Held-item recognition unavailable",
            }.get(self.data["held_state"], "Checking your hand")
        elif state == "IDLE":
            activity = "Recognizing objects"
        else:
            verb = {
                "SEARCHING": "Looking for",
                "LOST": "Lost sight of",
                "LOCKED": "Found",
                "TRACKING": "Tracking",
                "FOUND": "Found",
                "NOT FOUND": "Couldn't find",
            }
            activity = f"{verb.get(state, state.title())} {target}".strip()
        guidance = (
            self.data.get("pan_action") or self.data.get("guidance")
            if not self.viewport.image.isNull() and self.data.get("fps") != 0 and state != "IDLE"
            else None
        )
        _text(self.camera_activity, "  ·  ".join(s for s in (activity, guidance) if s))
        accent = QColor(COLORS.get(state, MUTED))
        if self.state.text() != state or not self.state.styleSheet():
            self.state.setText(state)
            self.state.setStyleSheet(
                "color:%s;background:%s;border:1px solid %s;border-radius:4px;"
                "padding:4px 8px;font:600 11px Consolas;"
                % (accent.name(), accent.darker(490).name(), accent.darker(210).name())
            )
        self._enable()
        self.pause_pan.setVisible(bool(self.data.get("motor")))
        self.pause_pan.setText("Resume pan" if self.data.get("motor_paused") else "Pause pan")
        _text(self.backend, str(self.data.get("backend") or "Vision engine"))
        for key, digits in (("fps", 1), ("latency_ms", 0), ("confidence", 2)):
            _text(self.metrics[key], _num(self.data.get(key), digits))
        box = self.data.get("box")
        coords = EMPTY
        if _valid_box(box):
            coords = ", ".join(_num(v) for v in (box[0], box[1], box[2] - box[0], box[3] - box[1]))
        velocity = self.data.get("velocity")
        offset = _pan_offset(self.data)
        self.pan_offset_caption.setVisible(offset is not None)
        self.details["pan_offset"].setVisible(offset is not None)
        offset_text = EMPTY
        if offset is not None:
            pixels = round(offset)
            side = " right" if pixels > 0 else " left" if pixels < 0 else ""
            offset_text = f"{abs(pixels)} px{side}"
        values = {
            "label": self.data.get("label") or self.data.get("query") or EMPTY,
            "id": _track_id(self.data.get("target_id")),
            "box": coords,
            "velocity": ", ".join(_num(v, 1) for v in velocity[:2]) if velocity is not None else EMPTY,
            "last_seen": self.data.get("last_seen") or EMPTY,
            "zone": self.data.get("zone") or EMPTY,
            "pan_offset": offset_text,
            "guidance": self.data.get("guidance") or self.data.get("scan") or EMPTY,
        }
        for key, value in values.items():
            label = self.details[key]
            raw = str(value)
            _text(label, raw)
            if label.toolTip() != raw:
                label.setToolTip(raw)
        source = str(self.data.get("camera") or "Camera")
        im = self.viewport.image
        resolution = ""
        if not im.isNull():
            resolution = f"{im.width()} × {im.height()}"
            if self.viewport.source_rect().height() < im.height():
                resolution += " · vertical crop"
            source += f"   {resolution}"
        _text(self.console_resolution, resolution)
        _text(self.video_info, source)

    def add_event(self, kind, message, timestamp=None):
        if self.log.rowCount() >= 220:
            self.log.removeRow(0)
        bar = self.log.verticalScrollBar()
        at_bottom = bar.value() >= bar.maximum() - 1
        row = self.log.rowCount()
        self.log.insertRow(row)
        timestamp = str(timestamp or datetime.now().strftime("%H:%M:%S"))
        try:
            clock = datetime.fromisoformat(timestamp).strftime("%H:%M:%S")
        except ValueError:
            clock = timestamp
        for col, value in enumerate((clock, str(kind).upper(), str(message))):
            item = QTableWidgetItem(str(value))
            item.setToolTip(timestamp if col == 0 else str(value))
            if col == 0:
                item.setForeground(QColor(MUTED))
            if col == 1:
                item.setForeground(QColor(COLORS.get(str(kind).upper(), "#92B6CA")))
            self.log.setItem(row, col, item)
        if at_bottom:
            self.log.scrollToBottom()
