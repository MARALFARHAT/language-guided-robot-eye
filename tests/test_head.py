import sys
import types
import unittest
from unittest.mock import Mock, patch

from eye_head import Head


class SerialStub:
    def __init__(self, *chunks):
        self.chunks = list(chunks)
        self.writes = []
        self.closed = False

    def read_until(self, separator, size):
        if not self.chunks:
            raise AssertionError("The test did not provide a reply.")
        chunk = self.chunks.pop(0)
        assert len(chunk) <= size
        return chunk

    def write(self, data):
        self.writes.append(data)
        return len(data)

    def close(self):
        self.closed = True


class HeadTests(unittest.TestCase):
    def test_dry_run_sequence_never_opens_a_port(self):
        with patch("eye_head._open_port", side_effect=AssertionError("unexpected open")):
            head = Head()
            self.assertTrue(head.is_dry_run)
            self.assertEqual((head.pan, head.tilt), (90, 90))
            head.angles(-20, 200)
            self.assertEqual((head.pan, head.tilt), (30, 110))
            head.gesture("N")
            head.gesture("S")
            self.assertEqual((head.pan, head.tilt), (30, 110))
            self.assertIsNone(head.distance_mm())
            head.center()
            self.assertEqual((head.pan, head.tilt), (90, 90))
            head.close()
            head.close()
            with self.assertRaises(RuntimeError):
                head.angles(60, 90)

    def test_real_transport_parameters_and_acknowledged_commands(self):
        device = SerialStub(
            b"", b"booting\r\n", b"OK ready ro", b"bot_eye\r\n",
            b"OK C\r\n", b"OK A 145 70\n", b"OK N\n", b"OK S\n", b"D 421\n", b"D NA\n",
        )
        serial = types.SimpleNamespace(
            Serial=Mock(return_value=device), EIGHTBITS=8, PARITY_NONE="N", STOPBITS_ONE=1
        )
        with patch.dict(sys.modules, {"serial": serial}):
            head = Head("COM-test", pan_limits=(35, 145), tilt_limits=(70, 110))
        serial.Serial.assert_called_once_with(
            port="COM-test", baudrate=115200, bytesize=8, parity="N", stopbits=1,
            timeout=0.1, write_timeout=0.5,
        )
        self.assertFalse(head.is_dry_run)
        head.center()
        head.angles(152.1, 63.9)
        self.assertEqual((head.pan, head.tilt), (145, 70))
        head.gesture("N")
        head.gesture("S")
        self.assertEqual(head.distance_mm(), 421)
        self.assertIsNone(head.distance_mm())
        with self.assertRaises(ValueError):
            head.gesture("L 1")
        head.close()
        head.close()
        self.assertTrue(device.closed)
        self.assertEqual(
            device.writes, [b"C\n", b"A 145 70\n", b"N\n", b"S\n", b"D\n", b"D\n", b"L 0\n"]
        )

    def test_missing_ready_closes_without_writing(self):
        device = SerialStub()
        with patch("eye_head._open_port", return_value=device), patch("eye_head.READY_TIMEOUT", 0):
            with self.assertRaisesRegex(TimeoutError, "OK ready robot_eye"):
                Head("COM-test")
        self.assertTrue(device.closed)
        self.assertEqual(device.writes, [])

    def test_unacknowledged_motion_closes_port_and_preserves_last_pose(self):
        for reply in (b"ERR range\n", b"OK C\n", b"OK ready robot_eye\n"):
            with self.subTest(reply=reply):
                device = SerialStub(b"OK ready robot_eye\n", reply)
                with patch("eye_head._open_port", return_value=device):
                    head = Head("COM-test")
                with self.assertRaisesRegex(RuntimeError, "Uno replied"):
                    head.angles(130, 100)
                self.assertEqual((head.pan, head.tilt), (90, 90))
                self.assertTrue(device.closed)

    def test_invalid_range_reading_and_timeout_close_port(self):
        for reply in (b"D nan\n", b"D -1\n", b"D 123 mm\n"):
            with self.subTest(reply=reply):
                device = SerialStub(b"OK ready robot_eye\n", reply)
                with patch("eye_head._open_port", return_value=device):
                    head = Head("COM-test")
                with self.assertRaisesRegex(RuntimeError, "Uno replied"):
                    head.distance_mm()
                self.assertTrue(device.closed)
        device = SerialStub(b"OK ready robot_eye\n")
        with patch("eye_head._open_port", return_value=device):
            head = Head("COM-test")
        with patch("eye_head.REPLY_TIMEOUT", 0), self.assertRaisesRegex(TimeoutError, "reply"):
            head.distance_mm()
        self.assertTrue(device.closed)

    def test_invalid_limits_fail_before_opening_serial(self):
        with patch("eye_head._open_port", side_effect=AssertionError("unexpected open")):
            for limits in ((91, 100), (30, 181), (140, 35)):
                with self.subTest(limits=limits), self.assertRaises(ValueError):
                    Head("COM-test", pan_limits=limits)
