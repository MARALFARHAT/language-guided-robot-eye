"""Synchronous interface to the robot-eye Uno, with a serial-free dry-run mode."""

from contextlib import suppress
from time import monotonic


READY_TIMEOUT = 8.0  # Opening the port usually resets an Uno into its bootloader.
REPLY_TIMEOUT = 2.5
MAX_LINE_BYTES = 160


def _open_port(port):
    import serial

    return serial.Serial(
        port=port,
        baudrate=115200,
        bytesize=serial.EIGHTBITS,
        parity=serial.PARITY_NONE,
        stopbits=serial.STOPBITS_ONE,
        timeout=0.1,
        write_timeout=0.5,
    )


def _check_limits(limits):
    low, high = limits
    if not (isinstance(low, int) and isinstance(high, int) and 0 <= low <= 90 <= high <= 180):
        raise ValueError("Servo limits must be integer degrees in [0, 180] and include 90.")
    return low, high


def _clamp_angle(value, limits):
    low, high = limits
    return max(low, min(high, round(value)))


class Head:
    """Open an Uno port, or keep an in-memory pose when port is None."""

    def __init__(self, port=None, pan_limits=(30, 150), tilt_limits=(60, 110)):
        self.pan_limits = _check_limits(pan_limits)
        self.tilt_limits = _check_limits(tilt_limits)
        self.pan = self.tilt = 90
        self.is_dry_run = port is None
        self._closed = False
        self._serial = None
        if self.is_dry_run:
            return

        self._serial = _open_port(port)
        try:
            deadline = monotonic() + READY_TIMEOUT
            while self._read_line(deadline, f"OK ready robot_eye on {port}") != "OK ready robot_eye":
                pass
        except BaseException:
            # On an unrecognized port, release the handle without writing to it.
            self._disconnect()
            raise

    def _read_line(self, deadline, expected):
        pending = bytearray()
        while monotonic() < deadline:
            chunk = self._serial.read_until(b"\n", MAX_LINE_BYTES - len(pending))
            pending.extend(chunk)
            if pending.endswith(b"\n"):
                return pending.decode("ascii", errors="replace").strip()
            if len(pending) >= MAX_LINE_BYTES:
                raise RuntimeError(f"Oversize serial reply while waiting for {expected}")
        raise TimeoutError(f"Timed out waiting for {expected}.")

    def _reply(self, command):
        if self._closed:
            raise RuntimeError("The head connection is closed.")
        code = command.split()[0]
        if self.is_dry_run:
            return ["D", "NA"] if code == "D" else ["OK", code]

        try:
            message = (command + "\n").encode("ascii")
            if self._serial.write(message) != len(message):
                raise OSError(f"Incomplete serial write for {command!r}.")
            reply = self._read_line(monotonic() + REPLY_TIMEOUT, f"a reply to {command!r}")
            fields = reply.split()
            if code == "D" and len(fields) == 2 and fields[0] == "D":
                if fields[1] == "NA" or (fields[1].isascii() and fields[1].isdecimal()):
                    return fields
            elif code != "D" and fields[:2] == ["OK", code]:
                return fields
            raise RuntimeError(f"Uno replied {reply!r} to {command!r}.")
        except BaseException:
            # Do not accept a late acknowledgment as the reply to a future command.
            self.close()
            raise

    def center(self):
        self._reply("C")
        self.pan = self.tilt = 90

    def light_off(self):
        self._reply("L 0")

    def angles(self, pan, tilt):
        pan = _clamp_angle(pan, self.pan_limits)
        tilt = _clamp_angle(tilt, self.tilt_limits)
        self._reply(f"A {pan} {tilt}")
        self.pan, self.tilt = pan, tilt

    def gesture(self, command):
        if command not in ("N", "S"):
            raise ValueError("Gesture must be 'N' (nod) or 'S' (shake).")
        self._reply(command)

    def distance_mm(self):
        _, value = self._reply("D")
        return None if value == "NA" else int(value)

    def _disconnect(self):
        self._closed = True
        if self._serial is not None:
            with suppress(OSError):
                self._serial.close()
            self._serial = None

    def close(self):
        """Release the port. A connected Uno receives a best-effort laser-off command."""
        try:
            if self._serial is not None:
                with suppress(OSError):
                    self._serial.write(b"L 0\n")
        finally:
            self._disconnect()
