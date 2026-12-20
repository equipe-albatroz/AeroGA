"""Logging configuration for AeroGA (console + optional GUI log listeners)."""

from __future__ import annotations

import logging
import sys
import threading
from typing import Callable

from colorlog import ColoredFormatter

LOG_LEVEL = logging.INFO
LOGFORMAT = "  %(log_color)s%(levelname)-8s%(reset)s | %(log_color)s%(message)s%(reset)s"

log = logging.getLogger("AeroGA")
log.setLevel(LOG_LEVEL)
log.propagate = False

if not log.handlers:
    # In PyInstaller windowed mode (--noconsole), sys.stderr can be None
    if sys.stderr is not None:
        _stream = logging.StreamHandler(sys.stderr)
        _stream.setLevel(LOG_LEVEL)
        _stream.setFormatter(ColoredFormatter(LOGFORMAT))
        log.addHandler(_stream)


class _CallbackLogHandler(logging.Handler):
    """Forwards formatted log records to registered GUI/observer callbacks."""

    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self._lock = threading.Lock()
        self._listeners: list[Callable[[str, str], None]] = []

    def add_listener(self, callback: Callable[[str, str], None]) -> None:
        with self._lock:
            if callback not in self._listeners:
                self._listeners.append(callback)

    def remove_listener(self, callback: Callable[[str, str], None]) -> None:
        with self._lock:
            if callback in self._listeners:
                self._listeners.remove(callback)

    def emit(self, record: logging.LogRecord) -> None:
        msg = self.format(record)
        level = record.levelname
        with self._lock:
            listeners = list(self._listeners)
        for cb in listeners:
            try:
                cb(level, msg)
            except Exception:
                # Never break optimization because of a UI log listener
                pass


_callback_handler = _CallbackLogHandler()
_callback_handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%H:%M:%S"))
log.addHandler(_callback_handler)


def add_log_listener(callback: Callable[[str, str], None]) -> None:
    """Register a ``callback(level_name, formatted_message)`` for AeroGA logs."""
    _callback_handler.add_listener(callback)


def remove_log_listener(callback: Callable[[str, str], None]) -> None:
    """Unregister a previously added log listener."""
    _callback_handler.remove_listener(callback)
