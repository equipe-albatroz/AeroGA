"""Structured error logging for AeroGA."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Iterable, Optional

from AeroGA.Utilities.paths import get_output_dir


class ErrorType:
    """Records an exception with stack trace to a writable ``Logs/error.log`` file."""

    def __init__(
        self,
        type: str,
        message: str,
        source: str,
        traceback_info: Optional[Iterable] = None,
    ) -> None:
        self.type = type
        self.message = message
        self.source = source
        self.stack_trace = list(traceback_info) if traceback_info is not None else []
        self._register_error()

    def __str__(self) -> str:
        return f"Source: {self.source}\nType: {self.type}\nMessage: {self.message}"

    def _register_error(self) -> None:
        now = datetime.now()
        current_time = now.strftime("%Y-%m-%d %H:%M:%S")

        try:
            logs_dir: Path = get_output_dir("Logs")
            log_path = logs_dir / "error.log"
            with open(log_path, "a", encoding="utf-8") as file:
                file.write(f"{current_time} - {str(self)}\n")
                if self.stack_trace:
                    file.write("Stack trace:\n")
                    for frame in self.stack_trace:
                        file.write(f"  File '{frame.filename}', line {frame.lineno}, in {frame.name}\n")
                        if frame.line:
                            file.write(f"    {frame.line.strip()}\n")
                file.write("\n")
        except OSError:
            # Avoid crashing if filesystem is read-only
            pass
