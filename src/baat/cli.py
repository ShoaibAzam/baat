"""Helpers shared by the command-line scripts."""

import sys


def setup_console() -> None:
    """Make printing safe on any console.

    Windows consoles often use a legacy code page (e.g. cp1252) that can't
    show characters such as ≥ → ▲; without this, printing them crashes the
    script. Output becomes UTF-8, and anything the console still can't show
    is replaced instead of raising an error.
    """
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except (ValueError, OSError):
                pass
