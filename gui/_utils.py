"""Shared GUI helpers.

Keep this module dependency-light: anything imported here is loaded as part
of the GUI bootstrap.
"""

from __future__ import annotations


def resize_to_screen(widget, w: int, h: int, margin: int = 80) -> None:
    """Resize *widget* to w×h, but never larger than the screen it opens on.

    The opening sizes in this app were picked on a desk monitor. On a laptop
    a 1480×940 window is taller than the whole screen: the title bar or the
    bottom row lands out of reach. *margin* leaves room for the title bar and
    the frame, which resize() does not count.

    Only the OPENING size is clamped. No setMaximumSize() — the window can
    still be dragged onto a larger monitor and grown there — and a layout
    minimum larger than the screen still wins, since Qt never resizes below
    it.
    """
    from PySide6.QtGui import QGuiApplication
    scr = None
    parent = widget.parentWidget()
    if parent is not None:
        scr = parent.window().screen()
    if scr is None:
        scr = widget.screen() or QGuiApplication.primaryScreen()
    if scr is not None:
        avail = scr.availableGeometry()
        w = min(int(w), max(640, avail.width() - margin))
        h = min(int(h), max(480, avail.height() - margin))
    widget.resize(int(w), int(h))
