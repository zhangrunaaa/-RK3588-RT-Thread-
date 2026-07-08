"""
Cross-platform keyboard input module.
Replaces Windows-only msvcrt with a Linux-compatible implementation.

Two usage modes:

Mode 1 - Simple (backward compatible):
    from _keypress import kbhit, getch
    if kbhit():
        ch = getch()

Mode 2 - Persistent raw mode (recommended, no terminal flashing):
    from _keypress import init_keyboard, restore_keyboard, kbhit, getch
    init_keyboard()
    ...
    if kbhit():
        ch = getch()
    ...
    restore_keyboard()
"""
import sys
import tty
import termios
import select

_old_term_settings = None
_fd = None
_key_buffer = None
_in_init_mode = False  # True when init_keyboard() was called


def init_keyboard():
    """Set terminal to raw mode once. Call restore_keyboard() at exit."""
    global _old_term_settings, _fd, _in_init_mode
    _fd = sys.stdin.fileno()
    _old_term_settings = termios.tcgetattr(_fd)
    tty.setraw(_fd)
    _in_init_mode = True


def restore_keyboard():
    """Restore terminal to original settings."""
    global _old_term_settings, _fd, _in_init_mode
    if _old_term_settings is not None and _fd is not None:
        try:
            termios.tcsetattr(_fd, termios.TCSADRAIN, _old_term_settings)
        except Exception:
            pass
        _old_term_settings = None
        _in_init_mode = False


def _read_byte(timeout=None):
    """
    Read one byte with timeout (0=no wait, None=block forever).

    If init_keyboard() was called, uses persistent raw mode.
    Otherwise sets/restores raw mode per call (backward compatible).
    """
    global _fd, _old_term_settings

    if not _in_init_mode:
        # Backward compat: set raw mode just for this read
        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        tty.setraw(fd)
        try:
            rlist, _, _ = select.select([sys.stdin], [], [], timeout)
            if rlist:
                ch = sys.stdin.buffer.read(1)
                if ch == b'\x1b':
                    r2, _, _ = select.select([sys.stdin], [], [], 0.05)
                    if r2:
                        bracket = sys.stdin.buffer.read(1)
                        if bracket == b'[':
                            arrow = sys.stdin.buffer.read(1)
                            mapping = {
                                b'A': b'\xe0H', b'B': b'\xe0P',
                                b'C': b'\xe0M', b'D': b'\xe0K',
                            }
                            return mapping.get(arrow, ch)
                        return b'\x00'
                    return ch
                return ch
            return None
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)
    else:
        # Persistent raw mode (set by init_keyboard())
        rlist, _, _ = select.select([sys.stdin], [], [], timeout)
        if rlist:
            ch = sys.stdin.buffer.read(1)
            if ch == b'\x1b':
                r2, _, _ = select.select([sys.stdin], [], [], 0.05)
                if r2:
                    bracket = sys.stdin.buffer.read(1)
                    if bracket == b'[':
                        arrow = sys.stdin.buffer.read(1)
                        mapping = {
                            b'A': b'\xe0H', b'B': b'\xe0P',
                            b'C': b'\xe0M', b'D': b'\xe0K',
                        }
                        return mapping.get(arrow, ch)
                    return b'\x00'
                return ch
            return ch
        return None


def kbhit():
    global _key_buffer
    if _key_buffer is not None:
        return True
    ch = _read_byte(timeout=0)
    if ch is not None:
        _key_buffer = ch
        return True
    return False


def getch():
    global _key_buffer
    if _key_buffer is not None:
        ch = _key_buffer
        _key_buffer = None
        return ch
    ch = _read_byte(timeout=None)
    return ch if ch is not None else b'\x00'


if sys.platform == "win32":
    import msvcrt

    def init_keyboard():
        pass

    def restore_keyboard():
        pass

    def kbhit():
        return msvcrt.kbhit()

    def getch():
        return msvcrt.getch()
