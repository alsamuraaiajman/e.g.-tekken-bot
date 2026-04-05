"""
Handles Windows input, hotkey, and ESC detection for Tekken bot.
"""
import ctypes
import ctypes.wintypes

def is_escape_pressed() -> bool:
    """Return True while ESC is physically pressed (Windows, no keyboard hooks)."""
    try:
        return bool(ctypes.windll.user32.GetAsyncKeyState(0x1B) & 0x8000)
    except Exception:
        return False

def is_hotkey_pressed(key: str) -> bool:
    """Return True while an ASCII letter hotkey is physically pressed."""
    if not key:
        return False
    try:
        vk = ord(key[0].upper())
        return bool(ctypes.windll.user32.GetAsyncKeyState(vk) & 0x8000)
    except Exception:
        return False

def disable_quick_edit():
    """Disable Windows Console Quick Edit mode to prevent accidental freeze."""
    try:
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-10)  # STD_INPUT_HANDLE
        mode = ctypes.wintypes.DWORD()
        kernel32.GetConsoleMode(handle, ctypes.byref(mode))
        mode.value &= ~0x0040  # Clear ENABLE_QUICK_EDIT_MODE
        mode.value &= ~0x0020  # Clear ENABLE_INSERT_MODE
        kernel32.SetConsoleMode(handle, mode)
        print("[Init] Quick Edit mode disabled — bot will not freeze on terminal click.")
    except Exception:
        pass  # Non-fatal: skip if not running in a real console

"""
Handles Windows input, hotkey, and ESC detection for Tekken bot.
"""
import ctypes
import ctypes.wintypes

def is_escape_pressed() -> bool:
    """Return True while ESC is physically pressed (Windows, no keyboard hooks)."""
    try:
        return bool(ctypes.windll.user32.GetAsyncKeyState(0x1B) & 0x8000)
    except Exception:
        return False

def is_hotkey_pressed(key: str) -> bool:
    """Return True while an ASCII letter hotkey is physically pressed."""
    if not key:
        return False
    try:
        vk = ord(key[0].upper())
        return bool(ctypes.windll.user32.GetAsyncKeyState(vk) & 0x8000)
    except Exception:
        return False

def disable_quick_edit():
    """Disable Windows Console Quick Edit mode to prevent accidental freeze."""
    try:
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-10)  # STD_INPUT_HANDLE
        mode = ctypes.wintypes.DWORD()
        kernel32.GetConsoleMode(handle, ctypes.byref(mode))
        mode.value &= ~0x0040  # Clear ENABLE_QUICK_EDIT_MODE
        mode.value &= ~0x0020  # Clear ENABLE_INSERT_MODE
        kernel32.SetConsoleMode(handle, mode)
        print("[Init] Quick Edit mode disabled — bot will not freeze on terminal click.")
    except Exception:
        pass  # Non-fatal: skip if not running in a real console
