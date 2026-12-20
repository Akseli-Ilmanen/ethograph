"""Registering ``ethograph://`` with the operating system, per user and without admin rights.

Windows: ``HKEY_CURRENT_USER\\Software\\Classes\\ethograph``. Linux: a
``.desktop`` file claiming ``x-scheme-handler/ethograph``. macOS needs
``CFBundleURLTypes`` in an app bundle, which ethograph does not ship yet.
Either way the registered command is this environment's Python running
``ethograph open`` on the link, unchanged.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from ethograph.open_request import URL_SCHEME

_WINDOWS_KEY = rf"Software\Classes\{URL_SCHEME}"
_DESKTOP_FILENAME = "ethograph-link.desktop"
_MAC_MESSAGE = (
    "ethograph:// links are not supported on macOS yet: the system only accepts a URL scheme from an "
    "app bundle (CFBundleURLTypes), and ethograph does not ship one. `ethograph open <session.json>` works."
)


def _python() -> str:
    """The interpreter a link starts: the windowed one on Windows, so no console flashes up."""
    if sys.platform == "win32":
        windowed = Path(sys.executable).with_name("pythonw.exe")
        if windowed.exists():
            return str(windowed)
    return sys.executable


def windows_command() -> str:
    return f'"{_python()}" -m ethograph open "%1"'


def desktop_entry() -> str:
    return (
        "[Desktop Entry]\n"
        "Type=Application\n"
        "Name=ethograph (links)\n"
        f'Exec="{_python()}" -m ethograph open %u\n'
        "NoDisplay=true\n"
        f"MimeType=x-scheme-handler/{URL_SCHEME};\n"
    )


def _desktop_path() -> Path:
    return Path.home() / ".local" / "share" / "applications" / _DESKTOP_FILENAME


def register_links() -> int:
    """Make the OS start ``ethograph open`` for ``ethograph://`` links; prints what it did."""
    if sys.platform == "win32":
        import winreg

        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, _WINDOWS_KEY) as key:
            winreg.SetValueEx(key, None, 0, winreg.REG_SZ, f"URL:{URL_SCHEME} Protocol")
            winreg.SetValueEx(key, "URL Protocol", 0, winreg.REG_SZ, "")
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, rf"{_WINDOWS_KEY}\shell\open\command") as key:
            winreg.SetValueEx(key, None, 0, winreg.REG_SZ, windows_command())
        print(f"Registered {URL_SCHEME}:// for this user:")
        print(f"  HKEY_CURRENT_USER\\{_WINDOWS_KEY}\\shell\\open\\command = {windows_command()}")
    elif sys.platform.startswith("linux"):
        path = _desktop_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(desktop_entry(), encoding="utf-8")
        print(f"Registered {URL_SCHEME}:// for this user:\n  {path}")
        try:
            subprocess.run(["xdg-mime", "default", _DESKTOP_FILENAME, f"x-scheme-handler/{URL_SCHEME}"], check=True)
        except (OSError, subprocess.CalledProcessError) as exc:
            print(f"  xdg-mime could not make it the default handler ({exc}); run:")
            print(f"    xdg-mime default {_DESKTOP_FILENAME} x-scheme-handler/{URL_SCHEME}")
            return 1
    else:
        print(_MAC_MESSAGE)
        return 1
    print("Undo with: ethograph unregister-links")
    print("The browser asks once per site whether it may open ethograph links.")
    return 0


def _delete_key_tree(winreg, root, path: str) -> None:
    with winreg.OpenKey(root, path, 0, winreg.KEY_ALL_ACCESS) as key:
        while True:
            try:
                child = winreg.EnumKey(key, 0)
            except OSError:
                break
            _delete_key_tree(winreg, root, rf"{path}\{child}")
    winreg.DeleteKey(root, path)


def unregister_links() -> int:
    """Take the registration back; prints what it removed."""
    if sys.platform == "win32":
        import winreg

        try:
            _delete_key_tree(winreg, winreg.HKEY_CURRENT_USER, _WINDOWS_KEY)
        except FileNotFoundError:
            print(f"{URL_SCHEME}:// was not registered.")
            return 0
        print(f"Removed HKEY_CURRENT_USER\\{_WINDOWS_KEY}")
    elif sys.platform.startswith("linux"):
        path = _desktop_path()
        if not path.exists():
            print(f"{URL_SCHEME}:// was not registered.")
            return 0
        path.unlink()
        print(f"Removed {path}")
    else:
        print(_MAC_MESSAGE)
        return 1
    return 0
