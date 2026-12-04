"""When Joshua starts and stops: at login or not, and whether closing its window also stops it.

Closing the window: each open Joshua page keeps a small connection to Joshua (/joshua/alive). When the last one closes and
none comes back within half a minute (a reload, an update), Joshua stops, unless it's still working on a chat. A Joshua
started at login with no window open keeps running: it stops only after a window was opened and closed."""
import asyncio
import os
import pathlib
import shutil
import subprocess
import sys
import threading
import time

HERE = pathlib.Path(__file__).parent
HOME = pathlib.Path.home()
MAC_PLIST = HOME / "Library" / "LaunchAgents" / "earth.joshua.plist"
MAC_OFF = HOME / "AskJoshua" / "earth.joshua.plist.off"  # the same file, kept aside while "start at login" is off
WIN_STARTUP = pathlib.Path(os.environ.get("APPDATA", "")) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup" / "Joshua.lnk"
WIN_MENU = pathlib.Path(os.environ.get("APPDATA", "")) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Joshua.lnk"
GRACE = 30  # seconds without any window before stopping

_open = 0         # pages connected right now
_ever = False     # a window was opened since Joshua started
_alone_since = None


# ---------- start at login ----------

def at_login():
    if sys.platform == "darwin":
        return MAC_PLIST.exists()
    if sys.platform == "win32":
        return WIN_STARTUP.exists()
    r = subprocess.run(["systemctl", "--user", "is-enabled", "joshua"], capture_output=True, text=True)
    return r.stdout.strip() == "enabled"


def set_at_login(on):
    """Returns "" when done, or what went wrong."""
    try:
        if sys.platform == "darwin":
            # the Mac starts at login what's in LaunchAgents: "off" moves Joshua's file aside, "on" puts it back.
            # Joshua.app starts Joshua either way (with the system when the file is there, by itself when not).
            if on and not MAC_PLIST.exists():
                if not MAC_OFF.exists():
                    return "Joshua's login service isn't installed: run the installer again."
                shutil.move(MAC_OFF, MAC_PLIST)
            elif not on and MAC_PLIST.exists():
                shutil.move(MAC_PLIST, MAC_OFF)
        elif sys.platform == "win32":
            if on:
                if not WIN_MENU.exists():
                    return "Joshua isn't in the Start menu: run the installer again."
                shutil.copy(WIN_MENU, WIN_STARTUP)
            else:
                WIN_STARTUP.unlink(missing_ok=True)
        else:
            r = subprocess.run(["systemctl", "--user", "enable" if on else "disable", "joshua"], capture_output=True, text=True)
            if r.returncode:
                return r.stderr.strip()[:300] or "systemctl refused"
        return ""
    except Exception as e:
        return str(e)


# ---------- stop when the window closes ----------

def quit_now():
    """Stop Joshua so that it stays stopped: the login service (launchd, systemd) would otherwise start it again at once."""
    if os.environ.get("JOSHUA_SERVICE"):
        if sys.platform == "darwin":
            subprocess.Popen(["launchctl", "bootout", f"gui/{os.getuid()}/earth.joshua"], start_new_session=True)
            return
        if sys.platform.startswith("linux"):
            subprocess.Popen(["systemctl", "--user", "stop", "joshua"], start_new_session=True)
            return
    threading.Timer(0.5, lambda: os._exit(0)).start()


def attach(app, enabled, busy):
    """Add /joshua/alive to Joshua's web server and watch the windows. enabled(): the setting; busy(): Joshua is working."""
    from starlette.responses import StreamingResponse

    async def alive():
        async def stream():
            global _open, _ever, _alone_since
            _open += 1
            _ever = True
            _alone_since = None
            try:
                while True:
                    yield ": alive\n\n"
                    await asyncio.sleep(15)
            finally:
                _open -= 1
                if _open <= 0:
                    _alone_since = time.monotonic()  # the clock that stops while the computer sleeps
        return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    app.add_api_route("/joshua/alive", alive)
    app.router.routes.insert(0, app.router.routes.pop())  # before Gradio's own routes

    def watch():
        while True:
            time.sleep(5)
            if _ever and _open <= 0 and _alone_since and time.monotonic() - _alone_since > GRACE and enabled() and not busy():
                quit_now()
                return

    threading.Thread(target=watch, daemon=True, name="window-watch").start()


# The page's side: one connection kept open while the window is open (also when it's minimised or in the background).
PAGE_JS = "<script>(function(){function go(){var s=new EventSource('/joshua/alive');s.onerror=function(){s.close();setTimeout(go,5000)}}go()})();</script>"
