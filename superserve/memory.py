"""Keeping a local model from taking the whole computer down.

A model bigger than memory makes the system swap until it barely responds.
This module tells whether a model fits, watches memory while one is working,
and force-stops models: it ends the model server's runner processes (which
frees their memory at once) and asks Ollama to unload what's left.
"""

import json
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request

GB = 1024 ** 3
HEADROOM = 2 * GB  # what the system and other programs need, at least
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1", "0.0.0.0"}


def is_local(host):
    """Whether `host` (a URL) is a model server on this computer."""
    return (urllib.parse.urlparse(str(host)).hostname or "") in LOCAL_HOSTS


def meminfo():
    """{"total", "available", "swap_total", "swap_free"} in bytes, or None
    where it can't be told (only Linux has /proc/meminfo)."""
    try:
        with open("/proc/meminfo") as f:
            raw = {line.split(":")[0]: int(line.split()[1]) * 1024 for line in f
                   if len(line.split()) >= 2 and line.split()[1].isdigit()}
        return {"total": raw["MemTotal"], "available": raw["MemAvailable"],
                "swap_total": raw.get("SwapTotal", 0), "swap_free": raw.get("SwapFree", 0)}
    except (OSError, KeyError, ValueError, IndexError):
        return None


def total_ram():
    info = meminfo()
    if info:
        return info["total"]
    if sys.platform == "darwin":
        try:
            return int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True,
                                      text=True, timeout=5).stdout.strip())
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
    return None


def critical(info):
    """Whether memory is nearly gone: the point where the system starts to
    freeze. Almost no free memory, or swap nearly full and little memory."""
    if not info or not info["total"]:
        return False
    low = info["available"] < 0.05 * info["total"]
    swap_full = (info["swap_total"] > 0 and info["swap_free"] < 0.10 * info["swap_total"]
                 and info["available"] < 0.15 * info["total"])
    return low or swap_full


def tight(info):
    """Whether memory is getting short: an early warning, well before
    critical(). Little free memory, or swap half used and memory low."""
    if not info or not info["total"]:
        return False
    if critical(info):
        return True
    low = info["available"] < 0.12 * info["total"]
    swapping = (info["swap_total"] > 0 and info["swap_free"] < 0.5 * info["swap_total"]
                and info["available"] < 0.25 * info["total"])
    return low or swapping


def used_share(info):
    return 1 - info["available"] / info["total"] if info and info["total"] else 0.0


# ---- does a model fit -------------------------------------------------------------

_SIZES = {}


def model_size(host, model):
    """The size of an installed model's files in bytes, or None."""
    key = (host, model)
    if key not in _SIZES:
        try:
            with urllib.request.urlopen(f"{host}/api/tags", timeout=3) as resp:
                models = json.load(resp).get("models") or []
        except (OSError, ValueError):
            return None
        names = {model, model + ":latest"}
        size = next((m.get("size") for m in models
                     if m.get("name") in names or m.get("model") in names), None)
        if not size:
            return None
        _SIZES[key] = size
    return _SIZES[key]


_ROOM = []


def room():
    """(RAM, GPU memory) models can use, in bytes; either may be None. Apple
    silicon shares one memory, so there the GPU adds nothing. Found once."""
    if not _ROOM:
        from . import hf
        vram = None if sys.platform == "darwin" else hf.vram_bytes()
        _ROOM.append((total_ram(), vram))
    return _ROOM[0]


def too_big(host, model):
    """A warning if the model can't fit in this computer's memory, else None."""
    if not is_local(host):
        return None
    size = model_size(host, model)
    if not size:
        return None
    ram, vram = room()
    if not ram:
        return None
    if size + HEADROOM <= ram + (vram or 0):
        return None
    where = f"{_gb(ram)} of memory"
    if vram:
        where += f" and {_gb(vram)} on the graphics card ({_gb(ram + vram)} together)"
    return (f"{model} is {_gb(size)}, but this computer has {where}. Running it would "
            "fill memory and swap and can freeze the computer. Pick a smaller model "
            "with /model, or send the message again to try anyway (SuperServe "
            "force-stops it if memory runs out).")


def _gb(n):
    return f"{n / GB:.1f} GB"


# ---- force stop -------------------------------------------------------------------

def runners():
    """[(pid, uid)] of model runner processes: the children of an Ollama
    server that hold a model (llama-server, or "ollama runner")."""
    try:
        out = subprocess.run(["ps", "-axo", "pid=,ppid=,uid=,args="], capture_output=True,
                             text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    procs = {}
    for line in out.splitlines():
        parts = line.split(None, 3)
        if len(parts) == 4 and parts[0].isdigit() and parts[1].isdigit() and parts[2].isdigit():
            procs[int(parts[0])] = (int(parts[1]), int(parts[2]), parts[3])
    found = []
    for pid, (ppid, uid, args) in procs.items():
        parent = procs.get(ppid)
        if not parent or os.path.basename(parent[2].split()[0]) != "ollama":
            continue
        exe = os.path.basename(args.split()[0])
        if exe.startswith("llama-server") or (exe == "ollama" and " runner" in args):
            found.append((pid, uid))
    return found


def loaded(host):
    try:
        with urllib.request.urlopen(f"{host}/api/ps", timeout=3) as resp:
            return [m.get("name") for m in json.load(resp).get("models") or []]
    except (OSError, ValueError):
        return []


def _unload(host, model, timeout=5):
    body = json.dumps({"model": model, "keep_alive": 0}).encode()
    req = urllib.request.Request(f"{host}/api/generate", data=body,
                                 headers={"Content-Type": "application/json"})
    try:
        urllib.request.urlopen(req, timeout=timeout).close()
        return True
    except (OSError, ValueError):
        return False


_lock = threading.Lock()
_kill = os.kill  # tests replace this: they must never end real processes


def force_stop(host):
    """Stop every model on this computer's model server right away. Returns
    {"killed": [pids], "unloaded": [models], "refused": [pids]}: runners
    that belong to another user (a system service) can't be ended, so those
    models are unloaded through the server instead."""
    with _lock:
        report = {"killed": [], "unloaded": [], "refused": []}
        names = loaded(host) if is_local(host) else []
        if is_local(host):
            for pid, uid in runners():
                try:
                    _kill(pid, signal.SIGKILL)
                    report["killed"].append(pid)
                except ProcessLookupError:
                    pass
                except PermissionError:
                    report["refused"].append(pid)
        if report["killed"]:
            time.sleep(0.5)  # let the server notice before asking it
        for name in names or loaded(host):
            if _unload(host, name):
                report["unloaded"].append(name)
        return report


def describe(report):
    """One line saying what force_stop did."""
    if report["killed"] or report["unloaded"]:
        what = ", ".join(report["unloaded"]) or "the model"
        line = f"force-stopped: {what} unloaded, its memory is free again"
    else:
        line = "force-stopped: no model was loaded"
    if report["refused"]:
        line += (" (a model process belongs to another user, so it was only asked to "
                 "unload: if it hangs, run sudo systemctl restart ollama)")
    return line


# ---- watching memory --------------------------------------------------------------

class Watchdog:
    """Watches memory while a local model works, and calls `on_critical()`
    once if it runs out. When memory was already short at the start, it
    waits for things to get much worse, so a busy computer isn't mistaken for
    a runaway model."""

    INTERVAL = 1.0
    STRIKES = 2  # readings in a row

    def __init__(self, on_critical, read=None):
        self.on_critical, self.read = on_critical, read or meminfo
        self.fired = False
        self._stop = threading.Event()
        self._start = self.read()
        self._thread = None

    def _bad(self, info):
        if not critical(info):
            return False
        start = self._start
        if start and critical(start):
            return info["available"] < start["available"] * 0.5 or \
                info["swap_free"] < start["swap_free"] - GB
        return True

    def _run(self):
        strikes = 0
        while not self._stop.wait(self.INTERVAL):
            strikes = strikes + 1 if self._bad(self.read()) else 0
            if strikes >= self.STRIKES:
                self.fired = True
                self.on_critical()
                return

    def start(self):
        if self._start is not None:  # nothing to watch where meminfo is unknown
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        return self

    def stop(self):
        self._stop.set()
