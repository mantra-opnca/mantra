#!/usr/bin/env python3
"""One process under a time limit and a memory cap, for the study scripts.

A time limit does not bound memory: a fit whose jets grow with the square of its parameters fills the
machine long before it. macOS ignores `ulimit -v`, so the process is watched, and is killed where it
passes the cap. Its size is the physical footprint where the system gives one, which counts the pages
the system has compressed; a resident size does not, and shrinks as the machine runs out.
"""
import ctypes
import subprocess
import sys
import threading

POLL_S = 0.1


class OverMemory(Exception):
    """The process passed its cap and was killed."""


def footprint(pid):
    """The process's memory in bytes, or `None` once it is gone."""
    if sys.platform == "darwin":
        # `rusage_info_v0`: a 16-byte uuid, then ten counters, the eighth `ri_phys_footprint`.
        info = (ctypes.c_uint64 * 12)()
        if ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage(pid, 0, ctypes.byref(info)) == 0:
            return info[9]
        return None
    seen = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True)
    return int(seen.stdout) * 1024 if seen.stdout.strip() else None


def run(command, *, limit, gib, **options):
    """`(completed process, peak bytes)`. Raises `subprocess.TimeoutExpired` or `OverMemory`."""
    child = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, **options)
    done, seen = threading.Event(), {"peak": 0, "over": False}

    def watch():
        while not done.wait(POLL_S):
            size = footprint(child.pid) or 0
            seen["peak"] = max(seen["peak"], size)
            if size > gib * 2**30:
                seen["over"] = True
                child.kill()
                return

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    try:
        out, err = child.communicate(timeout=limit)
    except BaseException:
        child.kill()
        child.communicate()
        raise
    finally:
        done.set()
        watcher.join()
    if seen["over"]:
        raise OverMemory(f"stopped over {gib} GiB")
    return subprocess.CompletedProcess(command, child.returncode, out, err), seen["peak"]
