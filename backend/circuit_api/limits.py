"""Fair use of a shared server. Local mode has no limits."""
import os
import threading
import time
from collections import defaultdict, deque
from contextlib import contextmanager

from fastapi import HTTPException

from . import db
from .identity import hosted

PER_MINUTE = {"run": 30, "submission": 10}
STORAGE = 200_000_000  # Characters per person. Ordinary use stays far below this.
PER_DAY = {"run": 1500, "submission": 300}
WAIT_SECONDS = 90
_guard = threading.Lock()
_recent = defaultdict(deque)
_busy = set()
_slots = {}


def _allow(owner, kind, now):
    times = _recent[owner, kind]
    while times and times[0] <= now - 86400:
        times.popleft()
    if len(times) >= PER_DAY[kind]:
        raise HTTPException(429, f"That is {PER_DAY[kind]} {kind}s in a day, which is this server's limit. Come back tomorrow.")
    if len(times) >= PER_MINUTE[kind] and times[-PER_MINUTE[kind]] > now - 60:
        raise HTTPException(429, f"This server allows {PER_MINUTE[kind]} {kind}s a minute. Wait a moment and try again.")
    times.append(now)


@contextmanager
def turn(owner, kind):
    """One job at a time per person, and only as many at once as the server can carry. Others wait briefly."""
    if not hosted():
        yield
        return
    if db.stored(owner) > STORAGE:
        raise HTTPException(507, "Your account has used all of its storage. Ask the person who invited you to clear some.")
    with _guard:
        if not _slots:
            # Grading loads a second copy of the libraries. Too many at once fill the memory and then wait on each other.
            _slots.update(run=threading.BoundedSemaphore(int(os.environ.get("CIRCUIT_MAX_JOBS", "4"))),
                          submission=threading.BoundedSemaphore(int(os.environ.get("CIRCUIT_MAX_GRADES", "2"))))
        if owner in _busy:
            raise HTTPException(429, "Your last run is still going. Wait for it to finish.")
        _allow(owner, kind, time.monotonic())
        _busy.add(owner)
    try:
        if not _slots[kind].acquire(timeout=WAIT_SECONDS):
            raise HTTPException(503, "The server is busy. Your code is saved. Try again in a minute.")
        try:
            yield
        finally:
            _slots[kind].release()
    finally:
        with _guard:
            _busy.discard(owner)
