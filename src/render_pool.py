"""Several render children behind the three seams the driver has for one.

A `RenderPool` is the driver's `tasks`, its `results` and its `child` at once.
It decides which child gets a task, and it turns the loss of one child into a
`ChildLost` naming only the file that child was drawing; everything else it owed
goes to the others. The driver's own dead-child path runs when no child is left.

Every child has its own pair of queues. On a shared `results` queue, a child
killed partway through a message leaves half a frame that the next child's
bytes would complete, and a write lock nobody releases.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import signal
import sys
from collections import Counter
from contextlib import contextmanager
from multiprocessing.connection import wait

import psutil

from src import driver
from src.messages import ChildLost, ChildStages, EndOfInput, Release, RenderConfig
from src.transport import MpQueueTransport

MALLOC = {"MALLOC_MMAP_THRESHOLD_": str(4 << 30),
          "MALLOC_TRIM_THRESHOLD_": str(8 << 30)}
"""glibc reads these once, at process start. Stock malloc returns every array
the size of a mesh to the kernel and faults it back in, zeroed, for the next
model; these keep it on the heap. A child's memory then stays at its peak."""

CHILD_GB = 6
"""What a child can come to hold, meshes in host memory and their buffers in
the iGPU's GTT together. GTT is system memory, so one budget covers both. Set
for the heaviest files; ordinary ones stay well below it."""


def window_for(n: int) -> int:
    """Admitted files for `n` children: one to draw and one to draw next for
    each, and one with the parent. Deeper bought nothing measurable, and every
    file admitted can pin a mesh."""
    return max(driver.WINDOW, 2 * n + 1)


@contextmanager
def _malloc_env():
    """`MALLOC` for the processes started inside, and nothing after them. A
    value the user exported wins."""
    added = {k: v for k, v in MALLOC.items() if k not in os.environ}
    os.environ.update(added)
    try:
        yield
    finally:
        for k in added:
            del os.environ[k]


class _Tasks(MpQueueTransport):
    """Counts the tasks the child has taken where the parent can still read it
    after a SIGKILL. The first unanswered task is not the one that killed it: a
    drawn answer waits in the child, and dies there, while the parent is busy."""

    def __init__(self):
        super().__init__()
        self.taken = mp.get_context("spawn").RawValue("i", 0)

    def recv(self, timeout=None):
        m = super().recv(timeout)
        if m is not None and not isinstance(m, (Release, EndOfInput)):
            self.taken.value += 1
        return m


class RenderPool:
    def __init__(self, n: int, window: int | None = None):
        self.window = window or window_for(n)
        # unbounded and bounded, for the reasons in `driver.make_transports`
        self.tasks = [_Tasks() for _ in range(n)]
        self.results = [MpQueueTransport(maxsize=self.window) for _ in range(n)]
        self.procs = {}                 # child -> its process, until it is lost
        self._codes = []                # exit codes of the ones no longer there
        self._owner: dict[int, int] = {}          # index -> child with its mesh
        self._sent = [0] * n
        self._pending: list[dict] = [{} for _ in range(n)]  # index -> (nth, task)
        self._progress = [0.0] * n      # read only while the child has pending
        self._next = 0                  # whose pipe to read first
        self._ended = False

    def spawn(self, cfg: RenderConfig) -> RenderPool:
        need, free = CHILD_GB * len(self.tasks), psutil.virtual_memory().available / 2**30
        if need > free:
            print(f"WARNING: {len(self.tasks)} render children can need {need} GB on "
                  f"the heaviest meshes, and {free:.0f} GB is available. The kernel "
                  f"kills what does not fit; use fewer --render-children",
                  file=sys.stderr)
        with _malloc_env():
            for k, (tasks, results) in enumerate(zip(self.tasks, self.results)):
                self.procs[k] = driver.spawn_render_child(tasks, results, cfg)
        return self

    # --- the driver's `tasks` ------------------------------------------------

    def send(self, msg) -> None:
        if isinstance(msg, EndOfInput):
            self._ended = True
            for k in self.procs:
                self.tasks[k].send(msg)
            return
        if isinstance(msg, Release):
            k = self._owner.pop(msg.index, None)
            if k in self.procs:
                self.tasks[k].send(msg)
            return
        k = self._owner.get(msg.index)
        if k not in self.procs:         # new, or its child is gone: parse again
            if not self.procs:
                return                  # `exitcode` has told the driver
            held = Counter(self._owner.values())
            k = min(self.procs, key=lambda c: (len(self._pending[c]), held[c]))
            self._owner[msg.index] = k
        if not self._pending[k]:
            self._progress[k] = driver.now()
        self._sent[k] += 1
        self._pending[k][msg.index] = self._sent[k], msg
        self.tasks[k].send(msg)

    def close(self) -> None:
        for t in self.tasks:
            t.close()

    # --- the driver's `results` ----------------------------------------------

    def recv_nowait(self):
        """The next message any child has ready, or the news that one is gone.
        Each child is asked in turn, starting after the last one heard."""
        n = len(self.results)
        for k in ((self._next + i) % n for i in range(n)):
            if k not in self.procs:
                continue
            dead = self.procs[k].exitcode is not None   # BEFORE its pipe, so
            m = self.results[k].recv_nowait()           # what it sent is read
            if m is None:
                if dead and not self._ended:
                    return self._lose(k)
                if self._stalled(k):
                    return self._lose(k, wedged=True)
                continue
            self._next = k + 1
            if not isinstance(m, ChildStages):
                self._progress[k] = driver.now()
                self._pending[k].pop(m.index, None)
            return m
        return None

    def recv(self, timeout: float):
        end = driver.now() + timeout
        while (m := self.recv_nowait()) is None:
            if not wait([self.results[k] for k in self.procs],
                        max(0.0, end - driver.now())):
                return None
        return m

    def _stalled(self, k: int) -> bool:
        """Past the stall deadline on work it owes. Per child, or the healthy
        ones would hide it. Shorter than the driver's own deadline, which
        watches the pool as a whole and would kill all of them."""
        return bool(self._pending[k]) and (
            driver.now() - self._progress[k] > 0.9 * driver.STALL_S)

    def _lose(self, k: int, wedged: bool = False) -> ChildLost:
        p = self.procs.pop(k)
        if wedged:
            p.kill()
        driver._join_child(p, self.tasks[k])        # bounded, and abandons it
        self._codes.append(-signal.SIGKILL if p.exitcode is None else p.exitcode)
        why = "stopped responding" if wedged else f"exited with code {p.exitcode}"
        taken = self.tasks[k].taken.value
        lost, rest = [], []
        for nth, task in self._pending[k].values():
            # The one it was on fails even if it may be innocent: sent on, a
            # mesh that kills would take every child in turn.
            (lost if nth == taken or not self.procs else rest).append(task)
        print(f"render child {p.pid} {why}; {len(lost)} files failed, "
              f"{len(rest)} sent on, {len(self.procs)} children left",
              file=sys.stderr)
        for task in rest:
            self.send(task)
        return ChildLost(why, tuple((t.index, t.file) for t in lost))

    # --- the driver's `child` ------------------------------------------------

    @property
    def exitcode(self):
        """None while any child is left. One that has exited still counts until
        `recv` has handed over what it sent first."""
        if self.procs:
            return None
        return next((c for c in self._codes if c), 0)

    @property
    def pid(self):
        return [p.pid for p in self.procs.values()]

    def kill(self) -> None:
        for p in self.procs.values():
            p.kill()

    def join(self, timeout: float) -> None:
        """One deadline for all of them, so a Ctrl-C costs what it does with
        one child."""
        end = driver.now() + timeout
        for k, p in list(self.procs.items()):
            p.join(max(0.0, end - driver.now()))
            if p.exitcode is not None:
                self._codes.append(p.exitcode)
                del self.procs[k]
