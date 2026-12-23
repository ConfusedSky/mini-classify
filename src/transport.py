"""The boundary protocol (docs/actor-refactor/interfaces.md): the one
interface between the parent and the render child, small enough that the
measured shared-memory variant can drop in behind the same four signatures.

v1 wiring: `tasks` (parent→child) unbounded, `results` (child→parent)
bounded at the admission window (I2/Q1). Admission is the only forward
pressure — the parent never blocks on a send.
"""
import multiprocessing as mp
import os
import struct
import time
from multiprocessing.reduction import ForkingPickler
from typing import Any, Protocol


class Transport(Protocol):
    def send(self, msg) -> None:        # blocks only if bounded and full
        ...

    def recv_nowait(self):              # a message, or None if no whole
        ...                             # one is in yet; never sleeps

    def recv(self, timeout=None):       # a message; None = no whole one in
        ...                             # time, and the next call carries on

    def close(self) -> None:            # drop: cancel_join_thread + close —
        ...                             # unflushed pickles are abandoned, so an
                                        # aborting parent cannot be held open by
                                        # the queue's feeder thread (I6)

    def flush(self) -> None:            # close and WAIT for the feeder — the
        ...                             # exact opposite of close(). The child
                                        # exits via os._exit, which skips the
                                        # feeder the same way it skips stdio
                                        # buffers, so a last message before it
                                        # (ChildStages, F-7) needs this


class MpQueueTransport:
    """`mp.Queue` behind the protocol. `maxsize=0` is unbounded.

    Built on a spawn context by default — spawn is load-bearing for the
    render child with CUDA initialised in the parent (interfaces.md, child
    lifecycle). The instance is picklable across that spawn boundary the
    same way a bare `mp.Queue` is: pass it in the child's `Process` args.
    """

    def __init__(self, maxsize: int = 0, ctx=None):
        self._q = (ctx or mp.get_context("spawn")).Queue(maxsize)
        self._size = None               # of the message being read, once known
        self._part = bytearray()        # and what has arrived of it

    def send(self, msg: Any) -> None:
        self._q.put(msg)

    def recv_nowait(self):
        return self.recv(timeout=0)

    def recv(self, timeout=None):
        """`Queue.get` with a timeout that still holds partway through a message.
        `get` only times the first byte and then reads the rest untimed, so a
        sender that dies or wedges partway through one, which the render
        child's 9 MB image stacks make likely, would hold the parent for ever
        and out of reach of its own liveness check. This reads the same frames `Connection` writes,
        and keeps a partial one for the next call, so the stream stays in step.

        One reader per process, and only one process reads: nothing here takes
        the queue's read lock."""
        pipe = self._q._reader
        deadline = None if timeout is None else time.monotonic() + timeout
        while pipe.poll(None if deadline is None
                        else max(0, deadline - time.monotonic())):
            want = 4 if self._size is None else self._size
            chunk = os.read(pipe.fileno(), want - len(self._part))
            if not chunk:
                raise EOFError("the pipe's write end is closed")
            self._part += chunk
            if len(self._part) < want:
                continue
            frame, self._part = self._part, bytearray()
            if self._size is None:
                self._size, = struct.unpack("!i", frame)
                if self._size < 0:
                    raise ValueError("a message over 2 GiB")
                continue
            self._size = None
            self._q._sem.release()          # the slot a bounded send waits for
            return ForkingPickler.loads(frame)
        return None

    def fileno(self) -> int:
        """For `multiprocessing.connection.wait` over several of these."""
        return self._q._reader.fileno()

    def close(self) -> None:
        self._q.cancel_join_thread()
        self._q.close()

    def flush(self) -> None:
        """Block until everything already sent has reached the pipe.

        `mp.Queue.put` buffers and a feeder thread does the pickling, so a
        sender that calls `os._exit` immediately after a send can lose it —
        the same class of loss as unflushed stdio (render_child.py's L4 note).
        `close()` + `join_thread()` is the documented wait; the queue is dead
        afterwards, which is why only a process on its way out calls this."""
        self._q.close()
        self._q.join_thread()
