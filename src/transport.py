"""The boundary protocol (docs/actor-refactor/interfaces.md): the one
interface between the parent and the render child, small enough that the
measured shared-memory variant can drop in behind the same four signatures.

v1 wiring: `tasks` (parent→child) unbounded, `results` (child→parent)
bounded at the admission window (I2/Q1). Admission is the only forward
pressure — the parent never blocks on a send.
"""
import multiprocessing as mp
import queue as _queue
import time
from typing import Any, Protocol


class Transport(Protocol):
    def send(self, msg) -> None:        # blocks only if bounded and full
        ...

    def recv_nowait(self):              # a message, or None if empty
        ...

    def recv(self, timeout=None):       # a message; None = nothing arrived
        ...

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

    def receive_only(self) -> None:     # the sender lives in another process
        ...                             # now: let its death read as an end


class MpQueueTransport:
    """`mp.Queue` behind the protocol. `maxsize=0` is unbounded.

    Built on a spawn context by default — spawn is load-bearing for the
    render child with CUDA initialised in the parent (interfaces.md, child
    lifecycle). The instance is picklable across that spawn boundary the
    same way a bare `mp.Queue` is: pass it in the child's `Process` args.
    """

    def __init__(self, maxsize: int = 0, ctx=None):
        self._q = (ctx or mp.get_context("spawn")).Queue(maxsize)

    def send(self, msg: Any) -> None:
        self._q.put(msg)

    def recv_nowait(self):
        try:
            return self._q.get_nowait()
        except (_queue.Empty, EOFError, OSError):
            return None

    def recv(self, timeout=None):
        try:
            return self._q.get(timeout=timeout)
        except _queue.Empty:
            return None
        except (EOFError, OSError):         # see receive_only. End of file is
            time.sleep(timeout or 0)        # immediate, and callers count on
            return None                     # the timeout to pace their loop

    def receive_only(self) -> None:
        """Drop this process's copy of the pipe's write end, once the sender
        has been spawned with its own. While a copy is open here, a sender
        killed partway through a message leaves `recv` waiting for the rest of
        it for ever; without one, that is end of file."""
        self._q._writer.close()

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
