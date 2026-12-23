"""The Driver — the sequential loop that is the v1 architecture
(docs/actor-refactor/interfaces.md §Driver, §Shutdown; the accounting shapes
are data_structures.md's §Supervisor accounting).

Everything the parent does happens here: admission (the only forward
pressure), the drain that routes every result, the quiescence epilogue, the
dead/wedged-child walk, and the abort sequence. Nothing else in the parent
loops — every other stage is a function call returning the message that says
what to do next.

Three properties this file exists to keep, each with the finding that bought
it:

* **Every admitted index retires exactly once** (invariant 1). Every drain arm
  is an error boundary that converts to `Failure` and retires (I4), and
  `Done.retired_ids` makes the count idempotent (J2), so the accounting cannot
  go negative and finish the run early.
* **The parent never blocks on a send** (invariant 5): `tasks` is unbounded,
  `results` is bounded at the admission window, and backpressure is admission's
  alone. Both halves are constructed by `make_transports` below
  rather than at the call site, and the blocking/non-blocking drain split is
  visible to the tests — a fake whose two recv methods were one method hid it
  for a whole wave (F-3).
* **A dead or wedged child ends the run rather than hanging it** (L1/M1/M3),
  and a healthy arbiter tail is never mistaken for either (N1) — the stall
  deadline watches `child_owed()`, which a parked file leaves.

`Admission` and `DriverState` live here because they are the driver's
bookkeeping, not messages (`Done` imports `Admission` under TYPE_CHECKING for
its annotation). Driver state is written as `drv.*` attributes: three review
passes found the same bug arriving one field at a time — state called "driver
state" in prose while the code showed a bare binding a closure silently
rebinds as a local (M2, N4, O1) — and an attribute write cannot be shadowed
that way.
"""
from __future__ import annotations

import signal
import sys
import threading
import time
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Iterable

if TYPE_CHECKING:
    # Annotation-only: a runtime import of done/embedder would hand
    # `import src.driver` their module-scope torch (seconds and gigabytes
    # the fake-driven tests never need), and done <-> driver stays acyclic
    # only while one direction is annotation-only.
    from multiprocessing.process import BaseProcess

    from src.arbiter import Arbiter
    from src.done import Done
    from src.embedder import Embedder, Launched
    from src.poser import Poser

from src import instrument
from src.instrument import arbiter_call, stage
from src.cache_checker import route
from src.messages import (
    CachedHit,
    CacheContext,
    ChildLost,
    ChildStages,
    EmbedRenderTask,
    EmbedViews,
    Embedded,
    EndOfInput,
    Failure,
    PoseRenderTask,
    PoseTiles,
    Redraw,
    RenderConfig,
    Rendered,
    Resolved,
    Retired,
    TileEmbeds,
)
from src.transport import MpQueueTransport, Transport

# --- the driver's constants (named together so nobody hunts for them, N6) ----

WINDOW = 6
"""Admitted-but-unretired files. One knob: it bounds the child's backlog
(every task holds its slot until its result or `Rendered` ack returns, §P2.3),
it is the `results` queue depth, and residency depth follows it. Deep enough
that the child still has files to render while the parent holds AHEAD of them;
the hard worst case is WINDOW x the heaviest mesh (data_structures.md
§residency)."""

AHEAD = 2
"""Forwards launched before the oldest has to land. The second is what the
4060 works on while the parent scores the first and preprocesses a third."""

SHORT = 0.25
"""How long a blocking drain sleeps in one `recv` before looking at the world
again (the `Transport` protocol has no iterator, I16). Not a deadline: the
liveness checks below run once per pass, so this is only how often they run."""

POLL = 0.004
"""SHORT while a forward is running: nothing wakes on a pipe and a CUDA event
together, so this is how late the parent can notice either."""

STALL_S = 240.0
"""No progress on work the child *owes*, past this, is treated as death
(M3/N2/O4). The child's unit of work is 3-28 s per model
(actors_proposal.md §Poser), so this sits ~8.5x above the documented top of
range: the error is one-sided — a wedge is permanent, so four minutes is paid
once, while a false positive kills a healthy child. Deliberately not 300 s,
which is the arbiter's HTTP `timeout=300` in `pose`'s VLM calls and
unrelated."""

FOLD_S = 60.0
"""The abort's wait on in-flight arbiter calls — above the 45 s p95, well
under the 300 s transport deadline. Free in wall-clock: `concurrent.futures`'
atexit hook joins those same non-daemon threads regardless (I7), so the choice
is not "wait or don't" but "read the answers or throw them away"."""

JOIN_S = 5.0
"""Every join on the child, on every path (F-8). It used to be the abort
path's only, on the reasoning that "quiescence means the child is idle
(§P2.3)" made the drain path's join safe untimed. That reasoning is false on
exactly one path and it is the one that matters: `fail_outstanding` reaches
`in_flight() == 0` by *killing* the child, not by the child going idle, so the
drain path can arrive at the join with a child that SIGKILL did not reap — and
an untimed `join()` then blocks the parent past the `finally: done.flush()`,
losing results.csv and pose-cache.json for a run whose work was already
done."""

STAGES_S = 5.0
"""How long the parent waits for the child's stage totals after `EndOfInput`
(F-7). Only under `--instrument`, and only on the clean path where the child
is alive and idle by construction — the reply is one small pickle it has
already flushed. Losing it costs one table, never the run, so this is short."""


def now() -> float:
    return time.monotonic()


# --- the accounting (data_structures.md §Supervisor accounting) --------------

@dataclass
class Admission:
    """One counter doing three jobs — admission, quiescence, and bounding the
    in-flight window. NOT frozen, and single-writer per field: `admitted` is
    the driver's, `retired` is `Done`'s (I10, invariant 3). Exactly one
    instance exists per run; a second yields an `in_flight()` that never
    decreases, which is I1's hang."""
    admitted: int = 0
    retired: int = 0

    def in_flight(self) -> int:
        return self.admitted - self.retired


@dataclass
class DriverState:
    """The container three passes asked for one field at a time (M2, N4, O1).
    `admitted_files` is new bookkeeping, deliberately unpruned: pruning would
    need `Done` to call back into the driver on retirement — the coupling I10
    avoided — and unpruned it holds one `Path` per admitted file (~1758 at the
    end of a full run, nothing)."""
    admission: Admission
    admitted_files: dict[int, Path] = field(default_factory=dict)
    last_progress: float = 0.0
    child_failed: bool = False
    launched: deque[Launched] = field(default_factory=deque)   # oldest first


@dataclass
class DriverConfig:
    """The constructed world. `classify_stls.py` builds every one of these —
    args, run-params and cache guards are the CLI's (interfaces.md §"Module
    map and import constraints") — and
    hands them over; `run` wires nothing itself.

    `child` is the already-spawned render child (`spawn_render_child` below):
    the driver needs only `exitcode`, `kill()` and `join()` from it, which is
    what lets a fake stand in for the whole process in tests, and a
    `render_pool.RenderPool` stand in for `tasks`, `results` and `child` at
    once."""
    walker: Iterable[Path]
    ctx: CacheContext
    tasks: Transport
    results: Transport
    child: BaseProcess              # or any fake with exitcode/kill()/join()
    poser: Poser
    embedder: Embedder
    done: Done
    arbiter: Arbiter
    skip_embed: bool = False
    window: int = WINDOW


def make_transports(window: int = WINDOW) -> tuple[Transport, Transport]:
    """The run's two queues — `(tasks, results)` — with invariant 5's wiring
    in one testable place (F-3).

    `tasks` is **unbounded** and that is not a default anyone may tighten:
    `Done._retire` sends a `Release` on it from the parent's own thread, inside
    the drain, so a bounded `tasks` that filled would block the only thread
    that can drain it — a deadlock no test with a fake transport can see, which
    is exactly why the construction lives here rather than inline in the CLI.
    `results` is bounded at the admission window: the child's backlog is
    already bounded by admission (I2/Q1), so the bound is a bug-catcher, not
    the pressure. The parent never blocks on a send either way."""
    return MpQueueTransport(), MpQueueTransport(maxsize=window)


def spawn_render_child(tasks: Transport, results: Transport, cfg: RenderConfig,
                       ctx=None):
    """The one child: spawn context, daemon, handed its config whole.

    Spawn is load-bearing with CUDA initialised in the parent, and `daemon`
    means an aborting parent is never held open by it.

    `run_child` is imported here rather than at module scope, but not for the
    reason this docstring used to give: it claimed the parent avoids pulling
    `open3d.visualization.rendering` in just to spawn, and the parent pulls it
    anyway — this import runs *in the parent*, in the only function that
    spawns, on every run, and `classify_stls.main()` has already imported
    `src.renderer` for `RENDER_FORMATS` by then. What the deferral does buy is
    real but narrower: `import src.driver` stays light for anything that never
    spawns, which is `tests/test_driver.py` and every fake-child test in it."""
    import multiprocessing as mp

    from src.render_child import run_child

    ctx = ctx or mp.get_context("spawn")
    child = ctx.Process(target=run_child, args=(tasks, results, cfg), daemon=True)
    child.start()
    return child


def instrumented(call):
    """The Arbiter's `wrap` (C-R1-2): the timer and the in-flight gauge, applied
    on the worker path so they measure the call and not its queue wait.

    `instrument.arbiter_call` is a context manager, so the driver adapts it to
    the decorator `wrap` expects. Injected rather than imported by the Arbiter,
    which owns no metrics and must stay importable without them."""
    def wrapped():
        with arbiter_call():
            return call()
    return wrapped


@contextmanager
def _first_ctrl_c(stopping: threading.Event):
    """First Ctrl-C sets the flag the loops check per iteration; the handler
    then restores the previous disposition, so the **second** Ctrl-C is the
    hard exit §Shutdown promises. Silent by design — the wind-down's one line
    is priced against the `settle` wait, and a clean abort should not
    editorialise. A no-op off the main thread (a harness importing `run`)."""
    previous = signal.getsignal(signal.SIGINT)   # read before installing: a
                                                 # Ctrl-C between the two must
    def handler(signum, frame):                  # find the handler's restore
        signal.signal(signal.SIGINT, previous)   # target already bound
        stopping.set()

    try:
        signal.signal(signal.SIGINT, handler)
    except ValueError:                    # not the main thread
        yield
        return
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)


def run(cfg: DriverConfig) -> None:
    """The loop. Returns when the walk is finished and quiescent, when the
    child has died and everything it owed has been failed, or when a Ctrl-C
    has wound the run down — never by raising a per-file error."""
    done, poser, embedder = cfg.done, cfg.poser, cfg.embedder
    tasks, results, child = cfg.tasks, cfg.results, cfg.child
    # ONE Admission (P2): taken from Done rather than constructed beside it, so
    # there is no second source for a copy to come from. `admitted` stays the
    # driver's field, `retired` stays Done's.
    drv = DriverState(admission=done.admission, admitted_files={},
                      last_progress=now())   # the stall clock starts at spawn
    stopping = threading.Event()             # (N4), not at the first result

    # --- the routing table ---------------------------------------------------

    def dispatch(out) -> None:
        """Everything a decision can produce, routed to the two sinks. A
        `Resolved` is re-routed through `route` — the second-call rule
        (interfaces §route): the pose store is warm by then, so the warm-`.npy`
        shortcut and the redraw arm apply instead of an unconditional
        re-embed, and `pose_changed` rides through verbatim because the Poser
        is the one that knows which tier moved the answer."""
        match out:
            case Resolved():
                # settled=True: this run's pose decision is made, whatever it
                # was. Re-checking sufficiency here turned an `arbitrated:
                # false` record — a transient arbiter failure folded moments
                # ago — into a fresh PoseRenderTask, an unbounded same-run
                # re-render/re-bill loop the stall clock never saw because
                # each lap was progress (review, 2026-08-20).
                dispatch(route(out.file, out.index, cfg.ctx,
                               pose_changed=out.pose_changed, settled=True,
                               # dead by construction here (`settled or ...`
                               # short-circuits), passed because the parameter
                               # has no default — the breaker cannot flip a
                               # settled re-route into a re-render
                               # (docs/archive/tri-state-pass-2.md, 2026-08-21)
                               arbiter_available=cfg.poser.can_arbitrate()))
            case Redraw():
                done.on(out.hit)             # the row (retires=False) ...
                tasks.send(out.task)         # ... retirement is the child's ack
            case PoseRenderTask() | EmbedRenderTask():
                tasks.send(out)
            case CachedHit() | Retired() | Rendered() | Embedded() | Failure():
                done.on(out)
            case _:
                raise TypeError(f"driver.dispatch: unexpected {out!r}")

    def _next(block: bool):
        if not block:
            return results.recv_nowait()
        if drv.launched:                 # apart, so `results-wait` keeps
            with stage("gpu-wait"):      # meaning the 4060 has nothing to do
                return results.recv(POLL)
        with stage("results-wait"):
            return results.recv(SHORT)

    def land(wait: bool) -> bool:
        """Finish the oldest forward: the ensemble for tiles, the row and the
        `.npy` for views. False if it is still running and `wait` is not set."""
        launched = drv.launched[0]
        m = launched.message
        try:
            if not wait and not launched.ready():   # inside the guard: asking
                return False                        # can raise a CUDA error too
            with stage("gpu-wait"):
                launched.wait()
            match m:
                case TileEmbeds():
                    with stage("pose-embed"):
                        out = poser.on_tile_embeds(m)
                    if out is not None:             # None: parked on the arbiter
                        dispatch(out)
                case Embedded():
                    done.on(m)
        except Exception as e:                      # the same guard as the
            done.on(Failure(m.file, m.index, str(e)))   # match arms below
            poser.drop(m.index)
        drv.launched.popleft()
        return True

    def drain(block: bool) -> None:
        """Take in everything that has arrived. `block` allows one wait, for a
        message or for the oldest forward, and then goes back to the walk: a
        retirement leaves a slot open, and the child renders nothing for it
        until the walk admits a file."""
        while True:
            if drv.launched and land(wait=block and len(drv.launched) >= AHEAD):
                block = False
                continue
            if len(drv.launched) >= AHEAD:
                emptied = False
                break
            dead = child.exitcode is not None       # read BEFORE the pipe: a
            m = _next(block)                        # child that sends and then
            if m is None:                           # dies has its result read
                emptied = True                      # on the next pass
                break
            block = False
            drv.last_progress = now()
            if isinstance(m, ChildLost):            # one of several, and the
                if not stopping.is_set():           # run goes on without it.
                    for index, f in m.files:        # Same guard as below
                        done.on(Failure(f, index, f"render child {m.why}"))
                continue
            try:
                match m:
                    case PoseTiles():
                        with stage("pose-embed"):
                            drv.launched.append(
                                embedder.embed_tiles(poser.on_tiles(m)))
                    case EmbedViews():
                        with stage("embed"):
                            drv.launched.append(embedder.embed_views(m))
                    case Rendered() | Failure():
                        done.on(m)
                    case _:
                        raise TypeError(
                            f"unexpected message on results: {type(m).__name__}")
            except Exception as e:
                # retire, never crash (I4) — and unpin the file's ~9 MB of
                # stashed tiles, which nothing else will ever collect (C-R1-5).
                done.on(Failure(m.file, m.index, str(e)))
                poser.drop(m.index)
        for out in poser.poll():          # arbiter answers; poll is its own
            try:                          # error boundary and yields Failure
                dispatch(out)             # per file (J3) — but dispatch of a
            except Exception as e:        # Resolved re-routes through route(),
                done.on(Failure(out.file, out.index, str(e)))   # which raises
                poser.drop(out.index)     # on a vanished file, so this arm
                                          # carries the same Failure+drop guard
                                          # as the match arms above (W2-R1-2).
                                          # NO progress bump here (O2):
                                          # child_owed() already silences the
                                          # clock in the tail (N1), and a bump
                                          # would let a mid-run fold reset a
                                          # wedged child's deadline.
        owed = child_owed()               # read once: the reset below and the
        if not owed:                      # stall half agree by construction
            drv.last_progress = now()     # (W2-R1-1). Nothing owed means the
                                          # clock has nothing to measure —
                                          # without this an arbiter tail ages it
                                          # past STALL_S and the child is killed
                                          # the instant the file un-parks, with
                                          # zero ms to answer the task just
                                          # sent. While the child owes anything
                                          # — the wedge O2 protects — owed is
                                          # non-empty and no reset happens, so a
                                          # mid-run fold still cannot save one.
        if (emptied and outstanding() and not stopping.is_set()
                and (dead
                     or (owed
                         and now() - drv.last_progress > STALL_S))):
            fail_outstanding(wedged=child.exitcode is None)
            # `not stopping`: once the user has aborted, a file still in flight
            # was *interrupted*, not broken, and must not be written to the CSV
            # as a failure — the abort discards in-flight work by design and
            # the next run picks those files up. Without this guard a Ctrl-C
            # that races the liveness check manufactures error rows, which are
            # retirements and therefore outlive the run that invented them.
            # LAST, after the recv loop AND poll (M1), and only once the pipe
            # is `emptied`: a result already in it is consumed first and never
            # mis-blamed. The outer outstanding() guard keeps a dead child's
            # exitcode from re-firing over an empty set every drain (N6).

    # --- the two subtractions, differing by exactly the parked set -----------
    # Neither counts a launched file: the child has answered for it, and a dead
    # one cannot cost it the pixels already here. If its next step is a task,
    # `land` sends it and the file is owed again.

    def launched() -> set[int]:
        return {x.message.index for x in drv.launched}

    def outstanding() -> list[tuple[int, Path]]:
        """Who to fail when the child is gone: admitted, unretired, and still
        needing the child (M4). Under `--skip-embed` a parked file needs
        nothing further — its paid answer folds and retires it as `Retired` on
        its own — so it is excluded; in every other mode its next step is an
        `EmbedRenderTask` a dead child cannot serve."""
        held = launched()
        return [(i, f) for i, f in drv.admitted_files.items()
                if i not in done.retired_ids and i not in held
                and not (cfg.skip_embed and i in poser.parked)]

    def child_owed() -> list[tuple[int, Path]]:
        """What counts as evidence of child liveness (N1): admitted, unretired,
        minus **all** parked files in every mode. A wedged child is always
        holding a task so a wedge never empties this; a healthy arbiter tail,
        where the child is idle by construction (I1), always does — which is
        what keeps the stall clock from running against arbiter latency
        (24 s mean, 45 s p95)."""
        held = launched()
        return [(i, f) for i, f in drv.admitted_files.items()
                if i not in done.retired_ids and i not in held
                and i not in poser.parked]

    def fail_outstanding(wedged: bool) -> None:
        """A wedged child is killed first — the drain path's join is untimed
        and must never meet a live wedge (M3) — then every file it still owes
        becomes a `Failure` row. Retirement is idempotent (J2) and the
        `Release`s go to a dead child harmlessly.

        It never calls `poser.drop`: a parked file's in-flight answer is
        already paid for and must still fold before `flush` (N3, C-R2-2) —
        `drop` would cancel exactly the future the quiescence loop is waiting
        to record."""
        if wedged:
            child.kill()
        drv.child_failed = True
        why = ("stopped responding" if wedged
               else f"exited with code {child.exitcode}")
        for index, f in outstanding():    # a snapshot: done.on mutates
            done.on(Failure(f, index, f"render child {why}"))

    # --- the walk ------------------------------------------------------------

    with _first_ctrl_c(stopping):
        try:
            for index, f in enumerate(cfg.walker):
                while (not drv.child_failed and not stopping.is_set()
                       and drv.admission.in_flight() >= cfg.window):
                    drain(block=True)     # liveness lives inside drain (M1),
                                          # so this gate — where the child
                                          # spends the whole run — is covered
                if drv.child_failed or stopping.is_set():
                    break                 # AFTER the gate (O3): fail_outstanding
                                          # fires inside it and releases it by
                                          # retiring, so a break checked only at
                                          # the loop top would admit one more
                                          # file to a known-dead child
                drv.admission.admitted += 1
                drv.admitted_files[index] = f
                try:
                    # can_arbitrate() is read per admission, not once: a
                    # breaker that trips mid-run must stop the marked backlog
                    # re-rendering from that point on (C5)
                    dispatch(route(f, index, cfg.ctx,
                                   arbiter_available=cfg.poser.can_arbitrate()))
                except Exception as e:    # the warm path's error boundary (J3):
                    done.on(Failure(f, index, str(e)))   # route stats a file
                drain(block=False)        # the cache may list but that vanished,
                                          # and done.on(hit) loads the .npy
            while not stopping.is_set() and (drv.admission.in_flight() > 0
                                             or poser.parked):
                drain(block=True)         # quiescence FIRST (I1): the arbiter
                                          # tail resolves files long after the
                                          # walker runs dry. The parked clause
                                          # only differs after fail_outstanding
                                          # (N3) — retirement emptied in_flight,
                                          # but each fold still record_pose()s,
                                          # so the paid answers land before
                                          # flush. Bounded by the arbiter's own
                                          # 300 s transport deadline (O4), not
                                          # by anything here: five quiet minutes
                                          # is a tail, not a hang.
            if stopping.is_set():
                _abort(cfg)
                return
            tasks.send(EndOfInput())      # every Release precedes it (FIFO)
            _collect_child_stages(results, len(_processes(child)))  # its reply,
                                          # under --instrument
            _join_child(child, tasks)     # TIMED, like every other join (F-8)
        finally:
            done.flush()                  # main thread, both paths — and in a
                                          # finally, so a bug above still leaves
                                          # the pose cache and the partial CSV
    if child.exitcode not in (0, None):   # AFTER flush, to stderr, never a
        # None means _join_child gave up on an unreapable child and has already
        # said so in more detail; "child exit None" would only muddy it.
        print(f"child exit {child.exitcode}", file=sys.stderr)   # raise (M5,
        # L2): on a clean walk the run is complete and correct here and the
        # exitcode only says HOW the child ended; on the dead-child path this
        # line plus the truncated CSV IS the crash report — the lost work is
        # already Failure rows from drain's check.


def _processes(child) -> list:
    """What is behind the `child` seam: the one process, or those a
    `RenderPool` has left."""
    return list(child.procs.values()) if hasattr(child, "procs") else [child]


def _abandon(child, tasks: Transport) -> None:
    """Stop waiting on a child that will not reap, on every wait there is.

    Bounding the driver's own join is not enough, because two more untimed
    joins run after `run` returns and neither is ours:

    * `multiprocessing.util._exit_function` walks `active_children()` and calls
      `p.join()` — no timeout — for each. Dropping the child from the
      bookkeeping set is the only way to leave that loop; `terminate()` has
      already been tried by then and, on the case that gets us here, did
      nothing. The child is a `daemon` process the kernel will reap when it
      finally leaves its ioctl, so what is dropped is the *wait*, not cleanup.
    * `tasks`' feeder thread is joined untimed by `Queue._finalize_join`. It is
      only ever stuck when the pipe is full and the reader is alive but not
      reading — precisely the wedged child — so `close()` (cancel_join_thread,
      the abort path's I6 move) is the same abandonment applied to the queue.

    Both are best-effort by construction: a fake child in the tests is in no
    `_children` set and a fake transport may have no `close`, and neither may
    turn giving up on a wedge into an exception on the way out."""
    try:
        from multiprocessing import process as _mp_process
        _mp_process._children.difference_update(_processes(child))
    except Exception:
        pass
    try:
        tasks.close()
    except Exception:
        pass


def _join_child(child, tasks: Transport) -> None:
    """Wait JOIN_S for the child, kill it, wait JOIN_S more, then give up.

    The clean path arrives here two ways. After a real quiescence the child is
    idle, has been sent `EndOfInput`, and exits inside milliseconds — the first
    join returns and nothing else in here runs. After `fail_outstanding` it has
    already been `kill()`ed and quiescence was manufactured out of its
    `Failure` rows; if SIGKILL did not take, no length of waiting will change
    that, because the realistic way a render child stops responding *and*
    survives SIGKILL is one uninterruptible kernel wait — the amdgpu/DRM
    ioctls the Filament renderer lives inside are exactly that, and a process
    in D state does not die and does not reap.

    Giving up is safe and losing the child is not: every result it owed is
    already a `Failure` row, `done.flush()` runs next, and the run's product
    (the caches) is written. The line goes to stderr next to the exitcode line
    for the same reason that one does — it is the crash report, not a raise."""
    child.join(JOIN_S)
    if child.exitcode is None:
        child.kill()                  # a no-op if fail_outstanding got here
        child.join(JOIN_S)            # first; SIGKILL is not idempotency-shy
    if child.exitcode is None:
        _abandon(child, tasks)
        print(f"render child {getattr(child, 'pid', '?')} did not exit after "
              f"SIGKILL (stuck in the kernel); abandoning it — it is a daemon "
              f"and the run's caches are written below", file=sys.stderr)


def _collect_child_stages(results: Transport, children: int) -> None:
    """Fold each render child's stage totals into this process's instrument
    (F-7). A no-op unless `--instrument` is on — the child sends nothing then,
    and waiting for a message that will never come would cost every run
    STAGES_S of silence.

    Safe only here: `EndOfInput` follows quiescence (I1), so the drain has
    already consumed every result and this is the only thing that can be on the
    queue. A timeout drops the child's table and nothing else — the run is
    complete and correct by this point."""
    if not instrument.enabled():
        return
    deadline = now() + STAGES_S
    while children and now() < deadline:
        m = results.recv(SHORT)
        if isinstance(m, ChildStages):
            instrument.merge(m.rows)
            children -= 1


def _abort(cfg: DriverConfig) -> None:
    """Ctrl-C, in the order §Shutdown fixes. Nothing here is optional and
    nothing commutes: the queue is dropped before the fold so no idle worker
    starts new work mid-abort (I7); the pose cache — the only artifact whose
    loss costs money — is durable *before* the one long wait, which is what
    bounds a second Ctrl-C's damage to the calls it interrupts; and the second
    flush picks up whatever `settle` recovered.

    Launched forwards are dropped with the rest of the in-flight work: landing
    tiles could submit a new arbiter call, and the next run embeds them again."""
    poser, done = cfg.poser, cfg.done
    cfg.arbiter.shutdown()
    poser.fold_done()
    done.flush()
    parked = len(poser.parked)        # what fold_done left is the wait's size
    if parked:
        # The abort's one long silent window is `settle`, a quiet process reads
        # as a hung one, and the reflex answer to a hang is the second Ctrl-C.
        # This line prices that keystroke honestly: the run is durable, these
        # are not. A narration that could only say "please wait" would not be
        # worth the code.
        print(f"saved {len(done.rows)} rows + pose cache; folding {parked} "
              f"in-flight VLM calls already paid for (up to {FOLD_S:g}s) — "
              f"Ctrl-C again forfeits only those {parked}", file=sys.stderr)
    abandoned = poser.settle(FOLD_S)
    done.flush()                      # AGAIN: idempotent, picks up the folds
    if abandoned:
        print(f"{abandoned} calls did not answer within {FOLD_S:g}s; those "
              f"files keep their ensemble pose", file=sys.stderr)
    cfg.tasks.close()                 # cancel_join_thread: unflushed pickles
    _join_child(cfg.child, cfg.tasks)  # must not hold the process open (I6) —
                                      # one join policy on both paths (F-8),
                                      # because _exit_function's own untimed
                                      # join is waiting on the far side of
                                      # either one
