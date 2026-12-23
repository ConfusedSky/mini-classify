"""src/render_pool.py, on real spawned processes and real queues. Only the
drawing is fake: `scripted_child` answers tasks the way `run_child` does and
does what its config says to a given file, so a death here is a SIGKILL and a
wedge is a SIGSTOP."""
import os
import signal
import struct
import threading
import time
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest

from src import driver, instrument, render_child, render_pool
from src.messages import (ChildLost, ChildStages, EmbedRenderTask, EmbedViews,
                          EndOfInput, PoseRenderTask, PoseTiles, Release,
                          Resolved)
from src.render_pool import CHILD_GB, MALLOC, RenderPool, window_for
from tests.test_driver import POSE, Rig, f

IMAGES = [np.zeros((512, 512, 3), np.uint8)]     # past what a pipe holds

MID_MESSAGE = {"die mid-message": signal.SIGKILL, "stop mid-message": signal.SIGSTOP}


def scripted_child(tasks, results, cfg):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    me, held, images = os.getpid(), set(), cfg.get("images", IMAGES)
    while True:
        m = tasks.recv(timeout=1.0)
        if m is None:
            continue
        if isinstance(m, EndOfInput):
            results.send(ChildStages((("main", "view-render", 1.0, 1),)))
            results.flush()
            os._exit(0)
        if isinstance(m, Release):
            held.discard(m.index)
            continue
        act = cfg.get((m.index, type(m).__name__))
        if act in ("die", "die late"):
            time.sleep(0.5 if act == "die late" else 0)    # the feeder is done
            os.kill(me, signal.SIGKILL)
        if act == "stop":
            os.kill(me, signal.SIGSTOP)
        if isinstance(m, PoseRenderTask):
            held.add(m.index)
            geo = {"pid": me, "malloc": {k: os.environ.get(k) for k in MALLOC}}
            results.send(PoseTiles(m.file, m.index, geo, [images]))
        else:
            time.sleep(cfg.get("draw", 0))
            results.send(EmbedViews(m.file, m.index, m.pose,
                                    [(me, m.index in held)] + images))
        if act in MID_MESSAGE:
            time.sleep(0.5)             # its result is out; now half a frame
            os.write(results._q._writer.fileno(), struct.pack("!i", 1000) + b"x" * 9)
            os.kill(me, MID_MESSAGE[act])


@pytest.fixture
def pool(monkeypatch):
    monkeypatch.setattr(render_child, "run_child", scripted_child)
    made = []

    def make(n, cfg=None, **kw):
        made.append(RenderPool(n, **kw).spawn(cfg or {}))
        return made[-1]
    yield make
    for p in made:
        p.kill()
        p.close()


def pose_task(i):
    return PoseRenderTask(f(i), i)


def view_task(i):
    return EmbedRenderTask(f(i), i, POSE, True)


def take(pool):
    """The next message, asked for the way the driver asks."""
    end = time.monotonic() + 30
    while (m := pool.recv(driver.SHORT)) is None:
        assert time.monotonic() < end, "nothing came"
    return m


def run_driver(monkeypatch, pool, files, **kw):
    """`driver.run` over the pool, on a thread so a hang fails the test."""
    routes = {(i, True): view_task(i) for i in range(files)}
    rig = Rig(monkeypatch, files=files, window=pool.window, routes=routes,
              answers={i: Resolved(f(i), i, True) for i in range(files)}, **kw)
    rig.cfg.tasks = rig.cfg.results = rig.cfg.child = pool
    release = rig.done._retire

    def retire(index):          # Done's Release, which the fake leaves out
        release(index)
        pool.send(Release(f(index), index))
    rig.done._retire = retire
    boom = []

    def go():
        try:
            driver.run(rig.cfg)
        except BaseException as e:
            boom.append(e)
    th = threading.Thread(target=go, daemon=True)
    th.start()
    th.join(60)
    assert not th.is_alive(), "the run did not end"
    assert not boom, boom
    return rig


def failed(rig):
    return {i: r.error for i, r in rig.done.rows.items() if hasattr(r, "error")}


# --- routing -----------------------------------------------------------------

def test_a_file_stays_with_the_child_that_holds_its_mesh(pool):
    p = pool(3)
    who = {}
    for i in range(6):
        p.send(pose_task(i))
    for _ in range(6):
        m = take(p)
        who[m.index] = m.geo_scores["pid"]
    assert sorted(list(who.values()).count(pid) for pid in p.pid) == [2, 2, 2]
    for i in range(6):
        p.send(view_task(i))
    for _ in range(6):
        m = take(p)
        assert m.views[0] == (who[m.index], True)


def test_a_release_goes_to_the_child_that_holds_the_mesh_and_only_there(pool, monkeypatch):
    p = pool(2)
    for i in (0, 1):
        p.send(pose_task(i))            # one each
    heard = []
    for k, t in enumerate(p.tasks):
        monkeypatch.setattr(t, "send", lambda m, k=k: heard.append((k, m)))
    p.send(Release(f(1), 1))
    p.send(Release(f(1), 1))            # already gone: nobody's
    assert heard == [(1, Release(f(1), 1))]


def test_the_child_with_the_least_to_do_gets_the_next_file(pool):
    p = pool(2, {(0, "PoseRenderTask"): "stop"})
    for i in range(4):
        p.send(pose_task(i))            # 0 and 2 to one child, 1 and 3 to the other
    assert {take(p).index for _ in range(2)} == {1, 3}
    p.send(pose_task(4))
    assert take(p).index == 4


# --- losing a child ----------------------------------------------------------

@pytest.mark.parametrize("how", ["die", "die mid-message"])
def test_a_killed_child_fails_only_the_file_it_was_drawing(pool, monkeypatch, capsys, how):
    """Killed mid-message it leaves half a frame, which must not swallow the
    next child's."""
    p = pool(3, {(4, "PoseRenderTask"): how, "draw": 0.05})
    rig = run_driver(monkeypatch, p, files=20)
    lost = failed(rig)
    assert set(lost.values()) <= {"render child exited with code -9"}
    assert set(lost) == ({4} if how == "die" else set())    # its result was out
    assert len(rig.done.rows) == 20, "the walk must go on without it"
    assert "2 children left" in capsys.readouterr().err


@pytest.mark.parametrize("how", ["stop", "stop mid-message"])
def test_a_wedged_child_fails_only_the_file_it_was_drawing(pool, monkeypatch, how):
    """Healthy children keep answering throughout, so one shared stall clock
    would never fire."""
    monkeypatch.setattr(driver, "STALL_S", 3.0)
    p = pool(3, {(4, "PoseRenderTask"): how, "draw": 0.05})
    rig = run_driver(monkeypatch, p, files=60)
    lost = failed(rig)
    assert set(lost.values()) <= {"render child stopped responding"}
    assert set(lost) == ({4} if how == "stop" else set())
    assert len(rig.done.rows) == 60
    assert p.exitcode == -signal.SIGKILL and p.pid == []


def test_what_a_child_sent_before_it_died_is_read_first(pool):
    p = pool(2, {(2, "PoseRenderTask"): "die late", "images": []})
    for i in (0, 1, 2):
        p.send(pose_task(i))            # 0 and 2 go to the same child
    p.procs[0].join(30)
    got = [take(p) for _ in range(3)]
    lost = [m for m in got if isinstance(m, ChildLost)]
    assert [m.files for m in lost] == [((2, f(2)),)]
    assert {m.index for m in got if isinstance(m, PoseTiles)} == {0, 1}
    assert p.exitcode is None


def test_only_the_task_that_killed_a_child_is_not_sent_on(pool):
    """0 is drawn but its answer is still in the child, 2 kills it, 4 waits.
    Failing 0 instead would hand 2 to the other child."""
    p = pool(2, {(2, "PoseRenderTask"): "die"})
    for i in range(6):
        p.send(pose_task(i))            # 0, 2 and 4 to one child
    p.procs[0].join(30)                 # nobody reads until it is dead
    got = [take(p) for _ in range(6)]
    assert [m.files for m in got if isinstance(m, ChildLost)] == [((2, f(2)),)]
    assert {m.index for m in got if isinstance(m, PoseTiles)} == {0, 1, 3, 4, 5}


def test_a_release_is_no_task_when_the_killer_is_looked_for(pool):
    """Every retired file sends one. Counted, they would put the child ahead of
    the tasks it was sent, and the killer would be sent on."""
    p = pool(2, {(0, "EmbedRenderTask"): "die"})
    for i in range(8):
        p.send(pose_task(i))            # 0, 2, 4 and 6 to one child
    for _ in range(8):
        take(p)
    p.send(view_task(2))                # drawn, and unsent when it dies
    p.send(Release(f(6), 6))
    p.send(view_task(0))
    p.send(view_task(4))
    p.procs[0].join(30)
    got = [take(p) for _ in range(3)]
    assert [m.files for m in got if isinstance(m, ChildLost)] == [((0, f(0)),)]
    assert {m.index: m.views[0] for m in got if isinstance(m, EmbedViews)} == {
        i: (p.pid[0], False) for i in (2, 4)}


def test_a_task_sent_on_to_a_child_that_is_dead_too_moves_again(pool):
    p = pool(3, {(0, "PoseRenderTask"): "die"})
    p.procs[1].kill()
    p.procs[1].join(30)                 # and nobody has asked yet
    for i in range(6):
        p.send(pose_task(i))
    p.procs[0].join(30)
    got = [take(p) for _ in range(7)]
    assert sorted(m.files for m in got if isinstance(m, ChildLost)) == [
        (), ((0, f(0)),)]
    assert sorted(m.index for m in got if isinstance(m, PoseTiles)) == [1, 2, 3, 4, 5]


def test_a_child_that_dies_before_any_task_costs_no_file(pool):
    p = pool(2)
    p.procs[0].kill()                   # still starting up
    for i in range(4):
        p.send(pose_task(i))
    got = [take(p) for _ in range(5)]
    assert [m.files for m in got if isinstance(m, ChildLost)] == [()]
    assert {m.index for m in got if isinstance(m, PoseTiles)} == {0, 1, 2, 3}


def test_an_idle_child_is_not_wedged_when_work_comes(pool, monkeypatch):
    p = pool(2, {"draw": 0.2})
    p.send(pose_task(0))
    take(p)                             # up, and owing nothing from here
    monkeypatch.setattr(driver, "STALL_S", 1.0)
    time.sleep(1.2)
    p.send(view_task(0))
    assert isinstance(take(p), EmbedViews)


def test_a_wedge_is_the_pools_to_find_before_the_drivers(pool, monkeypatch, capsys):
    """The driver's clock kills every child. With the healthy ones idle both
    clocks run, and the pool's has to win."""
    monkeypatch.setattr(driver, "STALL_S", 3.0)
    p = pool(2, {(0, "PoseRenderTask"): "stop"})
    rig = run_driver(monkeypatch, p, files=2)
    assert set(failed(rig)) == {0}
    assert "1 children left" in capsys.readouterr().err


def test_a_file_whose_child_is_gone_is_drawn_by_another(pool):
    p = pool(2, {(2, "PoseRenderTask"): "die"})
    p.send(pose_task(0))
    p.send(pose_task(1))
    assert {take(p).index for _ in range(2)} == {0, 1}
    p.send(pose_task(2))                # with 0, whose pose is still parked
    assert isinstance(take(p), ChildLost)
    p.send(view_task(0))
    m = take(p)
    assert m.index == 0 and m.views[0] == (p.pid[0], False)


def test_losing_every_child_stops_the_walk(pool, monkeypatch):
    p = pool(2, {(i, "PoseRenderTask"): "die" for i in range(100)})
    rig = run_driver(monkeypatch, p, files=100)
    assert set(failed(rig)) == set(rig.done.rows) and len(rig.done.rows) < 20
    assert rig.done.flushes == 1


def test_a_child_that_dies_under_ctrl_c_writes_no_error_row(pool, monkeypatch):
    """Ctrl-C before a child has installed SIG_IGN kills it: those files were
    interrupted, not broken."""
    p = pool(2, {(0, "PoseRenderTask"): "die"})
    seen, recv_nowait = [], p.recv_nowait

    @contextmanager
    def pressed_while_receiving(stopping):
        def patient():
            stopping.set()
            while not seen and (m := recv_nowait()) is None:
                time.sleep(0.01)
            return None if seen else seen.append(m) or m
        monkeypatch.setattr(p, "recv_nowait", patient)
        yield
    monkeypatch.setattr(driver, "_first_ctrl_c", pressed_while_receiving)
    rig = run_driver(monkeypatch, p, files=1)
    assert isinstance(seen[0], ChildLost)
    assert rig.done.rows == {}


# --- the end -----------------------------------------------------------------

def test_every_childs_stages_come_home(pool, monkeypatch, capsys):
    rows = []
    monkeypatch.setattr(instrument, "enabled", lambda: True)
    monkeypatch.setattr(instrument, "merge", rows.append)
    p = pool(3)
    run_driver(monkeypatch, p, files=6)
    assert len(rows) == 3
    assert p.exitcode == 0
    assert "children left" not in capsys.readouterr().err    # an exit, not a loss


class Unreapable:
    pid = 4242
    exitcode = None

    def __init__(self):
        self.killed = 0

    def kill(self):
        self.killed += 1

    def join(self, timeout):
        time.sleep(timeout)


def test_children_that_outlive_sigkill_are_all_abandoned_on_one_deadline(monkeypatch):
    from multiprocessing import process
    monkeypatch.setattr(driver, "JOIN_S", 0.3)
    p = RenderPool(3)
    p.procs = {k: Unreapable() for k in range(3)}
    stuck = set(p.procs.values())
    monkeypatch.setattr(process, "_children", set(stuck))
    t0 = time.monotonic()
    driver._join_child(p, p)
    assert time.monotonic() - t0 < 3 * 0.3
    assert all(c.killed for c in stuck)
    assert not process._children & stuck


def test_a_wedge_that_outlives_sigkill_is_abandoned_when_it_is_lost(monkeypatch):
    """The run goes on after this one, so nothing later may wait for it."""
    from multiprocessing import process
    monkeypatch.setattr(driver, "JOIN_S", 0.05)
    monkeypatch.setattr(driver, "STALL_S", 0.1)
    p = RenderPool(2)
    p.procs = {k: Unreapable() for k in range(2)}
    monkeypatch.setattr(process, "_children", set(p.procs.values()))
    p.send(pose_task(0))
    p.tasks[0].taken.value = 1          # and stuck on it
    time.sleep(0.15)
    lost = p.recv_nowait()
    assert lost == ChildLost("stopped responding", ((0, f(0)),))
    assert process._children == set(p.procs.values()) and len(p.procs) == 1


# --- what the children are started with --------------------------------------

def test_the_malloc_settings_reach_the_children_and_nobody_else(pool, monkeypatch):
    monkeypatch.setenv("MALLOC_TRIM_THRESHOLD_", "4096")       # the user's own wins
    before = dict(os.environ)
    p = pool(2)
    assert dict(os.environ) == before
    p.send(pose_task(0))
    assert take(p).geo_scores["malloc"] == {**MALLOC, "MALLOC_TRIM_THRESHOLD_": "4096"}


def test_one_child_would_get_the_drivers_own_window():
    assert window_for(1) == driver.WINDOW


def test_more_children_than_memory_is_said_out_loud(pool, monkeypatch, capsys):
    free = lambda gb: lambda: SimpleNamespace(available=gb * 2**30)
    monkeypatch.setattr(render_pool.psutil, "virtual_memory", free(4 * CHILD_GB))
    pool(2)
    assert capsys.readouterr().err == ""
    monkeypatch.setattr(render_pool.psutil, "virtual_memory", free(CHILD_GB))
    pool(2)
    assert "WARNING: 2 render children" in capsys.readouterr().err
