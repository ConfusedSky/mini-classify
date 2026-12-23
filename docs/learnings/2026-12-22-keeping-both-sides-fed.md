# Keeping both sides fed: eager admission, window 6, two forwards in flight

*2026-12-22. `classify_stls.py`, `--pose-vlm off`, 8 views at 512 px,
`google/siglip2-so400m-patch16-512`, a fresh scratch cache per run (nothing here
touched `embed-cache512`). Files on local NVMe with a warm page cache, laptop in
the `performance` profile, nothing else on either GPU. The STLLibrary volume was
not used.*

Main indexed a cold model in about 1.4 s while neither device was busy: the 4060
70% of the time, the render child about half. Each was waiting for the other
because of how the parent scheduled them. Three changes, no pixel or model
change:

- **A blocking `drain` waits at most once.** It used to keep receiving until it
  heard 0.25 s of silence, and only then let the walk admit the next file. A
  retirement therefore opened a slot that nobody filled while the child sat idle.
- **`WINDOW` is 6**, not 3. With three files admitted and the parent holding one,
  the child had two to work on, one of them often waiting for its pose.
- **Two forwards run at once** (`driver.AHEAD`). `Embedder.embed_tiles` and
  `embed_views` return at the launch, and `drain` lands the oldest when its CUDA
  event fires. Preprocessing and scoring now happen while the 4060 works.

## What it bought

`sample60` is 60 local STLs matched to `embed-cache512`'s file-size quantiles, run
twice with the arm order flipped. `lib120` is 120 collection files drawn the same
way, run once (110 retire in either arm). All in s/model:

| sample | arm | whole cohorts | retirement 8 to n−8 | `steady` |
|---|---|---|---|---|
| `sample60` | main (9f63610) | 1.408, 1.371 | 1.410, 1.372 | 1.383, 1.350 |
| | + eager admission, window 6 | 1.197, 1.196 | 1.152, 1.149 | 1.146, 1.144 |
| | + two forwards in flight | 1.055, 1.062 | 1.015, 1.022 | 1.011, 1.017 |
| `lib120` | main | 1.486 | 1.498 | 1.496 |
| | all three | 1.182 | 1.191 | 1.153 |

**1.31x on `sample60` and 1.26x on `lib120`, read over whole cohorts.** Files
retire a window at a time: six within 2 s, then nothing for 4. A span that is not a
multiple of six counts part of a cohort, and 8 to n−8 on 60 files is seven and a
half of them, which reads 1.37x. `steady` flatters a deep window for a second
reason: it runs to the last retirement and so is credited with files started
earlier. Use a multiple of `WINDOW` retirements, or the whole run on a long sample.

The second forward is worth 1.13x on top of the simpler change (the same code with
`AHEAD = 1`), which is why it stayed. It needed two details, and either one missing silently serialises it: the
input has to be copied from pinned memory, because a pageable copy waits for the
forward in progress, and the host copy of the result has to be queued at launch,
because one asked for later sits behind the next forward.

The 4060 is now the limit on typical files. Its forwards cost about 1.0 s per
model, so scheduling has little left to give; the next gains have to make the
forwards cheaper. The heaviest meshes are the exception: on the twelve below the
render child is the limit and there is no gain. The run took 66 s against main's
62 s, one run each, so it may be a little slower.

The 4060 is busy 87 to 92% of a run where it was 66 to 69%. No run here lasted
three minutes and each started cool, so what the extra heat costs over a full
collection is unknown.

**The arbiter does not get worse.** With its calls replaced by sleeps drawn from
recorded `gemini-3.5-flash` latencies (no network), `sample60` went from 2.45 to
1.48 s/model over the whole run, one run each. Main made 18 calls and this 17:
three models crossed the 0.45 gate, because their margins sit close to it or moved
with the draw order. The replay always abstains, so this says nothing about picks
the real arbiter would make.

## Quality

Nothing is keyed differently. The window changes the order in which the child
draws, and Filament's output depends on draw history, so vectors do move. The
same as main's:

| | poses | top-1 | top-3 list | `front_view` | view 1 − cosine, median / max |
|---|---|---|---|---|---|
| `sample60` | 60/60 | 60/60 | 60/60 | 55/60 | 4.8e-04 / 6.9e-03 |
| `lib120` | 108/110 | 107/110 | 99/110 | 103/110 | 3.1e-04 / 3.2e-03 |
| `sample60`, arbiter replayed | 60/60 | 58/60 | 56/60 | 54/60 | not computed |

Pose margins move too, by a median of 0.012 and at most 0.17 on `sample60`, which
puts 3 of its 60 models on the other side of the arbiter's gate, and 1 of 110 on
`lib120`.

How far main moves from itself when it draws the same files in another order has
not been measured here, so these counts have no floor to be read against yet.

Two runs of one arm write byte-identical `.npy` files, and so do the arms with one
and two forwards in flight. The second forward therefore moves nothing; the rest
is put down to draw order.

`Done` now scores in fp32 on the CPU, where it used fp16 on the GPU. That applies
to cached files too: a warm re-run can write a `results.csv` that differs from an
older one with no cache change. The difference was measured in 2026-08 at one top-1
flip in 2,943 models (`eval/score_precision.py`).

## When things go wrong

The real CLI on 16 files, interrupted as the sixth forward launched, with a
second one still running:

| | outcome |
|---|---|
| child SIGKILLed, view forwards running | both landed with their `.npy`; only the 4 files the child still owed got error rows; exit in 0.7 s |
| child SIGKILLed, tile forwards running | all 6 poses recorded; all 6 files failed, since nobody was left to render views |
| Ctrl-C to the process group | no error rows, 4 finished files written, exit in 5.2 s (the bounded wait on a child that ignores SIGINT) |
| Ctrl-C twice | immediate exit, no error rows, rows and pose cache on disk |

**A child that stops partway through a message used to hang the parent for ever**
(#26). It sends about 9 MB of images through a 64 KB pipe, so it is partway
through one whenever the parent is not reading. `mp.Queue.get` times only the
first byte and reads the rest untimed, which put the parent out of reach of its
own liveness check. `MpQueueTransport.recv` now reads the frames itself: the
timeout still holds partway through a message, and a partial one is kept for the next call.

Keeping the child busy makes this more likely than it was. With the child sent
SIGSTOP at the same launch, main retired its files as `stopped responding` in
6.8 s (`STALL_S` cut to 6 s) while an earlier version of this change hung, one run
each. `render_to_image` holds the GIL, so a driver wedge can stop the feeder
thread between a message's header and its body in the same way.

## Memory

The twelve heaviest STLs of a 602-model local copy of the collection, 102 to
221 MB on disk. The full collection has files up to 404 MiB, and its worst six
neighbours in walk order hold about 1.0 GiB against this sample's 0.8, so a full
run can go somewhat higher. One run each:

| peak | main | window 6 |
|---|---|---|
| child RSS | 3.5 GB | 5.0 GB |
| both processes, PSS | 6.9 GB | 8.0 GB |
| iGPU GTT, above idle | 2.5 GB | 3.8 GB |
| 4060 | 2.9 GB | 2.9 GB |

## Reading `--instrument` now

`gpu-wait` is new: a forward is running and the parent has nothing else to do.
`results-wait` therefore means the 4060 is idle too, and it fell from 15.9 s to
1.6 s over `sample60`. `pose-embed` and `embed` are preprocessing, launch and the
ensemble; the forward itself is in neither, and waits for the two kinds of
forward cannot be told apart in the table.
