# Keeping both sides fed: eager admission, window 6, two forwards in flight

*2026-12-22. `classify_stls.py`, `--pose-vlm off`, 8 views at 512 px,
`google/siglip2-so400m-patch16-512`, a fresh scratch cache per run (nothing here
touched `embed-cache512`). Files on local NVMe with a warm page cache, laptop in
the `performance` profile unless a figure says otherwise, nothing else on either GPU. The STLLibrary volume was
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
way, run once in each power profile (110 retire in either arm). All in s/model:

| sample | arm | whole cohorts | retirement 8 to n−8 | `steady` |
|---|---|---|---|---|
| `sample60` | main (9f63610) | 1.408, 1.371 | 1.410, 1.372 | 1.383, 1.350 |
| | + eager admission, window 6 | 1.197, 1.196 | 1.152, 1.149 | 1.146, 1.144 |
| | + two forwards in flight | 1.055, 1.062 | 1.015, 1.022 | 1.011, 1.017 |
| `lib120` | main | 1.486 | 1.498 | 1.496 |
| | all three | 1.182 | 1.191 | 1.153 |
| `lib120`, `balanced` | main | 1.604 | 1.617 | 1.631 |
| | all three, as merged | 1.236 | 1.247 | 1.209 |

**1.31x on `sample60`, 1.26x and 1.30x on `lib120`, read over whole cohorts.** Files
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
render child is the limit and there is no gain: 66 s against main's 62 s in one
pair of runs, 77 s against 77 s in the other.

**So the gain depends on the meshes.** The 219 hand-labelled ones average 25 MB
against `lib120`'s 17, and over the whole run they went only from 1.65 to
1.52 s/model, 1.08x. That pair is not controlled: main ran in the `performance`
profile and this in `balanced`, hours apart, one run each. But the child was the
limit for a quarter of it, with the 4060 down to 46% busy. `lib120` is drawn
evenly over the collection's file sizes, so it is the better guide to a full run.

The 4060 is busy 87 to 92% of a `sample60` or `lib120` run where it was 66 to 69%.
The longest run here is under six minutes, so what the extra heat costs over a
full collection is unknown.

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

| against main | poses | top-1 | top-3 list | `front_view` | view 1 − cosine, median / max |
|---|---|---|---|---|---|
| `sample60` | 60/60 | 60/60 | 60/60 | 55/60 | 4.8e-04 / 6.9e-03 |
| `lib120` | 108/110 | 107/110 | 99/110 | 103/110 | 3.1e-04 / 3.2e-03 |
| **`lib120`, main itself, files in reverse** | 107/110 | 103/110 | 93/110 | 92/110 | 8.1e-04 / 9.6e-03 |
| `sample60`, arbiter replayed | 60/60 | 58/60 | 56/60 | 54/60 | not computed |

Pose margins move too, by a median of 0.012 and at most 0.17 on `sample60`, which
puts 3 of its 60 models on the other side of the arbiter's gate, and 1 of 110 on
`lib120`.

**All of it is inside main's own floor.** Main run over the same `lib120` files in
reverse order moves more than this change does in every column, margins included
(median 0.031 against 0.004, 3 gate crossings against 1). Both poses this change
moved on `lib120` move the same way there. One run each, main's reversed one in the `balanced` profile.

On the 219 hand-labelled meshes (`labels/`, arbiter off) no pick moved: 185 of the
201 poolable labels are right on main and here, and 42 models fall under the gate
against 45.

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
| child SIGSTOPped, view forwards running (`STALL_S` cut to 6 s) | both landed; the 6 files the child still owed failed as `stopped responding`; exit in 6.0 s |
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
run can go somewhat higher. Peaks of two runs each, one in the `performance` and
one in the `balanced` profile:

| peak | main | window 6 |
|---|---|---|
| child RSS | 3.5, 3.5 GB | 5.0, 4.8 GB |
| both processes, PSS | 6.9, 7.7 GB | 8.0, 8.2 GB |
| iGPU GTT, above idle | 2.5, 2.5 GB | 3.8, 3.8 GB |
| 4060 | 2.9 GB | 2.9 GB (first run only) |

The parent's own peak, 5 to 8 GB in either arm, is SigLIP's weights passing through
host memory at start-up and not the window; it settles near 3 GB.

## Reading `--instrument` now

`gpu-wait` is new: a forward is running and the parent has nothing else to do.
`results-wait` therefore means the 4060 is idle too, and it fell from 15.9 s to
1.6 s over `sample60`. `pose-embed` and `embed` are preprocessing, launch and the
ensemble; the forward itself is in neither, and waits for the two kinds of
forward cannot be told apart in the table.
