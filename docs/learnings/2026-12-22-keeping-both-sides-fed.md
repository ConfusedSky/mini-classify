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

`sample60` is 60 local STLs matched to `embed-cache512`'s file-size quantiles.
Two rounds, arm order flipped between them.

| arm | mid-run, s/model | `steady`, s/model | gain, mid-run |
|---|---|---|---|
| main (9f63610) | 1.410, 1.372 | 1.383, 1.350 | 1.00x |
| + eager admission, window 6 | 1.152, 1.149 | 1.146, 1.144 | 1.21x |
| + two forwards in flight | 1.015, 1.022 | 1.011, 1.017 | **1.37x** |

**Mid-run** counts from the 8th retirement to the 8th from last. `steady` runs to
the last one, so a deep window is credited there with files it started earlier.

The second forward is worth 1.13x on top of the simpler change, which is why it
stayed. It needed two details, and either one missing silently serialises it: the
input has to be copied from pinned memory, because a pageable copy waits for the
forward in progress, and the host copy of the result has to be queued at launch,
because one asked for later sits behind the next forward.

The 4060 is now the limit. Its forwards cost about 1.0 s per model, so scheduling
has little left to give; the next gains have to make the forwards cheaper.

## Quality

Nothing is keyed differently. The window changes the order in which the child
draws, and Filament's output depends on draw history, so vectors do move. Against
main on `sample60`: 60 of 60 poses the same, 60 of 60 top-3 label lists the same,
view 1 − cosine median 4.8e-04, max 6.9e-03. Two runs of one arm write
byte-identical `.npy` files, and so do the arms with one and two forwards in
flight. `front_view` differs on 5 of 60.

## When things go wrong

The real CLI on 16 files, interrupted as the sixth forward launched, with a
second one still running:

| | outcome |
|---|---|
| child SIGKILLed, view forwards running | both landed with their `.npy`; only the 4 files the child still owed got error rows; exit in 0.7 s |
| child SIGKILLed, tile forwards running | all 6 poses recorded; all 6 files failed, since nobody was left to render views |
| Ctrl-C to the process group | no error rows, 4 finished files written, exit in 5.2 s (the bounded wait on a child that ignores SIGINT) |
| Ctrl-C twice | immediate exit, no error rows, rows and pose cache on disk |

**A child killed partway through a message used to hang the parent for ever.** It
sends about 9 MB of images through a 64 KB pipe, so it is partway through one
whenever the parent is not reading. The parent held its own copy of the pipe's
write end, so the kernel never reported end of file.
`MpQueueTransport.receive_only` closes that copy after the spawn.

A child that is *stopped* partway through a message, rather than killed, still
hangs the parent: the pipe is open and the bytes never come, so `recv`'s timeout
does not apply and the stall deadline is never reached.

## Memory

Twelve of the heaviest STLs in the collection's local copies, 102 to 221 MB on
disk, so six pinned meshes are close to the worst the window allows. One run each:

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
