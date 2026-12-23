# Several render children

*2026-12-22 and 23. `classify_stls.py --render-children N`, arbiter off, 8 views
at 512 px, a fresh scratch cache per run (nothing here touched
`embed-cache512`). Files on local NVMe with a warm page cache; the STLLibrary
volume was not used. The base is the previous entry's branch,
[keeping both sides fed](2026-12-22-keeping-both-sides-fed.md). The laptop was in
the `balanced` profile unless a table says otherwise.*

`src/render_pool.py` puts N render processes behind the three objects the driver
already had for one: `tasks`, `results` and `child`. One child stays the default.
A second is worth 1.26x once the 4060 is waiting for renders, and nothing before
that.

## What it buys

Two towers. `so400m-patch16-512` is production, where the 4060 is the limit.
`base-patch16-256` **stands in for a parent made fast by other work**: it takes the
same images and leaves the render side as the limit.

Whole-run s/model, first admission to last retirement, over `lib120` (120 files
drawn one per file-size quantile, 110 of them models), two rounds with the arm
order reversed:

| `base-patch16-256` | s/model | gain |
|---|---|---|
| one child, window 6 (the base branch) | 0.716, 0.759 | 1.00x |
| two, window 6 | 0.587, 0.585 | **1.26x** |
| three, window 7 | 0.572, 0.588 | 1.27x |
| three, window 10 | 0.550, 0.585 | 1.30x |

On `so400m-patch16-512` and `sample60` there is no effect: one run each at 1.171
s/model for the base, 1.143 for one child here and 1.155 for three, against 1.138
for the base with its files in reverse order. An earlier version of the pool ran
two rounds in the `performance` profile: 1.015 and 1.075 for the base, 1.072 and
1.065 for two children, 1.079 and 1.021 for three.

**Two children do not halve the render side, and a third adds nothing outside the
spread.** Each stage stretches: a model's `view-render` goes from about 365 ms with
one child to 580 with two and 865 with three. They share one iGPU and one power
budget. The parent still waits for renders more than half of the time with three.
An earlier three-child figure of 1.49x on `sample60` did not hold up here. One more
`lib120` run with three children (0.73 to 0.74 s/model) is left out: something else
was using the 4060 when it started.

**The window does not matter much either.** Three children do no better with 10
files admitted than with 7. Every admitted file can pin a mesh, so the pool takes
the shallower one: `max(WINDOW, 2N + 1)`, which is 6 for two children and 7 for
three.

## glibc malloc

Stock malloc returns each mesh-sized array to the kernel and faults it back in for
the next model. `MALLOC_MMAP_THRESHOLD_` and `MALLOC_TRIM_THRESHOLD_` keep that
memory on the heap. Render side alone, no SigLIP, 40 files of `sample60`, three
rounds, order alternated, ms/model:

| children | stock | tuned |
|---|---|---|
| 1 | 806, 914, 898 | 745, 801, 764 |
| 2 | 689, 727, 677 | 647, 676, 579 |
| 3 | 581, 582, 541 | 511, 521, 492 |

That is 9 to 12% off the means. It also shows a third child helping when no parent
runs beside it, which the end-to-end runs do not.

- **Pixels are identical**: 60 of 60 image stacks from 30 models, drawn one at a
  time by one child, hash the same with and without.
- **Only the children get them.** They are in the environment while the children
  start and gone afterwards; glibc reads them once, at process start. Read back
  from `/proc/PID/environ` of every child in every tuned run.
- A pool uses them. One child does not, so that the default stays exactly what it
  was, although it would gain the same 10% of its own time.

The end-to-end arms above ran with a third setting, `MALLOC_TOP_PAD_`. It made no
difference on its own (600 against 604 ms/model, one run each) and was dropped.

## Quality

With one child nothing changes: against the base branch on `sample60`, 60 of 60
`.npy` files are byte-identical, and so are the pose cache and the CSV rows. Three
runs on two days agree.

With several, which child draws a file after which other one depends on timing.
Filament's output depends on draw history, so vectors move and **two runs no
longer reproduce each other**. The size of it is that of drawing the files in
another order, one run each against the base:

| `sample60`, `so400m-patch16-512` | up axis | top-1 | top-3 list | `front_view` | view 1 - cosine, median / max |
|---|---|---|---|---|---|
| three children | 58/60 | 59/60 | 52/60 | 51/60 | 1.5e-03 / 1.8e-02 |
| floor: base, files reversed | 59/60 | 59/60 | 54/60 | 51/60 | 1.7e-03 / 1.5e-02 |

On the 219 hand-labelled meshes (`labels/`) three children move no pick: 185 of the
201 poolable labels are right, as on the base, and 42 models fall under the gate on
each, though not all the same ones. One run each.

Search, on the renderer pilot (28 queries; 279 of its 301 models, as the walk skips
the rest by name today; `balanced`). `embed-cache512` itself scores 0.8801:

| nDCG@20 | as is | unjudged results dropped | top-10 shared with `embed-cache512` |
|---|---|---|---|
| main | 0.8667 | 0.8746 | 9.11 |
| the base branch, files reversed | 0.8664 | 0.8745 | 9.11 |
| three children | 0.8639, 0.8660 | 0.8691, 0.8711 | 9.07, 9.14 |

Two runs of the pool differ by 0.002 between themselves. As is, the second sits
within that of the references; with unjudged results dropped, both sit 0.003 to
0.006 below. Two runs do not settle it, so a loss of a few thousandths is not ruled
out. The vectors give no reason for one: they drift from `embed-cache512` by a median 1 - cosine of
6.7e-04 in the first run, against 9.2e-04 for the reversed base.

## When things go wrong

The real CLI on 16 files with three children, interrupted at the sixth forward:

| | outcome |
|---|---|
| one child SIGKILLed, view forwards running | no error row, 16 finished: the one task it owed had not been started and went to another child |
| one child SIGKILLed, tile forwards running | 1 error row, 15 finished |
| one child SIGSTOPped, `STALL_S` cut to 15 s | 1 error row, 15 finished, 15.4 s to the end of the run |
| Ctrl-C to the process group | no error rows, finished files written, exit in 5.2 s, as with one child |
| Ctrl-C twice | exit in 0.3 s, no error rows, rows and pose cache on disk |

No run hung and no process was left behind. `tests/test_render_pool.py` repeats
these on real processes, with the signal arriving halfway through a message, and
adds the ones a real run cannot stage: every child lost, and children that outlive
SIGKILL.

Three rules make it work. Each child has **its own results queue**: on a shared one
a child killed partway through a message leaves half a frame for the next child's
bytes to complete. Each has **its own stall clock**, which runs only while that
child owes an answer; one clock would let healthy children hide a wedged one. And a
lost child is joined, or given up on, **when it is lost**, so nothing at the end of
the run waits for it.

So a pool also survives what still ends a run with one child: a wedge costs the
file that child was drawing, and the walk goes on. That file fails even when it may
be innocent. Sent on to another child, a mesh that kills would take each in turn.
Everything else it owed does go on.

**Which file it was drawing is not the first one unanswered.** While the parent is
busy, finished answers wait inside the child and die with it. Failing the oldest
one handed the mesh that kills to the next child, and in a test it took all three.
The child now counts the tasks it takes in shared memory, which outlives a SIGKILL.

## Memory

The 24 heaviest STLs of a 602-model local copy of the collection, 75 to 221 MB on
disk, `so400m-patch16-512`, one run each on a machine with 46 GiB. Peaks, in GiB:

| children | window | children's PSS | iGPU GTT above idle | both at once | available, before and least | swap taken |
|---|---|---|---|---|---|---|
| 1 | 6 | 4.3 | 3.4 | 7.3 | 26.5, 18.2 | 1.2 |
| 2 | 6 | 6.1 | 3.8 | 9.8 | 23.8, 11.1 | 1.2 |
| 3 | 7 | 7.7 | 4.8 | 11.9 | 20.2, 10.2 | 3.0 |

The parent comes on top: 5.5 to 7.4 GiB while SigLIP's weights load, 1.3 to 3.0 for
most of the run. PSS does not count what was swapped out. An earlier run with
windows of 8 and 10 peaked higher, at 6.5 and 8.6 GiB of PSS and 4.6 and 5.4 of
GTT. The full collection has files up to 404 MiB, so a full run can go higher.

GTT is system memory, so one budget covers both. The run warns at start when
`--render-children` times 6 GiB (`render_pool.CHILD_GB`) is more than what is
available. It does not refuse, because only the heaviest files get there. Six
leaves some room over the 4.9 GiB each of two children came to, and is not a limit:
a child on its own reached 7.3.
