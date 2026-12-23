# Preprocessing by lookup table: 1.07×, and no vector moves

*2026-12-22. `google/siglip2-so400m-patch16-512`, 8 views at 512 px, arbiter
off, a fresh scratch cache per run, STLs on the local NVMe, `performance`
profile, nothing else on either GPU. Base is main at 9f63610.*

The renders are already at the tower's native size, so the SigLIP processor
has nothing to resize. What is left maps each byte on its own, in numpy, on
the CPU. `embedder.Preprocessor` runs the
processor once at startup over an image holding every byte value, keeps the
answers as a 256-entry table, and does the rest on the 4060: uint8 over the
bus, one lookup.

## Speed

End to end, `classify_stls.py`, seconds per model after the first 8:

| sample | runs per arm | main | table | gain |
|---|---|---|---|---|
| `sample60` (60 files) | 2, interleaved | 1.387, 1.383 | 1.296, 1.284 | **1.07×** |
| `lib120` (110 files after the part filter) | 1 | 1.438 | 1.359 | 1.06× |

Parent stages on `sample60`, ms/model, mean of the two runs: `pose-embed` 681
to 611, `embed` 51 to 10, `cache-save` 394 to 401.

Preprocessing alone, 12 tiles plus 8 views, `Embedder` in isolation, median of
35: 121 to 5 ms. Tiles plus views through the forward in that same loop went
from 1,112 to 1,073 ms, so the isolated 116 ms overstates what a forward gets
back. The end-to-end row is the number to quote. Peak 4060 memory is unchanged
(2,548 and 2,547 MB).

## Nothing moves

The tensor handed to the model has the processor's values, dtype and strides.
Strides count: a bare `permute` leaves the channels-last layout, the patch
convolution takes another path, and equal pixels embed differently on 90 of 90
eager calls (max difference 7.3e-04).

| check | byte-identical |
|---|---|
| eager, main's checkout against this one, 40 tile calls (10 distinct sets) and 40 view calls | 80 of 80 calls |
| `--compile`, one process, table against processor, 10 tile and 80 view calls | 90 of 90 calls |
| the pipeline itself, `lib120`, stored vectors and pose entries | 110 of 110 files |

So `EMBED_CACHE_VERSION` and `POSE_CACHE_VERSION` stay where they are.

## Two controls that looked like failures

**`--compile` does not reproduce itself across processes.** Main against main
in two processes matched on 0 of 80 calls: max difference 7.3e-04, median
1-cos 3.5e-07. Main against this branch sits at the same level. Inside one
process the compiled forward is exact, which is why that check runs there. An
index built with the flag over several runs mixes such builds.

**On `sample60` the two arms stored different vectors for 11 consecutive
files**, max 1-cos 4.4e-03, while each arm's two CSVs agreed exactly. That
reads like an effect of the change and is not one. The render child draws
tiles and views in whatever order the parent asks, and Filament's pixels
depend on what was drawn before. Tracing every embed call's pixels and vectors
in both arms:

| pair | calls, same pixels and same vectors | calls, both differ | one differs without the other |
|---|---|---|---|
| main against this branch | 98 | 22 | 0 |
| main against main | 74 | 46 | 0 |

In both pairs the draw order first diverges at the same call, where file 24's
views and file 25's tiles swap, and the pixels first differ right there. **Any
change to the parent's speed can do this**, so a difference between two arms
of an end-to-end run is not evidence against a change until the pixels are
compared too.

## Limits

Images at another size or dtype, and processors that are not one function of
one byte (per-channel means, a crop, extra outputs), go through the processor
as before. Not run on the full library.
