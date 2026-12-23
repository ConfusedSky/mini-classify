# Seven indexing changes together

*2026-12-23. `lib120` (110 models indexed) and `library` (571 indexed), both on
the internal NVMe, cold scratch caches, arbiter off, `balanced` power profile,
8 views at 512 px and 20 degrees. "main" is 9f63610, timed in the same jobs
unless a row says otherwise. Timings come from the branch before its last guards and comments;
16-file vectors were byte-identical across those.*

Merged, the seven changes index `lib120` at 0.24–0.25 s a model against main's
1.53–1.58, a whole run without `--compile`: **6.2–6.6x**. That is with
`+p16-384-k352-h1`. With `+p16-384-h1` it is 4.7–4.9x.

| `lib120`, s/model, two rounds | main | `+p16-384-h1` | `+p16-384-k352-h1` |
|---|---|---|---|
| no `--compile`, whole run | 1.53, 1.58 | 0.328, 0.323 | 0.249, 0.239 |
| `--compile`, whole run | 1.58, 1.54 | 0.358, 0.350 | 0.347, 0.337 |
| `--compile`, warm-up left out | 1.52, 1.49 | 0.33, 0.32 | 0.25, 0.24 |

**A short `--compile` run gains less, 4.6x here**, because the compile costs
about 11 s a run with `k352`, 3 s with `h1` and 6 s on main. After warm-up it
gains the stack nothing. It is still the right flag for embed-cache512: it is
in the cache key, and dropping it would embed that library again.

Over `library`, `k352` under `--compile` took 0.276 s a model for the whole
run. Main was not timed there. The last hundred files ran 14% slower than the
first hundred although they are smaller, which is probably heat.

## Quality

| | main | `h1` | `k352` |
|---|---|---|---|
| up axis right, 201 poolable labels | 185 | 190 | 190 |
| wrong picks above the gate | 4 | 7 | 6 |
| pilot nDCG@20, unjudged as 0 | 0.8667 | 0.8579 | 0.8557 |
| pilot nDCG@20, unjudged dropped | 0.8746 | 0.8731 | 0.8674 |
| `lib120` up picks that move | 0 | 23 of 110 | 23 of 110 |
| `lib120` top category unchanged | 110 | 99 of 110 | 96 of 110 |

The search rows are the [renderer pilot](2026-08-29-what-a-vlm-sees-and-the-renderer-pilot.md):
12 queries over the 279 of its 301 models the walk still admits, scored against
relevance (0, 1, 2) that a vision model gave each query and model pair in
August. **No person has judged these results**, no new pairs were judged for
this stack, and unjudged results in the top 20 rise from 8 to 14, which is why
both rows are there. The drop of 0.007 to 0.011 has no interval computed, and
twelve queries cannot separate it from noise or show it is nothing.

A copy of embed-cache512 reads as fully cached under every one of the names, and
its index matrix is identical.

## Where the changes met

- Every upload to the 4060 goes through `embedder.to_device`; a plain blocking
  copy anywhere cancels `driver.AHEAD`.
- `VisionTower.pooled` needs its longest view's patch count on the host, which
  waits for the forward already queued. It reads it on a side stream.
- A second look at a pose has to start from `land` in `src/driver.py`, when the first
  forward's answer is back.
