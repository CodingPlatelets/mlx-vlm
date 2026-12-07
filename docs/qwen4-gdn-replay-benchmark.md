# Qwen4 MTP-3 GDN replay microbenchmark

Qwen4 enables replay for four-token speculative verification on Metal by
default. Set `QWEN4_GDN_REPLAY=0` to select the legacy snapshot path, or set
`QWEN4_GDN_REPLAY_WINDOW` to change the capacity from 16 tokens. The commit
cursor advances by one bonus token plus the accepted drafts, independently
for each batch row. When the next four tokens would exceed the window, the
kernel folds the committed records into B0 before evaluating the next block.

Run the benchmark from the `mlx-vlm` checkout with the Qwen4 MLX environment.

```sh
PYTHONPATH="$PWD" /Users/platelets/code/ai/qwen4/mlx-vlm/.venv/bin/python \
  examples/qwen4_gdn_replay_benchmark.py --rounds 64 --warmup 12 --trials 5
```

The benchmark runs 30 distinct GDN layers on one GPU with `B=1`, `T=4`,
16 key heads, 32 value heads, and key and value dimensions of 128.
It uses BF16 queries, normalized keys, values and gates, and FP32 recurrent
state. Each mode starts from the same seeded inputs and checkpoint states.
Each trial repeats retained lengths `1, 3, 2, 4` and classifies rounds by the
replay flush condition `h + 4 > 16`. The legacy path uses the same round
labels for comparison and emits a final state and three intermediate states.

Timing covers the 30 verify calls, their cache commits, and synchronization
of their results. Input construction and final checkpoint materialization
happen outside the measured interval. Trials alternate which path runs first.
This workload isolates recurrent verification from the rest of model decode.

## M5 Ultra measurements

Apple M5 Ultra (`applegpu_g17d`), macOS 27.2.1, MLX 0.32.5. Each path had
320 measured rounds across five trials, including 55 rounds that met the replay
flush condition. The benchmark's final materialized FP32 state differed from the
legacy state by at most `8.35e-7` across all 30 layers.

| Rounds | Legacy mean (ms) | Replay mean (ms) | Mean speedup | Legacy median (ms) | Replay median (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 0.857 | 0.534 | 1.61× | 0.710 | 0.480 |
| Non-flush | 0.857 | 0.495 | 1.73× | 0.710 | 0.468 |
| Flush | 0.858 | 0.723 | 1.19× | 0.719 | 0.646 |

## Cache traffic accounting

Each full checkpoint is 2 MiB per layer, or 60 MiB across 30 layers. Legacy
verification reads one checkpoint and writes four full states for every
layer. The replay kernel reads one checkpoint per layer and writes a full
checkpoint on flush rounds. A replay record holds BF16 `k`, FP32 `u`, FP32 `g`,
and FP32 `beta`, totaling 20,736 bytes per token. Four records total 81 KiB per
layer, or 2,488,320 bytes across 30 layers. Replay reads the committed records
for the round before verifying the new four tokens. On non-flush rounds the
same kernel copies the committed prefix into the newly allocated B1 buffer
to preserve the previous MLX array for lazy evaluation. Cache commits move
the cursor and require no copy. At the default window size, a packed B1 array
holds up to 16 records or 324 KiB per layer.

Effective bandwidth divides the unique logical cache input and output bytes
by synchronized wall-clock time. Estimated memory bandwidth utilization
(MBU) divides that rate by the project's 1,200 GB/s peak bandwidth. The byte
model covers recurrent cache traffic and excludes queries, incoming verify
inputs, output activations, repeated on-chip loads, and allocation effects.
Actual external memory bandwidth requires hardware counters.

| Path and rounds | Full-state reads (MB/step) | Full-state writes (MB/step) | B1 reads (MB/step) | B1 new writes (MB/step) | B1 prefix copies (MB/step) | Total (MB/step) | Effective GB/s | Estimated MBU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Legacy, all | 62.915 | 251.658 | 0 | 0 | 0 | 314.573 | 367.1 | 30.59% |
| Replay, all | 62.915 | 10.813 | 5.074 | 2.488 | 3.460 | 84.750 | 158.8 | 13.23% |
| Replay, non-flush | 62.915 | 0 | 4.178 | 2.488 | 4.178 | 73.760 | 149.1 | 12.43% |
| Replay, flush | 62.915 | 62.915 | 9.388 | 2.488 | 0 | 137.705 | 190.6 | 15.88% |

Replay reduced mean verification latency by 37.7% and modeled recurrent cache
traffic by 73.1%. Non-flush rounds wrote 37.7× fewer cache bytes, including the
B1 prefix copies. The logical bandwidth estimate fell as bytes decreased faster
than latency. At the same 314.573 MB of legacy work per round, verification
throughput improved from 367.1 to 589.3 legacy-equivalent GB/s.
