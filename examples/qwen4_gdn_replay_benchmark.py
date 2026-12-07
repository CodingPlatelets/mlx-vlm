"""Time 30 Qwen4 GDN layers in isolation on Apple Silicon.

Run from the repository root with:
    PYTHONPATH=. python examples/qwen4_gdn_replay_benchmark.py
"""

import argparse
import json
import platform
from statistics import mean, median
from time import perf_counter_ns

import mlx.core as mx

from mlx_vlm.models.qwen3_5.gated_delta import gated_delta_update_prepared

LAYERS = 30
TOKENS = 4
KEY_HEADS, VALUE_HEADS = 16, 32
KEY_DIM, VALUE_DIM = 128, 128
RETAINED = (1, 3, 2, 4)
STATE_BYTES = VALUE_HEADS * VALUE_DIM * KEY_DIM * 4
RECORD_BYTES = 2 * KEY_HEADS * KEY_DIM + 4 * VALUE_HEADS * (VALUE_DIM + 2)


def make_inputs():
    key_shape = (1, TOKENS, KEY_HEADS, KEY_DIM)
    value_shape = (1, TOKENS, VALUE_HEADS, VALUE_DIM)
    gate_shape = value_shape[:-1]
    state_shape = (1, VALUE_HEADS, VALUE_DIM, KEY_DIM)
    initial = []
    inputs = []
    for _ in range(LAYERS):
        k = mx.random.normal(key_shape)
        k = k * mx.rsqrt(mx.sum(mx.square(k), axis=-1, keepdims=True))
        inputs.append(
            (
                (mx.random.normal(key_shape) * KEY_DIM**-0.5).astype(mx.bfloat16),
                k.astype(mx.bfloat16),
                mx.random.normal(value_shape).astype(mx.bfloat16),
                mx.random.uniform(0.90, 1.0, gate_shape).astype(mx.bfloat16),
                mx.random.uniform(0.70, 1.0, gate_shape).astype(mx.bfloat16),
            )
        )
        initial.append(mx.random.normal(state_shape) * 0.05)
    mx.eval(initial, inputs)
    return initial, inputs


def legacy_round(states, inputs, retained):
    outputs = []
    for layer, (state, data) in enumerate(zip(states, inputs)):
        y, final, history = gated_delta_update_prepared(
            *data, state=state, state_steps=TOKENS - 1
        )
        states[layer] = final if retained == TOKENS else history[:, retained - 1]
        outputs.append(y)
    # The custom Metal primitive fills all its outputs when y is evaluated.
    mx.eval(outputs)


def replay_round(states, inputs, retained):
    outputs = []
    for state, data in zip(states, inputs):
        outputs.append(state.verify(*data))
        state.commit((retained,))
    mx.eval(outputs)


def run_batch(mode, initial, inputs, *, rounds, warmup, window):
    if mode == "replay":
        from mlx_vlm.models.qwen4_exp.gdn_replay import GDNReplay

        states = [GDNReplay(checkpoint, window=window) for checkpoint in initial]
        step = replay_round
    else:
        states = list(initial)
        step = legacy_round
    samples = []
    h = 0
    for i in range(-warmup, rounds):
        retained = RETAINED[i % len(RETAINED)]
        if mode == "replay" and states[0].lengths[0] != h:
            raise RuntimeError("benchmark and replay flush schedules diverged")
        flush = h + TOKENS > window
        cached = h
        if flush:
            h = 0
        start = perf_counter_ns()
        step(states, inputs, retained)
        elapsed = perf_counter_ns() - start
        if i >= 0:
            samples.append((flush, cached, elapsed))
        h += retained
    if mode == "replay":
        states = [state.materialize() for state in states]
        mx.eval(states)
    return samples, states


def describe(samples, mode, peak_gb_s):
    metrics = {}
    for label, group in (
        ("all", samples),
        ("non_flush", [sample for sample in samples if not sample[0]]),
        ("flush", [sample for sample in samples if sample[0]]),
    ):
        if not group:
            continue
        ns = [sample[2] for sample in group]
        state_read = LAYERS * STATE_BYTES
        writes = mean(
            LAYERS * STATE_BYTES * (TOKENS if mode == "legacy" else int(flush))
            for flush, _, _ in group
        )
        record_reads = 0
        new_record_writes = 0
        prefix_writes = 0
        if mode == "replay":
            record_reads = mean(
                LAYERS * RECORD_BYTES * history for _, history, _ in group
            )
            new_record_writes = LAYERS * RECORD_BYTES * TOKENS
            prefix_writes = mean(
                LAYERS * RECORD_BYTES * history * int(not flush)
                for flush, history, _ in group
            )
        cache_bytes = (
            state_read + writes + record_reads + new_record_writes + prefix_writes
        )
        cache_gb_s = cache_bytes / mean(ns)
        metrics[label] = {
            "rounds": len(group),
            "mean_ms": mean(ns) / 1e6,
            "median_ms": median(ns) / 1e6,
            "mean_history_tokens": mean(sample[1] for sample in group),
            "checkpoint_read_bytes": state_read,
            "full_state_write_bytes": writes,
            "replay_record_read_bytes": record_reads,
            "replay_new_record_write_bytes": new_record_writes,
            "replay_prefix_copy_write_bytes": prefix_writes,
            "logical_cache_bytes": cache_bytes,
            "logical_cache_effective_gb_s": cache_gb_s,
            "logical_cache_estimated_mbu_pct": cache_gb_s / peak_gb_s * 100,
        }
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=12)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--window", type=int, default=16)
    parser.add_argument("--peak-gb-s", type=float, default=1200)
    args = parser.parse_args()
    if min(args.rounds, args.trials, args.peak_gb_s) <= 0:
        parser.error("rounds, trials, and peak bandwidth must be positive")
    if args.warmup < 0 or args.window < TOKENS:
        parser.error("warmup must be nonnegative and the window must fit four tokens")
    if not mx.metal.is_available():
        parser.error("this benchmark requires an available Metal device")

    mx.set_default_device(mx.gpu)
    mx.random.seed(261013778)
    initial, inputs = make_inputs()
    modes = ("legacy", "replay")
    samples = {mode: [] for mode in modes}
    final = {}
    for trial in range(args.trials):
        order = modes if trial % 2 == 0 else reversed(modes)
        for mode in order:
            times, final[mode] = run_batch(
                mode,
                initial,
                inputs,
                rounds=args.rounds,
                warmup=args.warmup,
                window=args.window,
            )
            samples[mode].extend(times)
    errors = [
        mx.max(mx.abs(legacy - replay))
        for legacy, replay in zip(final["legacy"], final["replay"])
    ]
    max_state_error = mx.max(mx.stack(errors)).item()
    if not max_state_error <= 5e-3:
        raise RuntimeError(f"materialized state error {max_state_error} exceeds 5e-3")
    results = {
        mode: describe(times, mode, args.peak_gb_s) for mode, times in samples.items()
    }
    print(
        json.dumps(
            {
                "hardware": mx.device_info(),
                "platform": platform.platform(),
                "mlx": mx.__version__,
                "parameters": vars(args),
                "retained_pattern": RETAINED,
                "materialized_max_state_error": max_state_error,
                "latency_speedup": {
                    label: results["legacy"][label]["mean_ms"] / entry["mean_ms"]
                    for label, entry in results["replay"].items()
                },
                **results,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
