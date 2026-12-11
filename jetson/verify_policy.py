#!/usr/bin/env python3
"""Check a BPX PROOF TorchScript policy offline with the Jetson CPU runtime."""

import argparse
import json
import math
import platform
import statistics
import sys
import time
from pathlib import Path

import torch


DEFAULT_POLICY = Path(__file__).resolve().parents[1] / "outputs" / "policy.ts"
PROP_SHAPE = (450,)
DEPTH_SHAPE = (2, 23, 44)
OUTPUT_SPECS = (
    ("actions", (1, 12), torch.float32),
    ("hidden", (1, 1, 32), torch.float32),
    ("gate", (1, 1), torch.float32),
    ("gate_valid", (1, 1), torch.float32),
    ("gate_open", (1, 1), torch.bool),
)


def initial_state():
    return tuple(torch.zeros(shape, dtype=dtype) for _, shape, dtype in OUTPUT_SPECS[1:])


def load_inputs(fixture):
    if fixture is None:
        generator = torch.Generator().manual_seed(42)
        prop = torch.randn((24, *PROP_SHAPE), generator=generator) * 0.1
        depth = torch.rand((24, *DEPTH_SHAPE), generator=generator)
        depth[2::4] = 0
        depth[3::4] = 1
    else:
        import numpy as np

        with np.load(fixture, allow_pickle=False) as data:
            depth = torch.from_numpy(data["depth"])
            prop = torch.from_numpy(data["prop"]) if "prop" in data else torch.zeros((len(depth), *PROP_SHAPE))

    for tensor, shape, name in ((prop, PROP_SHAPE, "prop"), (depth, DEPTH_SHAPE, "depth")):
        if tensor.ndim != len(shape) + 1 or tuple(tensor.shape[1:]) != shape or tensor.shape[0] < 1:
            raise ValueError(f"Expected {name} shape (frames, {', '.join(map(str, shape))}), got {tuple(tensor.shape)}.")
        if tensor.dtype != torch.float32 or not torch.isfinite(tensor).all().item():
            raise ValueError(f"Expected finite float32 values in {name}, got {tensor.dtype}.")
    if prop.shape[0] != depth.shape[0]:
        raise ValueError("prop and depth fixtures must contain the same number of frames.")
    if depth.min().item() < 0 or depth.max().item() > 1:
        raise ValueError("Expected normalized depth pixels in [0, 1].")
    return prop.contiguous(), depth.contiguous()


def validate_outputs(outputs):
    if not isinstance(outputs, tuple) or len(outputs) != len(OUTPUT_SPECS):
        raise ValueError("Expected a tuple of five policy outputs.")
    for value, (name, shape, dtype) in zip(outputs, OUTPUT_SPECS):
        if not isinstance(value, torch.Tensor):
            raise ValueError(f"Expected a tensor for {name}.")
        if value.shape != shape or value.dtype != dtype or value.device.type != "cpu":
            raise ValueError(f"Unexpected {name} output. Got {tuple(value.shape)}, {value.dtype}, {value.device}.")
        if dtype != torch.bool and not torch.isfinite(value).all().item():
            raise ValueError(f"Non-finite values in {name}.")
    if not torch.equal(outputs[2], outputs[4].to(torch.float32)):
        raise ValueError("Policy gate and hysteresis bit disagree.")


def input_at(prop, depth, index):
    frame = index % len(depth)
    return prop[frame : frame + 1], depth[frame : frame + 1]


def replay(policy, prop, depth):
    outputs_by_step = []
    state = initial_state()
    hidden_changed = False
    for index in range(24):
        outputs = policy(*input_at(prop, depth, index), *state)
        validate_outputs(outputs)
        hidden_changed |= not torch.equal(outputs[1], state[0])
        state = outputs[1:]
        outputs_by_step.append(tuple(value.clone() for value in outputs))
    if not hidden_changed:
        raise ValueError("The recurrent state stayed unchanged over 24 recurrent steps.")
    return outputs_by_step


def verify_reset(policy, prop, depth):
    first = replay(policy, prop, depth)
    after_reset = replay(policy, prop, depth)
    for index, (first_step, reset_step) in enumerate(zip(first, after_reset)):
        if any(not torch.equal(a, b) for a, b in zip(first_step, reset_step)):
            raise ValueError(f"Recurrent reset did not reproduce the outputs at step {index}.")


def benchmark(policy, prop, depth, warmup, samples):
    state = initial_state()
    for index in range(warmup):
        state = policy(*input_at(prop, depth, index), *state)[1:]

    durations_ms = []
    for index in range(warmup, warmup + samples):
        inputs = (*input_at(prop, depth, index), *state)
        started = time.perf_counter_ns()
        outputs = policy(*inputs)
        elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000
        validate_outputs(outputs)
        durations_ms.append(elapsed_ms)
        state = outputs[1:]
    return sorted(durations_ms)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY, help="Path to the TorchScript policy.")
    parser.add_argument(
        "--fixture", type=Path, help="Optional NPZ with normalized float32 depth [T,2,23,44] and optional prop [T,450]."
    )
    parser.add_argument("--warmup", type=int, default=100, help="Unmeasured calls before timing.")
    parser.add_argument("--samples", type=int, default=1000, help="Number of recurrent calls to time.")
    parser.add_argument("--budget-ms", type=float, default=20.0, help="Fail if any measured call exceeds this budget.")
    parser.add_argument("--output", type=Path, help="Also write the report as JSON to this path.")
    args = parser.parse_args()
    if args.warmup < 0 or args.samples < 1 or not math.isfinite(args.budget_ms) or args.budget_ms <= 0:
        parser.error("warmup must be nonnegative and samples and budget-ms must be positive")
    if args.output is not None and args.output.resolve() in {
        args.policy.resolve(), args.fixture.resolve() if args.fixture is not None else None
    }:
        parser.error("output must be different from the policy and fixture paths")

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    try:
        prop, depth = load_inputs(args.fixture)
        policy = torch.jit.load(str(args.policy), map_location="cpu").eval()
        with torch.inference_mode():
            verify_reset(policy, prop, depth)
            durations_ms = benchmark(policy, prop, depth, args.warmup, args.samples)
    except (KeyError, OSError, RuntimeError, ValueError) as error:
        print(f"Policy validation failed. {error}", file=sys.stderr)
        return 2

    overruns = sum(duration > args.budget_ms for duration in durations_ms)
    report = {
        "policy": str(args.policy.resolve()),
        "fixture": str(args.fixture.resolve()) if args.fixture is not None else None,
        "input_frames": len(depth),
        "torch_version": str(torch.__version__),
        "architecture": platform.machine(),
        "cpu_threads": torch.get_num_threads(),
        "recurrent_reset_steps": 24,
        "warmup": args.warmup,
        "samples": args.samples,
        "budget_ms": args.budget_ms,
        "latency_ms": {
            "p50": statistics.median(durations_ms),
            "p95": durations_ms[math.ceil(0.95 * args.samples) - 1],
            "p99": durations_ms[math.ceil(0.99 * args.samples) - 1],
            "max": durations_ms[-1],
        },
        "overruns": overruns,
        "passed": overruns == 0,
    }
    report_json = json.dumps(report, indent=2)
    print(report_json)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report_json + "\n")
    return int(overruns != 0)


if __name__ == "__main__":
    sys.exit(main())
