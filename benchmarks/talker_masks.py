"""Time CUDA talker mask setup without loading weights. Run on each revision."""

import argparse
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import torch
from qwen_tts.core.models.configuration_qwen3_tts import Qwen3TTSTalkerConfig

from faster_qwen3_tts.talker_graph import TalkerGraph


def measure(max_len):
    config = Qwen3TTSTalkerConfig()
    graph = TalkerGraph(SimpleNamespace(config=config), config, max_seq_len=max_len)
    prompt = torch.ones(1, min(16, max_len), dtype=torch.long, device="cuda")
    torch.cuda.synchronize()
    initial_bytes = torch.cuda.memory_allocated()
    start = perf_counter()
    graph._build_attention_masks()  # Same call as CUDA graph capture.
    torch.cuda.synchronize()
    captured = perf_counter()
    graph.set_generation_state(prompt, None)
    torch.cuda.synchronize()
    finished = perf_counter()
    return (
        1000 * (captured - start),
        1000 * (finished - captured),
        (torch.cuda.memory_allocated() - initial_bytes) / 1024,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--runs", type=int, default=7)
    args = parser.parse_args()
    if args.max_seq_len < 1 or args.runs < 1:
        parser.error("max-seq-len and runs must be positive")
    measure(args.max_seq_len)
    samples = [measure(args.max_seq_len) for _ in range(args.runs)]
    capture_ms, first_request_ms, live_kib = map(median, zip(*samples))
    print(f"{torch.cuda.get_device_name()} | {args.max_seq_len} positions | {args.runs} runs")
    print(f"Capture mask setup: {capture_ms:.3f} ms")
    print(f"First unpadded request mask setup: {first_request_ms:.3f} ms")
    print(f"Live mask allocations: {live_kib:.1f} KiB")
