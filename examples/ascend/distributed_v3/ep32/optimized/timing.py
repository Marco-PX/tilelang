"""Measure complete stream intervals including waits and host-induced launch gaps."""

import json
import os
import time

import numpy as np
import torch
import torch.distributed as dist

from mapped import sync


def compare(name, **arms):
    warmup = int(os.getenv("WARMUP", "3"))
    samples = int(os.getenv("SAMPLES", "12"))
    repeat = int(os.getenv("REPEAT", "8"))
    assert min(warmup, samples, repeat) > 0
    start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
    records = {label: [] for label in arms}
    submission = {label: [] for label in arms}
    labels = list(arms)
    for i in range(warmup + samples):
        pivot = i % len(labels)
        for label in labels[pivot:] + labels[:pivot]:
            fn = arms[label]
            sync()
            before = time.perf_counter_ns()
            start.record()
            for _ in range(repeat):
                fn()
            end.record()
            elapsed_us = (time.perf_counter_ns() - before) / (1000 * repeat)
            end.synchronize()
            if i >= warmup:
                submission[label].append(elapsed_us)
                records[label].append(1000 * start.elapsed_time(end) / repeat)
    times = torch.tensor([*records.values(), *submission.values()], dtype=torch.float32, device="npu")
    gathered = torch.empty(
        (dist.get_world_size() * 2 * len(labels), samples), dtype=times.dtype, device="npu"
    )
    dist.all_gather_into_tensor(gathered, times)
    if dist.get_rank() == 0:
        values_by_rank = gathered.cpu().numpy().reshape(dist.get_world_size(), 2, len(labels), samples)
        per_rank, host = values_by_rank[:, 0], values_by_rank[:, 1]
        for i, label in enumerate(labels):
            values = per_rank[:, i].max(axis=0)
            assert np.isfinite(values).all() and values.min() > 0
            print(
                "BENCH "
                + json.dumps(
                    {
                        "op": name,
                        "arm": label,
                        "warmup": warmup,
                        "repeat": repeat,
                        "median_us": float(np.median(values)),
                        "p95_us": float(np.percentile(values, 95)),
                        "max_rank_us": values.tolist(),
                        "min_rank_us": per_rank[:, i].min(axis=0).tolist(),
                        "max_submit_us": host[:, i].max(axis=0).tolist(),
                        "slowest_submit_rank": host[:, i].argmax(axis=0).tolist(),
                        "slowest_rank": per_rank[:, i].argmax(axis=0).tolist(),
                    }
                ),
                flush=True,
            )
    sync()
    return (warmup + samples) * repeat
