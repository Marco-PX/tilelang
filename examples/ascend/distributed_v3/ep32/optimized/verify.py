"""Recompute latency statistics from the slowest rank in every EP32 sample."""

import json
import re
import statistics
import sys
from pathlib import Path


def verify(folder):
    rows = {}
    for node in range(4):
        log = (folder / f"host{node}.txt").read_text()
        ranks = list(range(8 * node, 8 * (node + 1)))
        assert "Traceback" not in log and "[ERROR]" not in log
        assert sorted(map(int, re.findall(r"PASS rank=(\d+)", log))) == ranks
        for op in ("DEEP", "MOE"):
            for epoch in range(1, 6):
                entries = re.findall(rf"{op} rank=(\d+) epoch={epoch} rows=(\d+) exact", log)
                assert sorted(int(r) for r, _ in entries) == ranks
                if epoch == 4:
                    assert all(int(n) == (768 if int(r) % 2 == 0 else 0) for r, n in entries)
                key = (op, epoch)
                rows[key] = rows.get(key, 0) + sum(int(n) for _, n in entries)
    assert list(rows.values()) == [32 * 64 * 6] * 10
    results = {}
    log = (folder / "host0.txt").read_text()
    for entry in re.findall(r"BENCH (\{[^}]+\})", log):
        data = json.loads(entry)
        samples = data["max_rank_us"]
        if "slowest_rank" in data:
            lows = data["min_rank_us"]
            ranks = data["slowest_rank"]
            assert len(samples) == len(lows) == len(ranks)
            assert all(0 < lo <= hi and 0 <= r < 32 for lo, hi, r in zip(lows, samples, ranks))
            if "max_submit_us" in data:
                assert len(data["max_submit_us"]) == len(data["slowest_submit_rank"]) == len(samples)
                assert min(data["max_submit_us"]) > 0
            if data["arm"] in ("sparse", "compact"):
                peak = samples.index(max(samples))
                print(f"peak group {peak} range {lows[peak]:.2f}..{samples[peak]:.2f} us, rank {ranks[peak]}")
        median = statistics.median(samples)
        p95 = statistics.quantiles(samples, n=100, method="inclusive")[94]
        assert abs(median - data["median_us"]) < 0.01 and abs(p95 - data["p95_us"]) < 0.01
        assert (data["op"], data["arm"]) not in results
        assert data["warmup"] > 0 and data["repeat"] > 0 and min(samples) > 0
        results[data["op"], data["arm"]] = median
        print(data["op"], data["arm"], len(samples), round(median, 2), round(p95, 2))
    for op, arm in [("dispatch", "sparse"), ("combine", "sparse"), ("megamoe", "compact")]:
        print(op, round(results[op, "original"] / results[op, arm], 2), "x")
    for op in ("dispatch", "combine"):
        print(op, "vs dense", round(results[op, "dense"] / results[op, "sparse"], 2), "x")
    assert len(results) == 9
    assert results["megamoe", "native"] > 0


if __name__ == "__main__":
    for name in sys.argv[1:] or ["run23", "run24", "run25"]:
        verify(Path(__file__).parent / name)
