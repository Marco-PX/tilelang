import os
import sys

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

local_rank = int(os.environ["LOCAL_RANK"])
if os.getenv("EP32_CPU_STARTS"):
    starts = [int(x) for x in os.environ["EP32_CPU_STARTS"].split(",")]
    if len(starts) != 8:
        raise ValueError("Expected eight CPU start indices")
    start = starts[local_rank]
    cpus = set(range(start, start + 12)) & os.sched_getaffinity(0)
    if cpus:
        os.sched_setaffinity(0, cpus)
    print(f"CPU rank={os.environ['RANK']} mask={sorted(os.sched_getaffinity(0))}", flush=True)
torch.npu.set_device(local_rank)
if not set(sys.argv[1:]) or set(sys.argv[1:]) - {"deep", "moe"}:
    raise ValueError("Expected deep and/or moe")
dist.init_process_group("hccl")
assert dist.get_world_size() == 32
dist.barrier()
if "deep" in sys.argv:
    import deepep

    deepep.check(perf=os.getenv("EP32_PERF") == "1")
if "moe" in sys.argv:
    import megamoe

    megamoe.check(perf=os.getenv("EP32_PERF") == "1")
dist.barrier()
print(f"PASS rank={dist.get_rank()}", flush=True)
dist.destroy_process_group()
