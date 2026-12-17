import os

import torch
import torch.distributed as d
import torch_npu  # noqa: F401

torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
d.init_process_group("hccl")
r, w = d.get_rank(), d.get_world_size()
assert w == 32
x = torch.arange(w, dtype=torch.int32, device="npu") + r * w
y = torch.empty_like(x)
d.all_to_all_single(y, x)
assert y.tolist() == [p * w + r for p in range(w)]
d.barrier()
print(f"PASS rank={r} all_to_all", flush=True)
from test_mega_moe import MegaMoECase

case = MegaMoECase(d.group.WORLD, 5120, 2304, 384, 6, 64, 1, with_baseline=False)
case.create_inputs(64)
b = case.buffer
print("mapped", r, len(b.handle.buffer_ptrs), b.buffer.nbytes, flush=True)
d.barrier()
case.run_fused(low_latency=True)
torch.npu.synchronize()
assert torch.isfinite(case.y.float()).all()
print("native", r, flush=True)
d.barrier()
case.destroy()
d.destroy_process_group()
