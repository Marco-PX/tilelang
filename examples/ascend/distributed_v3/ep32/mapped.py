"""EP32 exchange using the mapped UB_MEM path. All participants fence between phases."""

import tilelang
import tilelang.ascend.language as T
import torch
import torch.distributed as dist
from ep2_decode import JIT, _fence

WORLD, N, H, K, LOCAL = 32, 64, 5120, 6, 12
STRIDE = 344064
CHUNK = N * H * 2
SIZE = WORLD * CHUNK


def sync():
    torch.npu.synchronize()
    dist.barrier()
    torch.npu.synchronize()


def allocate(size):
    import deep_gemm

    group = dist.group.WORLD
    rank = group.rank()
    comm = group._get_backend(torch.device("npu")).get_hccl_comm_name(rank)
    owner = deep_gemm._C.SymmBuffer(rank, WORLD, comm, size)
    buf = owner.buffer.view(torch.uint8).flatten()[:size]
    ptrs = list(map(int, owner.buffer_ptrs))
    assert len(set(ptrs)) == WORLD and ptrs[rank] == buf.data_ptr()
    assert all(p > 0 and p % 32 == 0 for p in ptrs)
    offsets = torch.tensor([p - ptrs[rank] for p in ptrs], dtype=torch.int64).npu()
    return owner, buf, offsets


@tilelang.jit(**JIT)
def exchange(combine: bool):
    width = CHUNK if combine else STRIDE
    start_factor = width if combine else 0

    @T.prim_func
    def pull(
        buf: T.Tensor((SIZE,), "uint8"),
        off: T.Tensor((32,), "int64"),
        rx: T.Tensor((32, width), "uint8"),
        rank: T.int32,
    ):
        with T.Kernel(32) as peer:
            offsets = T.alloc_shared((32,), "int64")
            tile = T.alloc_shared((16384,), "uint8")
            T.copy(off, offsets)
            _fence("MTE2_S")
            for i in T.serial(width // 16384):
                at = rank * start_factor + i * 16384
                T.copy(T.remote(buf[at : at + 16384], peer=peer, peer_offsets=offsets), tile)
                _fence("MTE2_MTE3")
                T.copy(tile, rx[peer, i * 16384 : i * 16384 + 16384])
                _fence("MTE3_MTE2")

    return pull
