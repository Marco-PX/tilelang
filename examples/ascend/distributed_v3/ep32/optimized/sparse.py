"""Stream-ordered EP32 pull kernels for the mapped UB_MEM transport."""

import ep8_routes as routes
import tilelang
import tilelang.ascend.language as T
import torch
from ep2_decode import JIT, _combine_sum, _fence

from mapped import SIZE, STRIDE, WORLD, H, N, allocate

# Use distinct rings for dispatch and combine so they can run at different rates.
# Each bank carries its own 32 cache lines of peer progress.
FLAGS = 4096
ROWS = routes.ROWS


@tilelang.jit(**JIT)
def publish():
    data = SIZE

    @T.prim_func
    def ready(
        buf: T.Tensor((data + FLAGS,), "uint8"),
        off: T.Tensor((32,), "int64"),
        rank: T.int32,
        epoch: T.int64,
    ):
        with T.Kernel(32) as peer:
            offsets = T.alloc_shared((32,), "int64")
            signals = T.Buffer((256,), "uint64", data=buf.data, elem_offset=data // 8)
            T.copy(off, offsets)
            _fence("MTE2_S")
            if peer != rank:
                T.atomic_store(
                    T.remote(buf[data + rank * 64 : data + rank * 64 + 8], peer=peer, peer_offsets=offsets),
                    epoch,
                    memory_order="release",
                )
                T.wait_until(signals[peer * 8], epoch, cond="eq")

    return ready


@tilelang.jit(**JIT)
def expand():
    @T.prim_func
    def dispatch_rows(
        buf: T.Tensor((STRIDE + FLAGS,), "uint8"),
        off: T.Tensor((32,), "int64"),
        histogram: T.Tensor((512,), "int32"),
        rank: T.int32,
        epoch: T.int64,
        slots: T.Tensor((2048, 6), "int32"),
        psum: T.Tensor((12,), "int32"),
        stats: T.Tensor((12,), "int32"),
        weights: T.Tensor((ROWS,), "float32"),
        out: T.Tensor((ROWS, H), "uint8"),
        scales: T.Tensor((80, ROWS), "int16"),
    ):
        with T.Kernel(32) as bx:
            offsets = T.alloc_shared((32,), "int64")
            signals = T.Buffer((256,), "uint64", data=buf.data, elem_offset=STRIDE // 8)
            T.copy(off, offsets)
            _fence("MTE2_S")
            if bx != rank:
                T.atomic_store(
                    T.remote(buf[STRIDE + rank * 64 : STRIDE + rank * 64 + 8], peer=bx, peer_offsets=offsets),
                    epoch,
                    memory_order="release",
                )
                T.wait_until(signals[bx * 8], epoch, cond="eq")
            # Scales and routing metadata are adjacent in the packed input.
            meta = T.alloc_shared((16384,), "uint8")
            T.copy(T.remote(buf[327680:344064], peer=bx, peer_offsets=offsets), meta)
            # Each source owns 384 candidate routes. Share only the histogram.
            ids = T.view(meta, (2048,), "int64")
            counts = T.alloc_shared((16,), "int32")
            local = T.alloc_shared((384,), "int32")
            for e in T.unroll(16):
                counts[e] = 0
            _fence("S_V")
            _fence("MTE2_V")
            with T.SimtVF(threads=384):
                j = T.get_thread_binding(0)
                e = T.int32(ids[1280 + j]) - rank * 12
                if e >= 0 and e < 12:
                    pos = T.alloc_var("int32", T.atomic_add(counts[e], 1, return_prev=True))
                    local[j] = e * 512 + pos
                else:
                    local[j] = -1
            _fence("V_MTE3")
            arrivals = T.Buffer((1,), "uint32", data=buf.data, elem_offset=(STRIDE + 2048) // 4)
            T.copy(counts, histogram[bx * 16 : bx * 16 + 16])
            _fence("MTE3_S")
            T.atomic_add(arrivals[0], 1, memory_order="release")
            T.wait_until(arrivals[0], ((epoch + 1) // 2) * 32)
            sf = T.view(meta, (8192,), "int16")
            scratch = T.alloc_shared((32 * H,), "uint8")
            probs = T.view(meta, (4096,), "float32")
            hist = T.alloc_shared((512,), "int32")
            base = T.alloc_shared((16,), "int32")
            total = T.alloc_shared((16,), "int32")
            work = T.alloc_shared((385,), "int32")
            T.copy(histogram, hist)
            work[384] = 0
            _fence("S_V")
            _fence("MTE2_V")
            with T.SimtVF(threads=32):
                e = T.get_thread_binding(0)
                if e < 12:
                    before = T.alloc_var("int32", 0)
                    size = T.alloc_var("int32", 0)
                    for p in T.unroll(32):
                        n = hist[p * 16 + e]
                        size += n
                        if p < bx:
                            before += n
                    base[e] = before
                    total[e] = size
            T.ascend_pipe_barrier("PIPE_V")
            with T.SimtVF(threads=32):
                e = T.get_thread_binding(0)
                if e < 12:
                    start = T.alloc_var("int32", 0)
                    for k in T.unroll(12):
                        if k < e:
                            start += ((total[k] + 255) // 256) * 256
                    base[e] = base[e] + start
                    if bx == 0:
                        psum[e] = start + total[e]
                        stats[e] = stats[e] + total[e]
            T.ascend_pipe_barrier("PIPE_V")
            with T.SimtVF(threads=384):
                j = T.get_thread_binding(0)
                t = bx * 64 + j // 6
                code = local[j]
                if code >= 0:
                    row = code % 512 + base[code // 512]
                    slots[t, j % 6] = row
                    weights[row] = probs[3328 + j]
                    pos = T.alloc_var("int32", T.atomic_add(work[384], 1, return_prev=True))
                    work[pos] = row * 2048 + t
                else:
                    slots[t, j % 6] = -1
            _fence("V_S")
            count = work[384]
            for group in T.serial(T.ceildiv(count, 32)):
                for j in T.serial(T.min(32, count - 32 * group)):
                    code = work[32 * group + j]
                    at = code % 64 * H
                    T.copy(
                        T.remote(buf[at : at + H], peer=bx, peer_offsets=offsets),
                        scratch[j * H : j * H + H],
                    )
                _fence("MTE2_MTE3")
                for j in T.serial(T.min(32, count - 32 * group)):
                    code = work[32 * group + j]
                    T.copy(scratch[j * H : j * H + H], out[code // 2048, :])
                _fence("MTE3_MTE2")
            with T.SimtVF(threads=480):
                tx = T.get_thread_binding(0)
                for q in T.serial(T.ceildiv(count, 6)):
                    n = q * 6 + tx // 80
                    if n < count:
                        code = work[n]
                        col = tx % 80
                        scales[col, code // 2048] = sf[code % 64 * 80 + col]
            T.ascend_pipe_barrier("PIPE_ALL")

    return dispatch_rows


class Ring:
    """A rank cannot reuse slot n before every peer has entered n+1."""

    def __init__(self, combine):
        data = SIZE if combine else STRIDE
        stride = data + FLAGS
        self.owner, buf, self.offsets = allocate(2 * stride)
        self.banks = buf.view(2, stride).unbind()
        for bank in self.banks:
            bank[data:].zero_()
        self.tx = [b[:data] for b in self.banks]
        if combine:
            self.tx = [t.view(torch.bfloat16).view(WORLD * N, H) for t in self.tx]
        self.epoch = 0

    def next(self):
        slot = self.epoch % 2
        if self.epoch >= (1 << 27) - 2:
            raise OverflowError("Recreate the ring before the arrival counters wrap")
        self.epoch += 1
        return self.banks[slot], self.tx[slot], self.epoch


@tilelang.jit(**JIT)
def combine():
    @T.prim_func
    def combine_rows(
        y: T.Tensor((ROWS, H), "bfloat16"),
        slots: T.Tensor((2048, 6), "int32"),
        buf: T.Tensor((SIZE + FLAGS,), "uint8"),
        off: T.Tensor((32,), "int64"),
        ids: T.Tensor((64, 6), "int64"),
        bias: T.Tensor((64, H), "bfloat16"),
        out: T.Tensor((64, H), "bfloat16"),
        rank: T.int32,
        epoch: T.int64,
    ):
        with T.Kernel(32) as bx:
            tx = T.Buffer((2048, H), "bfloat16", data=buf.data)
            signals = T.Buffer((256,), "uint64", data=buf.data, elem_offset=SIZE // 8)
            arrivals = T.Buffer((1,), "uint32", data=buf.data, elem_offset=(SIZE + 2048) // 4)
            offsets = T.alloc_shared((32,), "int64")
            scratch = T.alloc_shared((11 * H,), "bfloat16")
            cached = T.alloc_shared((64, 6), "int64")
            T.copy(ids, cached)
            T.copy(off, offsets)
            raw = T.view(scratch, (22 * H,), "uint8")
            todo = T.alloc_shared((66,), "int32")
            idx = T.alloc_shared((64, 6), "int32")
            todo[64] = 0
            todo[65] = 0
            _fence("S_V")
            with T.SimtVF(threads=64):
                i = T.get_thread_binding(0)
                count = T.alloc_var("int32", 0)
                for j in T.unroll(6):
                    row = slots[bx * 64 + i, j]
                    if row >= 0:
                        idx[i, count] = row
                        count += 1
                if count == 1:
                    pos = T.alloc_var("int32", T.atomic_add(todo[64], 1, return_prev=True))
                    todo[pos] = i
                elif count > 1:
                    pos2 = T.alloc_var("int32", T.atomic_add(todo[65], 1, return_prev=True))
                    todo[63 - pos2] = i * 8 + count
            _fence("V_S")
            # Singletons and reductions grow from opposite ends of the same list.
            for group in T.serial(T.ceildiv(todo[64], 11)):
                for lane in T.serial(T.min(11, todo[64] - group * 11)):
                    i = todo[group * 11 + lane]
                    T.copy(y[idx[i, 0], :], scratch[lane * H : lane * H + H])
                _fence("MTE2_MTE3")
                for lane in T.serial(T.min(11, todo[64] - group * 11)):
                    i = todo[group * 11 + lane]
                    T.copy(scratch[lane * H : lane * H + H], tx[bx * 64 + i, :])
                _fence("MTE3_MTE2")
            for j in T.serial(todo[65]):
                i = todo[63 - j] // 8
                count = todo[63 - j] % 8
                for k in T.serial(count):
                    T.copy(y[idx[i, k], :], scratch[k * H : k * H + H])
                _fence("MTE2_V")
                _combine_sum(scratch, count, H)
                _fence("V_MTE3")
                T.copy(scratch[:H], tx[bx * 64 + i, :])
                _fence("MTE3_MTE2")

            # This block is the sole producer of the stripe for peer bx.
            _fence("MTE3_S")
            _fence("MTE2_S")
            if bx != rank:
                T.atomic_store(
                    T.remote(buf[SIZE + rank * 64 : SIZE + rank * 64 + 8], peer=bx, peer_offsets=offsets),
                    epoch,
                    memory_order="release",
                )
                T.wait_until(signals[bx * 8], epoch, cond="eq")
            # All 32 peer stripes must be readable before any token is merged.
            T.atomic_add(arrivals[0], 1, memory_order="release")
            T.wait_until(arrivals[0], ((epoch + 1) // 2) * 32)
            # Fetch both tokens assigned to this block before waiting for DMA.
            other = T.alloc_shared((7 * H,), "bfloat16")
            raw_other = T.view(other, (14 * H,), "uint8")
            t = bx
            T.copy(bias[t, :], scratch[:H])
            count = T.alloc_var("int32", 1)
            at = (rank * 64 + t) * 10240
            for j in T.unroll(6):
                peer = T.int32(cached[t, j] // 12)
                last = T.alloc_var("int32", 1)
                for k in T.serial(j + 1, 6):
                    if cached[t, k] // 12 == peer:
                        last = 0
                if last != 0:
                    T.copy(
                        T.remote(buf[at : at + 10240], peer=peer, peer_offsets=offsets),
                        raw[count * 10240 : count * 10240 + 10240],
                    )
                    count += 1
            t = bx + 32
            T.copy(bias[t, :], other[:H])
            second_count = T.alloc_var("int32", 1)
            at = (rank * 64 + t) * 10240
            for j in T.unroll(6):
                peer = T.int32(cached[t, j] // 12)
                last = T.alloc_var("int32", 1)
                for k in T.serial(j + 1, 6):
                    if cached[t, k] // 12 == peer:
                        last = 0
                if last != 0:
                    T.copy(
                        T.remote(buf[at : at + 10240], peer=peer, peer_offsets=offsets),
                        raw_other[second_count * 10240 : second_count * 10240 + 10240],
                    )
                    second_count += 1
            _fence("MTE2_V")
            _combine_sum(scratch, count, H)
            _combine_sum(other, second_count, H)
            _fence("V_MTE3")
            T.copy(scratch[:H], out[bx, :])
            T.copy(other[:H], out[bx + 32, :])

    return combine_rows
