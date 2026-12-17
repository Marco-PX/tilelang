"""Check EP32 expanded FP8 dispatch and BF16 combine against an independent CPU oracle."""

import ep8_routes as routes
import torch
import torch.distributed as dist

from mapped import CHUNK, LOCAL, SIZE, STRIDE, WORLD, H, K, N, allocate, exchange, sync


def inputs(rank, epoch):
    gen = torch.Generator().manual_seed(27000 + epoch * WORLD + rank)
    x = torch.randint(0, 255, (N, H), generator=gen, dtype=torch.uint8)
    sf = torch.randint(0, 255, (N, 160), generator=gen, dtype=torch.uint8)
    ids = torch.rand(N, WORLD * LOCAL, generator=gen).topk(K).indices.contiguous()
    if epoch == 4:
        from optimized.skew import skewed_ids

        ids = skewed_ids(rank)
    weights = torch.rand(N, K, generator=gen)
    return x, sf, ids, weights


def check(perf=False):
    rank = dist.get_rank()
    _owner, buf, offsets = allocate(SIZE)
    step = torch.zeros(8, dtype=torch.int64, device="npu")
    pack, layout, expand = routes.pack(), routes.make_layout(), routes.expand()
    reduce, final = routes.local_sum(), routes.final_sum()
    gather, send = exchange(False), exchange(True)

    def alloc(*shape, dtype=torch.uint8):
        return torch.empty(shape, dtype=dtype, device="npu")

    packets = alloc(WORLD, STRIDE)
    rx = alloc(WORLD, CHUNK)
    slots = alloc(WORLD * N, K, dtype=torch.int32)
    psum = alloc(LOCAL, dtype=torch.int32)
    stats = torch.zeros_like(psum)
    w = alloc(routes.ROWS, dtype=torch.float32)
    x = alloc(routes.ROWS, H)
    sf = alloc(80, routes.ROWS, dtype=torch.int16)
    y = alloc(N, H, dtype=torch.bfloat16)
    cumulative = torch.zeros(LOCAL, dtype=torch.int32)
    if perf:
        from optimized import sparse
        from optimized.timing import compare

        dispatch_ring = sparse.Ring(False)
        combine_ring = sparse.Ring(True)
        dense_ring = sparse.Ring(True)
        dense_buf = [b[:SIZE] for b in dense_ring.banks]
        dense_tx = [b[:STRIDE] for b in dense_buf]
        dense_partial = [b.view(torch.bfloat16).view(WORLD * N, H) for b in dense_buf]
        histogram = alloc(512, dtype=torch.int32)
        publish = sparse.publish()
        pull_rows = sparse.expand()
        fused_combine = sparse.combine()
        sync()
    for epoch in range(1, 6 if perf else 4):
        batch = [inputs(p, epoch) for p in range(WORLD)]
        planes = [t.view(torch.uint8).flatten().npu() for t in batch[rank]]

        def original_dispatch(planes=planes, epoch=epoch):
            pack(*planes, buf[:STRIDE], step, epoch)
            sync()
            gather(buf, offsets, packets, rank)
            sync()
            layout(packets, slots, psum, stats, w, rank)
            expand(packets, slots, x, sf)

        def fast_dispatch(planes=planes):
            bank, tx, seq = dispatch_ring.next()
            pack(*planes, tx, step, seq)
            pull_rows(bank, dispatch_ring.offsets, histogram, rank, seq, slots, psum, stats, w, x, sf)

        def dense_dispatch(planes=planes):
            bank, _, seq = dense_ring.next()
            slot = (seq - 1) % 2
            pack(*planes, dense_tx[slot], step, seq)
            publish(bank, dense_ring.offsets, rank, seq)
            gather(dense_buf[slot], dense_ring.offsets, packets, rank)
            layout(packets, slots, psum, stats, w, rank)
            expand(packets, slots, x, sf)

        calls = 1
        if perf and epoch == 2:
            calls += 3 * compare(
                "dispatch", original=original_dispatch, dense=dense_dispatch, sparse=fast_dispatch
            )
        (fast_dispatch if perf else original_dispatch)()
        data, scales, ids, weights = [torch.cat(z) for z in zip(*batch)]
        local = ids - rank * LOCAL
        mask = (local >= 0) & (local < LOCAL)
        s = slots.cpu()
        assert torch.equal(mask, s >= 0)
        rows = s[mask].long()
        counts = torch.bincount(local[mask], minlength=LOCAL)
        cumulative += counts.int() * calls
        padded = (counts + 255) // 256 * 256
        starts = padded.cumsum(0) - padded
        assert torch.equal(psum.cpu(), starts + counts)
        assert torch.equal(stats.cpu(), cumulative)
        assert len(rows.unique()) == len(rows)
        e = local[mask]
        assert ((rows >= starts[e]) & (rows < starts[e] + counts[e])).all()
        t, j = mask.nonzero(as_tuple=True)
        assert torch.equal(x.cpu()[rows], data[t])
        assert torch.equal(sf.cpu().T[rows], scales.view(torch.int16)[t])
        assert torch.equal(w.cpu()[rows], weights[mask])

        # Deterministic preweighted rows depend on source token, slot and feature.
        def values(token, slot, epoch=epoch):
            v = (token[:, None] * 17 + slot[:, None] * 31 + torch.arange(H) + epoch * 43) % 503
            return ((v.float() - 250) / 73).bfloat16()

        dense = torch.full((routes.ROWS, H), float("nan"), dtype=torch.bfloat16)
        dense[rows] = values(t, j)
        expert = dense.npu()
        bias = values(torch.arange(N), torch.full((N,), 7))
        partial = buf.view(torch.bfloat16).view(WORLD * N, H)
        partial.fill_(float("nan"))
        local_ids = planes[2].view(torch.int64).view(N, K)
        bias_npu = bias.npu()

        def original_combine(
            expert=expert, partial=partial, epoch=epoch, local_ids=local_ids, bias_npu=bias_npu
        ):
            reduce(expert, slots, partial, step, epoch)
            sync()
            send(buf, offsets, rx, rank)
            sync()
            final(rx.view(torch.bfloat16).view(WORLD, N, H), local_ids, bias_npu, y)

        def fast_combine(expert=expert, local_ids=local_ids, bias_npu=bias_npu):
            bank, _, seq = combine_ring.next()
            fused_combine(expert, slots, bank, combine_ring.offsets, local_ids, bias_npu, y, rank, seq)

        if perf and epoch == 2:

            def dense_combine(expert=expert, local_ids=local_ids, bias_npu=bias_npu):
                bank, _, seq = dense_ring.next()
                slot = (seq - 1) % 2
                reduce(expert, slots, dense_partial[slot], step, seq)
                publish(bank, dense_ring.offsets, rank, seq)
                send(dense_buf[slot], dense_ring.offsets, rx, rank)
                final(rx.view(torch.bfloat16).view(WORLD, N, H), local_ids, bias_npu, y)

            compare("combine", original=original_combine, dense=dense_combine, sparse=fast_combine)
        (fast_combine if perf else original_combine)()
        ref = bias.float()
        peers = batch[rank][2] // LOCAL
        vals = values(
            torch.arange(rank * N, (rank + 1) * N).repeat_interleave(K), torch.arange(K).repeat(N)
        ).view(N, K, H)
        for k in range(K):
            same = peers == peers[:, k : k + 1]
            last = ~same[:, k + 1 :].any(1)
            ref[last] += (vals.float() * same.unsqueeze(-1)).sum(1)[last].bfloat16().float()
        assert torch.equal(y.cpu(), ref.bfloat16())
        sync()
        print(f"DEEP rank={rank} epoch={epoch} rows={len(rows)} exact", flush=True)
    sync()
