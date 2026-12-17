"""Run EP32 fused decode against the native DeepGEMM-Ascend implementation."""

import os
from types import SimpleNamespace

import ep2_decode as moe
import torch
import torch.distributed as dist

from mapped import LOCAL, WORLD, H, K, N, allocate, sync


def padded(pair):
    # The original compute pipeline has 48 expert slots per rank. Only 12 are live.
    def pad(t):
        z = t.new_zeros((moe.LOCAL, *t.shape[1:]))
        z[:LOCAL].copy_(t)
        return z

    return tuple(pad(t) for t in pair)


def check(perf=False):
    from test_mega_moe import MegaMoECase

    rank = dist.get_rank()
    group = dist.group.WORLD
    case = MegaMoECase(
        group,
        H,
        2304,
        WORLD * LOCAL,
        K,
        N,
        1,
        activation_clamp=float(os.getenv("CLAMP", "inf")),
        with_baseline=False,
    )
    size, data, sf, ids, weights, output = moe.LAYOUT[WORLD]
    owner, buf, _offsets = allocate(size)
    buf.zero_()
    b = SimpleNamespace(
        group=group,
        handle=owner,
        buffer=buf,
        num_experts=WORLD * moe.LOCAL,
        num_topk=K,
        hidden=H,
        intermediate_hidden=2304,
        num_shared_experts=1,
        num_max_tokens_per_rank=N,
        x=buf[data:sf],
        x_sf=buf[sf:ids],
        topk_idx=buf[ids:weights].view(torch.int64),
        topk_weights=buf[weights : weights + N * K * 4].view(torch.float32),
    )
    y = torch.empty((N, H), dtype=torch.bfloat16, device="npu")
    stats = torch.zeros(moe.LOCAL, dtype=torch.int32, device="npu")
    native_stats = torch.zeros(LOCAL, dtype=torch.int32, device="npu")
    expected = torch.zeros(LOCAL, dtype=torch.int32)
    run = moe._prepare_decode(
        WORLD,
        y,
        padded(case.transformed_l1_weights),
        padded(case.transformed_l2_weights),
        b,
        case.transformed_shared_l1_weights,
        case.transformed_shared_l2_weights,
        stats,
        activation_clamp=case.activation_clamp,
    )
    if perf:
        import fast_moe

        from optimized.timing import compare

        fast_owner, fast_buf, _ = allocate(size)
        fast_buf.zero_()
        f = SimpleNamespace(**vars(b))
        f.num_experts = WORLD * LOCAL
        f.buffer, f.handle = fast_buf, fast_owner
        f.x, f.x_sf = fast_buf[data:sf], fast_buf[sf:ids]
        f.topk_idx = fast_buf[ids:weights].view(torch.int64)
        f.topk_weights = fast_buf[weights : weights + N * K * 4].view(torch.float32)
        fast_y = torch.empty_like(y)
        fast_stats = torch.zeros_like(native_stats)
        compact = fast_moe._prepare_decode(
            WORLD,
            fast_y,
            case.transformed_l1_weights,
            case.transformed_l2_weights,
            f,
            case.transformed_shared_l1_weights,
            case.transformed_shared_l2_weights,
            fast_stats,
            activation_clamp=case.activation_clamp,
        )
    sync()
    seeds = [0, 0, 100, 200, 300] if perf else [0, 0, 100]
    for epoch, seed in enumerate(seeds, start=1):
        case.create_inputs(N, seed_offset=seed)
        if epoch == 4:
            from optimized.skew import skewed_ids

            case.topk_idx.copy_(skewed_ids(rank))
            case.buffer.topk_idx[:N].copy_(case.topk_idx)
        counts = torch.bincount(case.topk_idx.cpu().flatten(), minlength=LOCAL * WORLD).int().npu()
        dist.all_reduce(counts)
        counts = counts.cpu().view(WORLD, LOCAL)
        assert counts.sum() == WORLD * N * K and counts.max() <= 128
        expected += counts[rank]
        case.run_fused(native_stats, low_latency=True)
        sync()
        b.x.copy_(case.x[0].view(torch.uint8).flatten())
        b.x_sf.copy_(case.x[1].view(torch.uint8).flatten())
        idx = case.topk_idx.flatten()
        b.topk_idx.copy_((idx // LOCAL) * moe.LOCAL + idx % LOCAL)
        b.topk_weights.copy_(case.topk_weights.flatten())
        buf[output : output + 7 * N * H * 2].view(torch.bfloat16).fill_(float("nan"))
        y.fill_(float("nan"))
        sync()
        run()
        sync()
        if perf:
            fast_buf[:output].copy_(buf[:output])
            f.topk_idx.copy_(idx)
            fast_buf[output : output + 7 * N * H * 2].view(torch.bfloat16).fill_(float("nan"))
            fast_y.fill_(float("nan"))
            sync()
            compact()
            sync()
            if epoch == 2:
                calls = compare(
                    "megamoe",
                    original=run,
                    compact=compact,
                    native=lambda: case.run_fused(native_stats, low_latency=True),
                )
                expected += counts[rank] * calls
            torch.testing.assert_close(
                case.y.cpu().view(torch.int16), fast_y.cpu().view(torch.int16), rtol=0, atol=0
            )
            assert torch.equal(expected, fast_stats.cpu())
        ref, got = case.y.cpu(), y.cpu()
        assert torch.isfinite(got.float()).all()
        torch.testing.assert_close(ref.view(torch.int16), got.view(torch.int16), rtol=0, atol=0)
        assert torch.equal(expected, stats.cpu()[:LOCAL]) and not stats.cpu()[LOCAL:].any()
        assert torch.equal(expected, native_stats.cpu())
        print(f"MOE rank={rank} epoch={epoch} rows={int(counts[rank].sum())} exact", flush=True)
    sync()
    case.destroy()
