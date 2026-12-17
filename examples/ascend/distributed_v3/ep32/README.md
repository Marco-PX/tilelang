# EP32 on four Ascend 950DT hosts

This archive contains the kernels and validation drivers tested on 2026-12-17 with TileLang V3 at `58c51ed`. Each host runs eight processes, one per NPU. The test uses 64 tokens per rank, H=5120, I=2304, 384 routed experts, 12 local experts and six distinct routes per token. MegaMoE adds one shared expert.

## Recorded measurements

Times are microseconds per call, shown as median / P95. Every trial passed five correctness rounds on all 32 ranks. The links contain filtered benchmark samples and validation records. Host names and deployment details were removed.

| Operation | [Run 23](optimized/run23/) | [Run 24](optimized/run24/) | [Run 25](optimized/run25/) |
|---|---:|---:|---:|
| Sparse dispatch | 45.70 / 48.48 | 49.06 / 50.26 | 45.76 / 47.14 |
| Sparse combine | 44.74 / 79.82 | 47.47 / 251.02 | 44.64 / 50.09 |
| Compact MegaMoE | 154.24 / 158.77 | 156.92 / 162.81 | 154.67 / 158.50 |
| Native DeepGEMM-Ascend | 120.97 / 124.21 | 122.46 / 132.51 | 121.37 / 127.73 |

[Timing](optimized/timing.py) rotates the order of the three implementations. After six warmup groups, each implementation runs 48 groups of 12 calls on fixed inputs. Each sample is the maximum of 32 per-rank NPU event times divided by 12. Group alignment, JIT, weight preparation, input filling, capacity checks and validation are outside the interval. The original implementation includes its internal host barriers. These measurements cover steady-state operator calls. Tail latency varied on the shared hosts. Run 25 also records host submission time.

Recheck the archived samples with Python 3.10 or later from this directory. This step needs no accelerator.

```bash
python3 optimized/verify.py
```

## Implementation and constraints

- [DeepEP driver](deepep.py) compares the original host-synchronized exchange, dense device synchronization and [sparse kernels](optimized/sparse.py). The sparse path keeps metadata in UB, exchanges a 2 KiB histogram between blocks and pulls only selected rows. Combine overlaps reads for two tokens. The CPU oracle checks routing, FP8 bytes, scales, weights, cumulative counts and BF16 results using synthetic preweighted expert outputs.
- [MegaMoE driver](megamoe.py) compares the [padded reference](ep2_decode.py), [compact kernel](fast_moe.py) and the native low-latency fixture. The compact kernel overlaps remote reads with prefix computation and starts preparing weights when counts become available. It uses 128 rows per expert. Check the global histogram whenever inputs change. The driver rejects overflow. The test uses infinite activation clamp because the native fixture diverged at a finite threshold of 7. It checks BF16 outputs bit for bit and compares cumulative counts.
- The fourth round sends each pair of sources to six experts on one remote rank. Half the ranks get zero routed rows and the rest get 768 each. The final round switches back to random routes.
- Both paths use the [mapped UB_MEM transport](mapped.py) with DeepGEMM-Ascend symmetric buffers and explicit peer offsets. The DeepEP measurements cover the TileLang implementation only. This archive does not exercise native DeepEP, UB_CTP or a typed 32-rank mesh.
- Keep all ranks in the same launch order on one stream per rank. The device barriers assume 32 simultaneously resident blocks. Initialize progress words to zero and recreate workspaces collectively before counters wrap. Each DeepEP ring alternates between two banks. Entering the next epoch proves that the previous reads on that rank have finished. MegaMoE reserves the final 4096 bytes of its 8 MiB symmetric allocation for ready and done signals.

## Reproduce on hardware

Use a distributed Ascend build of this checkout for dav-3510 and a configured CANN and HCCL environment on all four hosts. The measured environment used Python 3.12, Torch and torch_npu 2.13, and CANN 9.3.0-beta.1. Install compatible DeepGEMM-Ascend bindings with the SymmBuffer API and set `DG` to the source tree containing [the test fixture](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/tests/test_mega_moe.py). The vendor library and system configuration are external dependencies.

From the repository root on each host, set `MASTER_ADDR` to the address of host 0 and `NODE_RANK` to the host index from 0 through 3. Use the same available `MASTER_PORT` on every host. Compile locally before starting the four launchers concurrently.

```bash
export PYTHONPATH="$PWD:$DG/tests${PYTHONPATH:+:$PYTHONPATH}"
export ASCEND_NPU_ARCH=dav-3510 HCCL_NPU_SOCKET_PORT_RANGE=auto
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd examples/ascend/distributed_v3/ep32
python3 compile.py
python3 -m optimized.jit
bash launch.sh >"host${NODE_RANK}.txt" 2>&1
```

The launcher inherits CPU affinity by default as in run 24. Runs 23 and 25 used `EP32_CPU_STARTS=144,156,48,60,72,84,168,180`, allocating 12 CPUs per worker. Check the local topology before reusing those indices. Use the same settings on all hosts. Gather the four output files in one directory and run `python3 optimized/verify.py /absolute/path/to/logs`. Keep Python assertions enabled.
