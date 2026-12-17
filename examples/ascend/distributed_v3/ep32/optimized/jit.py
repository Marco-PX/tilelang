import fast_moe

from optimized.sparse import combine, expand, publish

for f in [
    publish,
    expand,
    combine,
    lambda: fast_moe._kernels(64, 32),
]:
    print("compiled", len(f().get_kernel_source()), flush=True)
