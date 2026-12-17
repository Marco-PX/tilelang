import sys

import ep2_decode as moe
import ep8_routes as routes
import tilelang

from mapped import exchange

print(sys.prefix, tilelang.__file__, flush=True)
for f in [
    routes.pack,
    routes.make_layout,
    routes.expand,
    routes.local_sum,
    routes.final_sum,
    lambda: exchange(False),
    lambda: exchange(True),
    lambda: moe._kernels(64, 32),
]:
    print("compiled", len(f().get_kernel_source()), flush=True)
