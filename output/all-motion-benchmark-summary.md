# All-motion GPU benchmark

The measurements use an RTX 4070, OpenGL 4.5, a 1920 x 1080 target, 21 timed samples, and a batch size of 4. The five scenes are `triangle`, `cube`, `sphere`, `knot`, and `dense`. Values are median GPU geometry time in milliseconds. The complete 110-row result is in [all-motion-benchmark-full.csv](all-motion-benchmark-full.csv).

## Median across the five scenes

| Motion | BVH ray | Original vertices | Tessellation 4 | Analytic curved | Sphere hull | Direct triangle |
|---|---:|---:|---:|---:|---:|---:|
| Linear translation | 0.2035 | 0.0261 | 0.0404 | 0.0602 | — | — |
| Coordinate acceleration | 0.6203 | 0.0287 | 0.0399 | 1.0166 | 0.8899 | **0.8645** |
| Proper acceleration | 0.9229 | 0.0287 | 0.0402 | 1.5240 | — | — |
| Fixed-axis rotation | 0.7457 | 0.0297 | 0.0404 | **0.2685** | — | — |
| Translation + rotation | 0.7596 | 0.0266 | 0.0397 | **0.2993** | — | — |

The two candidate columns apply to coordinate acceleration. Other motions retain their motion-specific conservative candidate region. The direct triangle method is about 2.9% faster than the sphere-hull method in the five-scene median and about 11.1% faster on the dense knot.

## Dense knot representative

| Motion | BVH ray | Original vertices | Tessellation 4 | Analytic curved | Sphere hull | Direct triangle |
|---|---:|---:|---:|---:|---:|---:|
| Linear translation | 0.5965 | 0.0369 | 0.1093 | 0.1111 | — | — |
| Coordinate acceleration | 3.3423 | 0.0417 | 0.1144 | 3.0999 | 2.3811 | **2.1174** |
| Proper acceleration | 4.6467 | 0.0428 | 0.1139 | 4.6395 | — | — |
| Fixed-axis rotation | 2.0014 | 0.0433 | 0.1160 | **0.4099** | — | — |
| Translation + rotation | 1.6712 | 0.0379 | 0.1106 | **0.6336** | — | — |

All analytic curved, sphere-hull, and direct-triangle paths had zero coverage XOR against the BVH reference in these tested frames. These are measurements for this software renderer and GPU, rather than hardware-independent performance claims.
