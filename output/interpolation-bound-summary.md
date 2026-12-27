# Linear-interpolation error-bound candidate

The candidate uses two common-time endpoint snapshots and expands their convex hull by

\[
\varepsilon = M\,\Delta t^2/8,
\]

where `M` is a uniform bound on the norm of the trajectory's second time derivative over the face and its light-cone time interval. The implementation encloses the error ball with a cube and projects the endpoint cube corners. The final fragment stage remains the same analytic curved-edge intersection used by the other raster paths.

Measurements use an RTX 4070, OpenGL 4.5, a 1920 x 1080 target, five meshes, 21 samples, and a batch size of 4. Values are median GPU geometry time in milliseconds. Full rows are in [interpolation-bound-benchmark.csv](interpolation-bound-benchmark.csv).

| Motion | BVH ray | Analytic curved | Sphere hull | Direct triangle | Interpolation bound |
|---|---:|---:|---:|---:|---:|
| Linear translation | 0.2028 | 0.0602 | — | — | 0.0607 |
| Coordinate acceleration | 0.6277 | 1.0120 | 0.8891 | **0.8637** | 0.9531 |
| Proper acceleration | 0.9185 | 1.5204 | — | — | 1.5060 |
| Fixed-axis rotation | 0.7460 | **0.2683** | — | — | 0.2982 |
| Translation + rotation | 0.7542 | **0.2988** | — | — | 0.3640 |

The candidate had zero coverage XOR against BVH in the tested frames. The direct triangle path remains faster for coordinate acceleration because it uses the exact triangle light-cone interval and a six-point hull. The interpolation bound is more general, but its cube expansion creates a wider rectangle and more geometry-shader work. Linear translation is the zero-curvature case and reuses the existing analytic path.
