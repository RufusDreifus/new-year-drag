# New Year Drag: 2026 vs 2027

A compact GPU wind-tunnel comparison of two one-metre-tall seven-segment signs at 100 km/h. Each lit segment is a solid bar, and the signs have no backing plate.

![2026 and 2027 wake comparison](results/GPU_comparison.png)

[Watch the 16-second comparison](results/GPU_comparison.mp4)

## Result

| Sign | Mean drag | Frontal area | Lit bars |
| --- | ---: | ---: | ---: |
| 2026 | 361.246 N | 0.550 m² | 22 |
| 2027 | 300.550 N | 0.475 m² | 19 |

The simulated 2027 sign has **16.8% less mean drag**. Its frontal area is 13.6% smaller. The drag coefficient also falls slightly, from 1.2705 to 1.2239.

One detail is especially interesting. The second “2” is unchanged in both signs, yet its mean drag falls from 84.3 N beside the 6 to 80.7 N beside the 7. The changed last digit alters the flow around its neighbour.

## How it was run

The solver was FluidX3D 3.9, run on an NVIDIA Quadro RTX 4000. Each case used one GPU run on a 384 × 384 × 224 grid with 12.5 mm spacing, D3Q19, SRT collision, FP16S storage, and a Smagorinsky–Lilly subgrid model. Both signs had a 100 km/h inlet speed and the same domain, fluid properties, and numerical settings.

Each run lasted 54,000 steps. The reported mean uses 480 force samples after step 18,000. The final force histories and exact geometry masks are in `results/2026/` and `results/2027/`. The measurement window spans 0.488025 to 1.458000 s. The consecutive quarter-window reductions range from 16.47% to 17.03%.

The 13 minute 42 second total is the combined solver wall time for both runs. Rendering and video encoding are excluded.

## Reproduce

On Ubuntu or another Linux system with an NVIDIA OpenCL driver, a C++17 compiler, and Python 3 with NumPy:

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
bash run.sh --device 0
```

Use `bash run.sh --list` to see available OpenCL devices. Rendering the video also needs Pillow and FFmpeg. Build products and new runs are kept out of Git by `.gitignore`.

## Files

- `gpu.py`, the GPU run and force sampling
- `geometry.py`, the seven-segment geometry and masks
- `src/` and `wake.cpp`, the FluidX3D source and wake export
- `results/GPU_summary.txt`, the concise run record
- `results/drag.csv` and `results/summary.json`, the comparison data
- `results/2026/` and `results/2027/`, the sampled histories and exact masks

## Scope

This is a small numerical demonstration. There is one run per sign, no grid-independence study, and no experimental validation. The 480 samples describe each run’s time history and are correlated. They should not be read as independent repeats or a confidence interval.

## Solver attribution

This project contains an altered FluidX3D 3.9 setup by Dr. Moritz Lehmann. The solver kernels are unchanged. The setup and run configuration are adapted for these two signs. The original software and its license are included. The FluidX3D license is non-commercial and requires the altered source to accompany public results generated with it.

For the software citation and the relevant method papers, see [CITATION.md](CITATION.md). The project itself is citable with [CITATION.cff](CITATION.cff).
