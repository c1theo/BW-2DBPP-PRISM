# BW-2DBPP-PRISM

Clean-room native C++20/OpenMP solver for the **2D Orthogonal Fixed-Orientation Bin Packing Problem (`2D-BPP|O|F`)** evaluated across all **500 canonical benchmarks** of Berkey & Wang (1987, `Classes I-VI`, `300` instances) and Martello & Vigo (1998, `Classes VII-X`, `200` instances; `30,000` total rectangles).

- **Organization:** BespokeWorks AI Ltd (https://bespokeworks.ai)
- **Authors:** Deen Aslam, Theo Coleman
- **Preprint #186 (`CC-BY-4.0`):** `BW_2DBPP_PRISM_PREPRINT.pdf`
- **Code License:** `MIT` (`LICENSE`)

## Highlights

- **Zero External Libraries:** Pure C++20/OpenMP (`g++ -O3 -march=native -fopenmp -std=c++20 -Wall -Wextra -Werror`) with strictly blind CLI reading only `W, H, n` and `n` pairs `(w_i, h_i)`.
- **Five Orthogonal Components:** Exact 128-bit integer 2D Fekete-Schepers Dual-Feasible Function (`DFF`) product lattice (`phi_t x u_k`, `k=1..20`, zero floats) + exact maximum incompatibility-clique lower bound (`blind_lb`), dual-representation MaxRects & Normal/Transposed wall-matching Skyline packers, exact Skyline Valley-MRV single-bin Branch-and-Bound feasibility solver, Target-`K` bin-elimination LNS with exact final-bin complement certification & priority-boosted GLS, and cooperative 8-island OpenMP search with instant blind-OPT early stop.
- **Controlled 1T Ablation (`2,000` runs, `N = 500` paired benchmarks):** Sweeps all `3/3` baselines with **ZERO losses (`0L`)**: `113W-387T-0L` vs Bottom-Left Decreasing (`p = 1.08e-26`), `48W-452T-0L` vs MaxRects Multi-Order Greedy (`p = 2.13e-12`), and `30W-470T-0L` vs Order-ILS (`p = 2.16e-08`).
- **Deep 8T Sweep (`500/500` verified certificates):** Matches **`459/500 (91.80%)`** published OPT/BKS benchmarks (`7,263` vs `7,222` bins, `+41 = 0.5677%`, `0.0000%` median gap; `100%` sweeps on Classes 1, 2, and 9) and certifies **`361/500 (72.20%)`** globally optimal completely blind (`K == blind_lb`) in `204.2s` total.
- **Zero-Trust Verification:** Independent zero-shared-code verifier `verify_bpp2d.py` replays all `500/500` `.bpp2d.json` coordinate certificates (`30,000` placed rectangles, `157,877` pairwise non-overlap checks, `0` overlaps, `0` boundary violations, `0` drift, `15/15` hostile negative controls rejected; `pytest -v test_bpp2d_op16.py`: `5/5` pass).

## Quick Reproduction

```bash
g++ -O3 -march=native -fopenmp -std=c++20 -Wall -Wextra -Werror -o bw_bpp2d_prism bw_bpp2d_prism.cpp
./bw_bpp2d_prism --self-test
python fetch_bpp2d_500.py
python -m pytest -v test_bpp2d_op16.py
```

![BW-2DBPP-PRISM Dashboard](results/bpp2d_prism_dashboard.png)
