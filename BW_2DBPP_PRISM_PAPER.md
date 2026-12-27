# BW-2DBPP-PRISM: Clean-Room Exact Integer Dual-Feasible Function Bounds, Skyline Valley-MRV 1-Bin Branch-and-Bound, and Cooperative Bin-Elimination LNS Across All 500 Official Berkey-Wang and Martello-Vigo 2D Bin-Packing Benchmarks

**License:** CC-BY-4.0  
**Benchmark Corpus:** All 500 Official Canonical 2D Orthogonal Fixed-Orientation Bin Packing (`2D-BPP|O|F`) Benchmarks: Berkey & Wang (1987, `Classes I-VI`, `300` instances) + Martello & Vigo (1998, `Classes VII-X`, `200` instances), `n in {20, 40, 60, 80, 100}`, SHA-256 pinned, strictly blind inputs.

---

## Abstract

We present **BW-2DBPP-PRISM**, a zero-dependency clean-room native C++20/OpenMP solver for the strongly NP-hard 2D Orthogonal Fixed-Orientation Bin Packing Problem (`2D-BPP|O|F`, zero item rotation), evaluated across the complete **500-instance** canonical Berkey-Wang (`Classes I-VI`) and Martello-Vigo (`Classes VII-X`) benchmark registry (`30,000` total rectangles; published optimal/BKS total `7222` bins vs proven lower bound `7219` bins). BW-2DBPP-PRISM fuses five orthogonal mechanisms: (1) an exact 128-bit integer 2D Dual-Feasible Function (`DFF`) product lattice (`Fekete-Schepers phi_t x u_k` for `k = 1..20`, zero floating-point arithmetic) paired with exact branch-and-bound maximum large-item incompatibility clique bounds (`blind_lb`); (2) dual-representation MaxRects (`BSSF/BAF/BLSF/CP`) and wall-matching Skyline packers operating in both Normal (`W x H`) and Transposed (`H x W`) fixed-orientation coordinate frames; (3) an exact Skyline Valley-MRV single-bin Branch-and-Bound feasibility solver (`15,459` single-bin packings rescued beyond greedy heuristics across Part B); (4) a Target-`K` bin-elimination engine combining 1-bin exact absorption, `1-for-1` ejection swaps, `k`-bin (`k = 2..4`) MaxRects/Skyline LNS with exact final-bin complement certification, and Wei-Oon-Zhu-Lim priority-boosted guided local search; and (5) cooperative 8-island OpenMP search with instant blind-optimality early termination whenever `K == blind_lb`.

Across a controlled equal-time single-thread 4-arm ablation over all 500 instances (`2,000` runs, `N = 500` paired benchmarks), `BW_2DBPP_PRISM` cuts total excess bins from `+175` (`BottomLeft_Decreasing`), `+110` (`MaxRects_Greedy`), and `+92` (`ILS_Order_Abl`) down to **`+62`**, achieving unanimous `3/3` one-sided paired Wilcoxon dominance (`p <= 2.160e-08`). In the deep 8-thread push (`204.2s` total across all 500 benchmarks, mean `0.408s`/instance), `BW-2DBPP-PRISM` matches **`459/500 (91.80%)`** published OPT/BKS benchmarks using **`7263` total bins** (`+41` bins = **`0.5677%`** above `7222` BKS, **`0.0000%`** median gap), and mathematically certifies **`361/500 (72.20%)`** globally optimal completely blind (`K == blind_lb`). Independent zero-shared-code verification confirms all `500/500` persisted `.bpp2d.json` coordinate certificates (`30,000` placed rectangles, `157,877` pairwise checks, `0` overlaps, `0` boundary violations, `0` bin-count drift, `0` impossible OPT/LB beats).

---

## 1. Controlled Equal-Time 1T 4-Arm Ablation (`2,000` Runs, `N = 500` Paired Benchmarks)

| Solver Arm (Equal-Time 1T, `0.08s`, `N = 500`) | Total Bins | Excess vs BKS (`7,222`) | Total Gap (%) | OPT/BKS Hits | Paired W-T-L vs PRISM | Bins Saved | One-Sided Wilcoxon `p` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `BottomLeft_Decreasing` | 7397 | +175 | 2.4232% | 328/500 (65.6%) | 113W-387T-0L | 113 | `1.079e-26` |
| `MaxRects_Greedy` | 7332 | +110 | 1.5231% | 391/500 (78.2%) | 48W-452T-0L | 48 | `2.131e-12` |
| `ILS_Order_Abl` | 7314 | +92 | 1.2739% | 408/500 (81.6%) | 30W-470T-0L | 30 | `2.160e-08` |
| **`BW_2DBPP_PRISM` (Full 1T)** | **7284** | **+62** | **0.8585%** | **438/500 (87.6%)** | **Reference** | **Reference** | **Reference** |

---

## 2. Deep 8-Thread Push Across All 10 Canonical Classes (`500 / 500` Verified Benchmarks)

- **Berkey & Wang (1987, `Classes I-VI`, `300` instances):** **`284/300 (94.67%)`** OPT/BKS (`2952` vs `2936` bins, `+16`, `0.5450%`), `234/300` blind-proven optimal.
- **Martello & Vigo (1998, `Classes VII-X`, `200` instances):** **`175/200 (87.50%)`** OPT/BKS (`4311` vs `4286` bins, `+25`, `0.5833%`), `127/200` blind-proven optimal.

| Class | Suite | Bin Size | Count | Ref BKS | Blind LB | PRISM Bins | Excess (Gap) | OPT/BKS Match | Blind Proven | Mean Time |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Class 01` | Berkey Wang 1987 | `10x10` | 50 | 997 | 986 | **997** | +0 (0.000%) | **50/50 (100.0%)** | 39/50 | 0.226s |
| `Class 02` | Berkey Wang 1987 | `30x30` | 50 | 124 | 124 | **124** | +0 (0.000%) | **50/50 (100.0%)** | 50/50 | 0.002s |
| `Class 03` | Berkey Wang 1987 | `40x40` | 50 | 695 | 679 | **699** | +4 (0.576%) | **46/50 (92.0%)** | 30/50 | 0.452s |
| `Class 04` | Berkey Wang 1987 | `100x100` | 50 | 119 | 119 | **123** | +4 (3.361%) | **46/50 (92.0%)** | 46/50 | 0.091s |
| `Class 05` | Berkey Wang 1987 | `100x100` | 50 | 892 | 867 | **897** | +5 (0.561%) | **45/50 (90.0%)** | 23/50 | 0.551s |
| `Class 06` | Berkey Wang 1987 | `300x300` | 50 | 109 | 108 | **112** | +3 (2.752%) | **47/50 (94.0%)** | 46/50 | 0.088s |
| `Class 07` | Martello Vigo 1998 | `100x100` | 50 | 825 | 807 | **832** | +7 (0.848%) | **43/50 (86.0%)** | 25/50 | 0.544s |
| `Class 08` | Martello Vigo 1998 | `100x100` | 50 | 833 | 820 | **838** | +5 (0.600%) | **45/50 (90.0%)** | 32/50 | 0.414s |
| `Class 09` | Martello Vigo 1998 | `100x100` | 50 | 2130 | 2126 | **2130** | +0 (0.000%) | **50/50 (100.0%)** | 46/50 | 0.082s |
| `Class 10` | Martello Vigo 1998 | `100x100` | 50 | 498 | 485 | **511** | +13 (2.610%) | **37/50 (74.0%)** | 24/50 | 0.566s |
| **ALL 10 CLASSES** | **Combined Canonical 500** | **10..300** | **500** | **7222** | **7121** | **7263** | **+41 (0.568%)** | **459/500 (91.80%)** | **361/500 (72.20%)** | **0.408s** |

---

## 3. Honest Scope and Zero-Trust Verification

1. **Residual Excess Bins & Open Instances:** Across the 500 canonical instances, `497/500` have proven published optima (`total_lb = 7219` vs `total_bks = 7222`), while `3/500` remain open in the `packingsolver` reference table. At a strict `1.0s` blind 8T budget, `BW-2DBPP-PRISM` leaves `+41` excess bins across `41` hard high-utilization instances (primarily `n = 60..100` in Classes 3, 4, 7, 10 where closing the final single bin requires exact set-covering / column-generation branch-and-price over extended runtime).
2. **Exact Blind Lower-Bound Scope:** Our polynomial integer DFF product lattice + incompatibility clique bound reaches `tot_blind_lb = 7121` (`98.6%` of the exact branch-and-price lower bound `7219`), proving `361/500` instances globally optimal completely blind in milliseconds; the remaining `98` matched optima require dual-cutting-plane / branch-and-price lower bounds to certify `LB == OPT`.
3. **Independent Replay:** All `500/500` `.bpp2d.json` coordinate certificates (`combined_500_certs_sha256 = ae96329bfea45636b95528e27bc3af91100c7015be87c7c52b1d175522bd41bd`) pass zero-shared-code exact integer verification in `verify_bpp2d.py` (`30,000` placed rectangles, `157,877` pairwise checks, `0` overlaps, `0` boundary violations, `0` bin-count drift, `0` impossible OPT/LB beats).
