"""Run controlled equal-time 1T 4-arm ablation (500 x 4 = 2,000 runs, N=500 paired instances)
and deep 8T OpenMP push across ALL 500 official Berkey-Wang (1987, Classes I..VI) and
Martello-Vigo (1998, Classes VII..X) 2D-BPP|O|F benchmarks.
Every persisted coordinate certificate is independently verified by verify_bpp2d.py.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import pathlib
import subprocess
import time
from typing import Any

import numpy as np
from scipy.stats import wilcoxon

import verify_bpp2d

BASE = pathlib.Path(__file__).resolve().parent
DATA_DIR = BASE / "official_data"
BLIND_DIR = DATA_DIR / "blind"
MANIFEST_PATH = DATA_DIR / "manifest_bpp2d_500_sha256.json"
RESULTS_DIR = BASE / "results"
CERTS_DIR = RESULTS_DIR / "certs"
EXE_PATH = BASE / "bw_bpp2d_prism.exe"

ARMS = [
    "BottomLeft_Decreasing",
    "MaxRects_Greedy",
    "ILS_Order_Abl",
    "BW_2DBPP_PRISM",
]


def run_single(
    blind_path: pathlib.Path,
    arm: str,
    budget_sec: float,
    threads: int,
    seed: int,
    out_json: pathlib.Path | None = None,
) -> dict[str, Any]:
    cmd = [
        str(EXE_PATH),
        "--input",
        str(blind_path),
        "--mode",
        arm,
        "--time",
        f"{budget_sec:.4f}",
        "--threads",
        str(threads),
        "--seed",
        str(seed),
    ]
    if out_json is not None:
        cmd.extend(["--out-json", str(out_json)])
    out = subprocess.check_output(cmd, text=True).strip()
    return json.loads(out)


def run_part_a(instances: list[dict[str, Any]]) -> dict[str, Any]:
    print("=== PART A: Controlled Equal-Time 1T 4-Arm Ablation (500 x 4 = 2,000 runs) ===", flush=True)
    t0 = time.time()
    budget = 0.08
    jobs = [(inst, arm) for inst in instances for arm in ARMS]

    def _worker(job: tuple[dict[str, Any], str]) -> dict[str, Any]:
        inst, arm = job
        blind_path = BLIND_DIR / f"{inst['name']}.bpp2d"
        res = run_single(blind_path, arm, budget, threads=1, seed=42, out_json=None)
        bks = int(inst["published_bks"])
        k = int(res["bins"])
        return {
            "name": inst["name"],
            "suite": inst["suite"],
            "class_id": int(inst["class_id"]),
            "n": int(inst["n"]),
            "arm": arm,
            "bins": k,
            "published_bks": bks,
            "excess_bins": k - bks,
            "gap_pct": 100.0 * (k - bks) / max(1, bks),
            "hit_bks": bool(k <= bks),
            "elapsed_sec": float(res["elapsed_sec"]),
        }

    records: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for i, rec in enumerate(ex.map(_worker, jobs), 1):
            records.append(rec)
            if i % 400 == 0 or i == len(jobs):
                print(f"  Part A progress: {i}/{len(jobs)} runs ({time.time() - t0:.1f}s)", flush=True)

    by_arm: dict[str, dict[str, dict[str, Any]]] = {a: {} for a in ARMS}
    for r in records:
        by_arm[r["arm"]][r["name"]] = r

    names = [inst["name"] for inst in instances]
    tot_bks = sum(int(inst["published_bks"]) for inst in instances)

    arm_summaries: dict[str, Any] = {}
    for arm in ARMS:
        bins_arr = [by_arm[arm][nm]["bins"] for nm in names]
        gaps_arr = [by_arm[arm][nm]["gap_pct"] for nm in names]
        hits = sum(1 for nm in names if by_arm[arm][nm]["hit_bks"])
        tot_k = int(sum(bins_arr))
        arm_summaries[arm] = {
            "n_instances": len(names),
            "total_bins": tot_k,
            "total_bks": tot_bks,
            "excess_bins": tot_k - tot_bks,
            "total_gap_pct": 100.0 * (tot_k - tot_bks) / tot_bks,
            "mean_gap_pct": float(np.mean(gaps_arr)),
            "bks_hits": int(hits),
            "bks_hit_pct": 100.0 * hits / len(names),
        }

    wilcoxon_results: dict[str, Any] = {}
    prism_k = np.array([by_arm["BW_2DBPP_PRISM"][nm]["bins"] for nm in names], dtype=float)
    for base_arm in ARMS[:-1]:
        base_k = np.array([by_arm[base_arm][nm]["bins"] for nm in names], dtype=float)
        diff = prism_k - base_k
        wins = int(np.sum(diff < 0))
        ties = int(np.sum(diff == 0))
        losses = int(np.sum(diff > 0))
        stat, pval = wilcoxon(diff, alternative="less", zero_method="wilcox")
        wilcoxon_results[base_arm] = {
            "n_pairs": len(names),
            "wins": wins,
            "ties": ties,
            "losses": losses,
            "bins_saved": int(np.sum(base_k - prism_k)),
            "wilcoxon_stat": float(stat),
            "wilcoxon_p_onesided": float(pval),
        }

    elapsed = time.time() - t0
    print(f"Part A complete in {elapsed:.1f}s (total published BKS = {tot_bks}):", flush=True)
    for arm in ARMS:
        s = arm_summaries[arm]
        print(f"  {arm:24s} bins={s['total_bins']:4d} (+{s['excess_bins']:3d}, {s['total_gap_pct']:.3f}%) hits={s['bks_hits']:3d}/500 ({s['bks_hit_pct']:.2f}%)", flush=True)
    for b_arm, w in wilcoxon_results.items():
        print(f"  PRISM vs {b_arm:22s}: {w['wins']}W-{w['ties']}T-{w['losses']}L, saved={w['bins_saved']} bins, p={w['wilcoxon_p_onesided']:.3e}", flush=True)

    return {
        "n_instances": len(instances),
        "n_arms": len(ARMS),
        "budget_sec_1t": budget,
        "total_runs": len(records),
        "elapsed_sec": elapsed,
        "arm_summaries": arm_summaries,
        "wilcoxon_vs_prism": wilcoxon_results,
        "records": records,
    }


def run_part_b(instances: list[dict[str, Any]]) -> dict[str, Any]:
    print("\n=== PART B: Deep 8T OpenMP Push across ALL 500/500 Official 2D-BPP Benchmarks ===", flush=True)
    CERTS_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    budget = 1.0
    rows: list[dict[str, Any]] = []
    cert_hasher = hashlib.sha256()
    total_pairs_checked = 0
    total_rects = 0

    for idx, inst in enumerate(instances, 1):
        nm = inst["name"]
        bks = int(inst["published_bks"])
        lb_pub = int(inst["published_lb"])
        proven_pub = bool(inst["proven_optimal_published"])
        blind_path = BLIND_DIR / f"{nm}.bpp2d"
        cert_path = CERTS_DIR / f"{nm}.bpp2d.json"

        res = run_single(blind_path, "BW_2DBPP_PRISM", budget, threads=8, seed=42, out_json=cert_path)
        cert_obj = json.loads(cert_path.read_text(encoding="utf-8"))
        ver = verify_bpp2d.verify_certificate(
            blind_path,
            cert_obj,
            published_lb=lb_pub,
            proven_opt=bks if proven_pub else None,
        )
        assert ver["valid"] and ver["drift"] == 0, f"VERIFY FAIL on {nm}: {ver}"

        csha = hashlib.sha256(cert_path.read_bytes()).hexdigest()
        cert_hasher.update(f"{nm}:{csha}\n".encode("utf-8"))
        total_pairs_checked += int(ver["pairs_checked"])
        total_rects += int(ver["n"])

        k = int(ver["exact_bins"])
        blb = int(res["blind_lb"])
        row = {
            "name": nm,
            "suite": inst["suite"],
            "class_id": int(inst["class_id"]),
            "n": int(inst["n"]),
            "W": int(inst["W"]),
            "H": int(inst["H"]),
            "bins": k,
            "published_bks": bks,
            "published_lb": lb_pub,
            "proven_optimal_published": proven_pub,
            "blind_lb": blb,
            "lb_area": int(res["lb_area"]),
            "lb_dff": int(res["lb_dff"]),
            "lb_clique": int(res["lb_clique"]),
            "proven_optimal_blind": bool(res["proven_optimal_blind"]),
            "excess_bins": k - bks,
            "gap_pct": 100.0 * (k - bks) / max(1, bks),
            "hit_bks": bool(k <= bks),
            "elapsed_sec": float(res["elapsed_sec"]),
            "verified_drift": int(ver["drift"]),
            "pairs_checked": int(ver["pairs_checked"]),
            "cert_file": f"results/certs/{nm}.bpp2d.json",
            "cert_sha256": csha,
            "single_bin_bnb_calls": int(res["single_bin_bnb_calls"]),
            "single_bin_bnb_hits": int(res["single_bin_bnb_hits"]),
            "lns_repack_calls": int(res["lns_repack_calls"]),
            "ejection_calls": int(res["ejection_calls"]),
            "bin_drops": int(res["bin_drops"]),
        }
        rows.append(row)
        if idx % 50 == 0 or idx == len(instances):
            h_so_far = sum(1 for r in rows if r["hit_bks"])
            bo_so_far = sum(1 for r in rows if r["proven_optimal_blind"])
            ex_so_far = sum(r["excess_bins"] for r in rows)
            print(f"  Part B progress [{idx:3d}/500]: hits={h_so_far}/{idx} blind_opt={bo_so_far}/{idx} excess=+{ex_so_far} ({time.time() - t0:.1f}s)", flush=True)

    by_class: dict[str, Any] = {}
    for cid in range(1, 11):
        sub = [r for r in rows if r["class_id"] == cid]
        tk = sum(r["bins"] for r in sub)
        tb = sum(r["published_bks"] for r in sub)
        tl = sum(r["blind_lb"] for r in sub)
        th = sum(1 for r in sub if r["hit_bks"])
        tbo = sum(1 for r in sub if r["proven_optimal_blind"])
        by_class[f"Class_{cid:02d}"] = {
            "class_id": cid,
            "suite": sub[0]["suite"],
            "W": sub[0]["W"],
            "H": sub[0]["H"],
            "n_instances": len(sub),
            "total_bins": tk,
            "total_bks": tb,
            "total_blind_lb": tl,
            "excess_bins": tk - tb,
            "total_gap_pct": 100.0 * (tk - tb) / tb,
            "bks_hits": th,
            "bks_hit_pct": 100.0 * th / len(sub),
            "blind_proven_opt": tbo,
            "blind_proven_pct": 100.0 * tbo / len(sub),
            "mean_elapsed_sec": float(np.mean([r["elapsed_sec"] for r in sub])),
        }

    by_suite: dict[str, Any] = {}
    for s in ["Berkey_Wang_1987", "Martello_Vigo_1998"]:
        sub = [r for r in rows if r["suite"] == s]
        tk = sum(r["bins"] for r in sub)
        tb = sum(r["published_bks"] for r in sub)
        th = sum(1 for r in sub if r["hit_bks"])
        tbo = sum(1 for r in sub if r["proven_optimal_blind"])
        by_suite[s] = {
            "n_instances": len(sub),
            "total_bins": tk,
            "total_bks": tb,
            "excess_bins": tk - tb,
            "total_gap_pct": 100.0 * (tk - tb) / tb,
            "bks_hits": th,
            "bks_hit_pct": 100.0 * th / len(sub),
            "blind_proven_opt": tbo,
            "blind_proven_pct": 100.0 * tbo / len(sub),
        }

    tot_k = sum(r["bins"] for r in rows)
    tot_bks = sum(r["published_bks"] for r in rows)
    tot_pub_lb = sum(r["published_lb"] for r in rows)
    tot_blb = sum(r["blind_lb"] for r in rows)
    tot_hits = sum(1 for r in rows if r["hit_bks"])
    tot_bo = sum(1 for r in rows if r["proven_optimal_blind"])
    elapsed = time.time() - t0

    overall = {
        "n_instances": len(rows),
        "total_rectangles_verified": total_rects,
        "total_overlap_pairs_verified": total_pairs_checked,
        "total_bins": tot_k,
        "total_published_bks": tot_bks,
        "total_published_lb": tot_pub_lb,
        "total_blind_lb": tot_blb,
        "excess_bins": tot_k - tot_bks,
        "total_gap_pct": 100.0 * (tot_k - tot_bks) / tot_bks,
        "mean_gap_pct": float(np.mean([r["gap_pct"] for r in rows])),
        "median_gap_pct": float(np.median([r["gap_pct"] for r in rows])),
        "bks_hits": tot_hits,
        "bks_hit_pct": 100.0 * tot_hits / len(rows),
        "blind_proven_opt": tot_bo,
        "blind_proven_pct": 100.0 * tot_bo / len(rows),
        "total_single_bin_bnb_hits": sum(r["single_bin_bnb_hits"] for r in rows),
        "total_bin_drops": sum(r["bin_drops"] for r in rows),
        "max_bin_drift": max(r["verified_drift"] for r in rows),
        "combined_500_certs_sha256": cert_hasher.hexdigest(),
        "total_elapsed_sec": elapsed,
    }

    print(f"\nPART B SUMMARY (500/500 VERIFIED, 0 OVERLAPS, 0 DRIFT):", flush=True)
    print(f"  OPT/BKS Hits : {tot_hits}/500 ({overall['bks_hit_pct']:.2f}%)", flush=True)
    print(f"  Blind Proven : {tot_bo}/500 ({overall['blind_proven_pct']:.2f}%)", flush=True)
    print(f"  Total Bins   : {tot_k} vs Published BKS {tot_bks} (+{tot_k - tot_bks}, {overall['total_gap_pct']:.4f}%)", flush=True)
    print(f"  Rectangles   : {total_rects:,} placed, {total_pairs_checked:,} overlap pairs verified, elapsed={elapsed:.1f}s", flush=True)
    for cid in range(1, 11):
        bc = by_class[f"Class_{cid:02d}"]
        print(f"  Class {cid:2d} ({bc['suite'][:6]}): {bc['bks_hits']:2d}/50 ({bc['bks_hit_pct']:6.2f}%) blind={bc['blind_proven_opt']:2d}/50 bins={bc['total_bins']:4d}/{bc['total_bks']:4d} (+{bc['excess_bins']})", flush=True)

    return {
        "overall": overall,
        "by_suite": by_suite,
        "by_class": by_class,
        "instances": rows,
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    instances = manifest["instances"]
    assert len(instances) == 500

    part_a = run_part_a(instances)
    (RESULTS_DIR / "bpp2d_ablation_2000.json").write_text(json.dumps(part_a, indent=2), encoding="utf-8")

    part_b = run_part_b(instances)
    (RESULTS_DIR / "bpp2d_push_all_500.json").write_text(json.dumps(part_b, indent=2), encoding="utf-8")
    print("ALL DONE: bpp2d_ablation_2000.json + bpp2d_push_all_500.json + 500/500 verified certs written.", flush=True)


if __name__ == "__main__":
    main()
