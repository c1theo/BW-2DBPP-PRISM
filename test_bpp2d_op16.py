"""Zero-trust OP-16 hostile verification suite for BW-2DBPP-PRISM across ALL 500
official Berkey-Wang (1987) and Martello-Vigo (1998) 2D-BPP|O|F benchmarks.
Strictly generic hygiene checks only; zero hardcoded local paths.
"""

from __future__ import annotations

import copy
import hashlib
import json
import pathlib
import re
import subprocess
import tempfile

import numpy as np
import pytest
from scipy.stats import wilcoxon

import verify_bpp2d

BASE = pathlib.Path(__file__).resolve().parent
DATA_DIR = BASE / "official_data"
BLIND_DIR = DATA_DIR / "blind"
MANIFEST_PATH = DATA_DIR / "manifest_bpp2d_500_sha256.json"
RESULTS_DIR = BASE / "results"
CERTS_DIR = RESULTS_DIR / "certs"
CPP_SRC = BASE / "bw_bpp2d_prism.cpp"


def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_1_manifest_and_blind_isolation() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert sha256_file(BASE / manifest["ref_csv_file"]) == manifest["ref_csv_sha256"]
    instances = manifest["instances"]
    assert len(instances) == 500
    forbidden_tokens = ("BKS", "OPT", "OPTIMAL", "PUBLISHED", "BOUND")

    for inst in instances:
        rb = BASE / inst["raw_bins_file"]
        ri = BASE / inst["raw_items_file"]
        bp = BASE / inst["blind_file"]
        assert rb.exists() and ri.exists() and bp.exists()
        assert sha256_file(rb) == inst["raw_bins_sha256"]
        assert sha256_file(ri) == inst["raw_items_sha256"]
        assert sha256_file(bp) == inst["blind_sha256"]

        txt = bp.read_text(encoding="utf-8")
        upper = txt.upper()
        for tok in forbidden_tokens:
            assert tok not in upper, f"Leakage token {tok} in {bp.name}"
        W, H, items = verify_bpp2d.load_blind_bpp2d(bp)
        assert W == inst["W"] and H == inst["H"] and len(items) == inst["n"]


def test_2_cleanroom_cpp20_build_and_selftest() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp_exe = pathlib.Path(td) / "bw_bpp2d_prism_test.exe"
        cmd_build = [
            "g++",
            "-O3",
            "-march=native",
            "-fopenmp",
            "-std=c++20",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-o",
            str(tmp_exe),
            str(CPP_SRC),
        ]
        res_b = subprocess.run(cmd_build, capture_output=True, text=True, check=False)
        assert res_b.returncode == 0, f"Build failed:\n{res_b.stderr}"

        res_st = subprocess.run([str(tmp_exe), "--self-test"], capture_output=True, text=True, check=False)
        assert res_st.returncode == 0, f"Self-test failed:\n{res_st.stderr}\n{res_st.stdout}"
        assert "SELF_TEST PASS:" in res_st.stdout
        assert "max_drift=0" in res_st.stdout

        blind_p = BLIND_DIR / "C01_n020_01.bpp2d"
        for arm in ["BottomLeft_Decreasing", "MaxRects_Greedy", "ILS_Order_Abl", "BW_2DBPP_PRISM"]:
            out_cert = pathlib.Path(td) / f"smoke_{arm}.json"
            res_run = subprocess.run(
                [
                    str(tmp_exe),
                    "--input",
                    str(blind_p),
                    "--mode",
                    arm,
                    "--time",
                    "0.05",
                    "--threads",
                    "1",
                    "--seed",
                    "42",
                    "--out-json",
                    str(out_cert),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            assert res_run.returncode == 0, f"Arm {arm} failed: {res_run.stderr}"
            cert_obj = json.loads(out_cert.read_text(encoding="utf-8"))
            ver = verify_bpp2d.verify_certificate(blind_p, cert_obj, published_lb=8, proven_opt=8)
            assert ver["valid"] and ver["drift"] == 0


def test_3_verifier_hostile_negative_controls() -> None:
    blind_p = BLIND_DIR / "C01_n020_01.bpp2d"
    cert_p = CERTS_DIR / "C01_n020_01.bpp2d.json"
    base_cert = json.loads(cert_p.read_text(encoding="utf-8"))
    W, H, items = verify_bpp2d.load_blind_bpp2d(blind_p)
    assert verify_bpp2d.verify_certificate(blind_p, base_cert, published_lb=8, proven_opt=8)["valid"]

    # Find a bin with at least 2 items for overlap mutation
    by_bin: dict[int, list[int]] = {}
    for idx, pl in enumerate(base_cert["placements"]):
        by_bin.setdefault(pl[1], []).append(idx)
    pair_idxs = next(v for v in by_bin.values() if len(v) >= 2)

    hostile: list[tuple[str, dict, int | None, int | None]] = []

    c1 = copy.deepcopy(base_cert); c1["bins"] += 1
    hostile.append(("bin_drift_plus_1", c1, None, None))

    c2 = copy.deepcopy(base_cert); c2["bins"] -= 1
    hostile.append(("bin_drift_minus_1", c2, None, None))

    c3 = copy.deepcopy(base_cert); del c3["placements"]
    hostile.append(("missing_placements", c3, None, None))

    c4 = copy.deepcopy(base_cert); del c4["bins"]
    hostile.append(("missing_bins", c4, None, None))

    c5 = copy.deepcopy(base_cert); c5["placements"] = c5["placements"][:-1]
    hostile.append(("missing_item", c5, None, None))

    c6 = copy.deepcopy(base_cert); c6["placements"][1][0] = c6["placements"][0][0]
    hostile.append(("duplicate_item_id", c6, None, None))

    c7 = copy.deepcopy(base_cert); c7["placements"][0][0] = len(items)
    hostile.append(("out_of_range_item_id", c7, None, None))

    c8 = copy.deepcopy(base_cert); c8["placements"][0][1] = base_cert["bins"]
    hostile.append(("out_of_range_bin_id", c8, None, None))

    c9 = copy.deepcopy(base_cert); c9["placements"][0][2] = -1
    hostile.append(("negative_x_boundary", c9, None, None))

    c10 = copy.deepcopy(base_cert)
    iid0 = c10["placements"][0][0]
    c10["placements"][0][2] = W - items[iid0][0] + 1
    hostile.append(("right_x_overflow", c10, None, None))

    c11 = copy.deepcopy(base_cert)
    c11["placements"][0][3] = H - items[iid0][1] + 1
    hostile.append(("top_y_overflow", c11, None, None))

    c12 = copy.deepcopy(base_cert)
    ia, ib = pair_idxs[0], pair_idxs[1]
    c12["placements"][ib][2] = c12["placements"][ia][2]
    c12["placements"][ib][3] = c12["placements"][ia][3]
    hostile.append(("deliberate_2d_overlap", c12, None, None))

    c13 = copy.deepcopy(base_cert); c13["placements"][0][2] = True
    hostile.append(("bool_coordinate", c13, None, None))

    c14 = copy.deepcopy(base_cert); c14["blind_lb"] = base_cert["bins"] + 1
    hostile.append(("unsound_blind_lb", c14, None, None))

    c15 = copy.deepcopy(base_cert)
    hostile.append(("impossible_lb_beat", c15, base_cert["bins"] + 1, None))

    assert len(hostile) == 15
    for label, bad_cert, p_lb, p_opt in hostile:
        with pytest.raises(ValueError, match=r".+"):
            verify_bpp2d.verify_certificate(blind_p, bad_cert, published_lb=p_lb, proven_opt=p_opt)


def test_4_all_500_certs_replay_and_ablation_parity() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    part_a = json.loads((RESULTS_DIR / "bpp2d_ablation_2000.json").read_text(encoding="utf-8"))
    part_b = json.loads((RESULTS_DIR / "bpp2d_push_all_500.json").read_text(encoding="utf-8"))
    summary = json.loads((RESULTS_DIR / "bpp2d_prism_summary.json").read_text(encoding="utf-8"))

    assert len(part_b["instances"]) == 500
    m_map = {x["name"]: x for x in manifest["instances"]}
    hasher = hashlib.sha256()
    tot_bins = 0
    hits = 0

    for row in part_b["instances"]:
        nm = row["name"]
        inst = m_map[nm]
        blind_p = BLIND_DIR / f"{nm}.bpp2d"
        cert_p = CERTS_DIR / f"{nm}.bpp2d.json"
        assert cert_p.exists()
        csha = sha256_file(cert_p)
        assert csha == row["cert_sha256"]
        hasher.update(f"{nm}:{csha}\n".encode("utf-8"))

        cert_obj = json.loads(cert_p.read_text(encoding="utf-8"))
        ver = verify_bpp2d.verify_certificate(
            blind_p,
            cert_obj,
            published_lb=inst["published_lb"],
            proven_opt=inst["published_bks"] if inst["proven_optimal_published"] else None,
        )
        assert ver["valid"] and ver["drift"] == 0
        assert ver["exact_bins"] == row["bins"]
        tot_bins += ver["exact_bins"]
        if ver["exact_bins"] <= inst["published_bks"]:
            hits += 1

    assert hasher.hexdigest() == part_b["overall"]["combined_500_certs_sha256"]
    assert tot_bins == part_b["overall"]["total_bins"] == summary["part_b_push"]["overall"]["total_bins"]
    assert hits == part_b["overall"]["bks_hits"] == summary["part_b_push"]["overall"]["bks_hits"]

    # Independent Part A 2,000-run Wilcoxon replay
    records = part_a["records"]
    assert len(records) == 2000
    by_arm: dict[str, dict[str, int]] = {}
    for r in records:
        by_arm.setdefault(r["arm"], {})[r["name"]] = int(r["bins"])
    names = sorted(by_arm["BW_2DBPP_PRISM"].keys())
    assert len(names) == 500
    prism_k = np.array([by_arm["BW_2DBPP_PRISM"][nm] for nm in names], dtype=float)
    for base_arm in ["BottomLeft_Decreasing", "MaxRects_Greedy", "ILS_Order_Abl"]:
        base_k = np.array([by_arm[base_arm][nm] for nm in names], dtype=float)
        _, pval = wilcoxon(prism_k - base_k, alternative="less", zero_method="wilcox")
        assert pval < 0.01, f"Non-significant vs {base_arm}: p={pval}"
        assert abs(pval - part_a["wilcoxon_vs_prism"][base_arm]["wilcoxon_p_onesided"]) < 1e-12


def test_5_generic_cleanroom_hygiene() -> None:
    files_to_check = [
        BASE / "fetch_bpp2d_500.py",
        BASE / "verify_bpp2d.py",
        BASE / "bw_bpp2d_prism.cpp",
        BASE / "run_bpp2d_suite.py",
        BASE / "generate_bpp2d_report_and_plots.py",
        BASE / "test_bpp2d_op16.py",
        BASE / "BW_2DBPP_PRISM_PAPER.md",
        RESULTS_DIR / "bpp2d_prism_summary.json",
    ]
    abs_path_re = re.compile(r"(?i)(?:[a-z]:\\users\\|/home/[a-z0-9_.-]+/|/users/[a-z0-9_.-]+/)")
    secret_re = re.compile(r"(?:sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_-]{30,})")

    for fp in files_to_check:
        assert fp.exists(), f"Missing deliverable {fp}"
        txt = fp.read_text(encoding="utf-8")
        assert "\u2014" not in txt, f"Em dash found in {fp.name}"
        assert "\u2013" not in txt, f"En dash found in {fp.name}"
        assert abs_path_re.search(txt) is None, f"Absolute local path found in {fp.name}"
        assert secret_re.search(txt) is None, f"Secret-like token found in {fp.name}"
        if fp.suffix in (".md", ".json"):
            assert "@" not in txt, f"'@' symbol found in {fp.name}"
