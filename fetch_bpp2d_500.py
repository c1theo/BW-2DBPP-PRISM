"""Fetch verbatim ALL 500 official Berkey-Wang (1987, Classes I..VI, 300 instances)
and Martello-Vigo (1998, Classes VII..X, 200 instances) 2D Orthogonal Fixed-Orientation
Bin Packing (2D-BPP|O|F) benchmarks plus verbatim reference BKS/LB table from
fontanf/packingsolver, write strictly blind .bpp2d inputs (ZERO BKS/OPT strings),
and SHA-256 pin everything in official_data/manifest_bpp2d_500_sha256.json.
"""

from __future__ import annotations

import concurrent.futures
import csv
import hashlib
import io
import json
import pathlib
import urllib.request
from typing import Any

BASE = pathlib.Path(__file__).resolve().parent
DATA_DIR = BASE / "official_data"
RAW_DIR = DATA_DIR / "raw"
BLIND_DIR = DATA_DIR / "blind"
MANIFEST_PATH = DATA_DIR / "manifest_bpp2d_500_sha256.json"

REPO_RAW = "https://raw.githubusercontent.com/fontanf/packingsolver/master/data/rectangle"
REF_CSV_URL = f"{REPO_RAW}/data_bin_packing_oriented.csv"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def download_bytes(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "BW-2DBPP-PRISM/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read()


def parse_packingsolver_instance(bins_bytes: bytes, items_bytes: bytes) -> tuple[int, int, list[tuple[int, int]]]:
    bins_rows = list(csv.DictReader(io.StringIO(bins_bytes.decode("utf-8"))))
    assert len(bins_rows) >= 1
    W = int(bins_rows[0]["WIDTH"])
    H = int(bins_rows[0]["HEIGHT"])
    items: list[tuple[int, int]] = []
    for row in csv.DictReader(io.StringIO(items_bytes.decode("utf-8"))):
        w = int(row["WIDTH"])
        h = int(row["HEIGHT"])
        copies = int(row.get("COPIES", 1) or 1)
        for _ in range(copies):
            items.append((w, h))
    return W, H, items


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    BLIND_DIR.mkdir(parents=True, exist_ok=True)

    ref_path = RAW_DIR / "data_bin_packing_oriented.csv"
    if not ref_path.exists():
        ref_bytes = download_bytes(REF_CSV_URL)
        ref_path.write_bytes(ref_bytes)
    else:
        ref_bytes = ref_path.read_bytes()
    ref_sha = sha256_bytes(ref_bytes)

    # Parse all 500 individual berkey1987/Class_01..06 and martello1998/Class_07..10 rows
    targets: list[dict[str, Any]] = []
    for row in csv.DictReader(io.StringIO(ref_bytes.decode("utf-8"))):
        p = (row.get("Path") or "").strip()
        if not p:
            continue
        if not (p.startswith("berkey1987/Class_") or p.startswith("martello1998/Class_")):
            continue
        # Individual instance paths have 3 underscore-separated suffix fields: Class_XX.2bp_<n>_<idx>
        stem = p.split("/", 1)[1]
        parts = stem.split("_")
        if len(parts) != 4:
            continue
        cls_num = int(parts[1].split(".")[0])
        n_expected = int(parts[2])
        inst_idx = int(parts[3])
        bks = int(row["Best known solution value"])
        lb = int(row["Best known bound"])
        suite = "Berkey_Wang_1987" if cls_num <= 6 else "Martello_Vigo_1998"
        clean_name = f"C{cls_num:02d}_n{n_expected:03d}_{inst_idx:02d}"
        targets.append({
            "name": clean_name,
            "upstream_path": p,
            "suite": suite,
            "class_id": cls_num,
            "n_expected": n_expected,
            "instance_idx": inst_idx,
            "published_bks": bks,
            "published_lb": lb,
            "proven_optimal_published": bool(bks == lb),
        })

    assert len(targets) == 500, f"Expected 500 canonical instances, parsed {len(targets)}"
    targets.sort(key=lambda x: (x["class_id"], x["n_expected"], x["instance_idx"]))

    def _fetch_one(t: dict[str, Any]) -> dict[str, Any]:
        up = t["upstream_path"]
        nm = t["name"]
        b_file = RAW_DIR / f"{nm}_bins.csv"
        i_file = RAW_DIR / f"{nm}_items.csv"
        if not b_file.exists():
            b_bytes = download_bytes(f"{REPO_RAW}/{up}_bins.csv")
            b_file.write_bytes(b_bytes)
        else:
            b_bytes = b_file.read_bytes()
        if not i_file.exists():
            i_bytes = download_bytes(f"{REPO_RAW}/{up}_items.csv")
            i_file.write_bytes(i_bytes)
        else:
            i_bytes = i_file.read_bytes()

        W, H, items = parse_packingsolver_instance(b_bytes, i_bytes)
        assert len(items) == t["n_expected"], f"{nm}: {len(items)} != {t['n_expected']}"
        total_area = sum(w * h for w, h in items)
        area_lb = (total_area + W * H - 1) // (W * H)

        # Strictly blind input: ONLY W H n and n lines of w_i h_i (ZERO BKS/OPT metadata!)
        blind_lines = [f"{W} {H} {len(items)}"] + [f"{w} {h}" for w, h in items]
        blind_bytes = ("\n".join(blind_lines) + "\n").encode("utf-8")
        blind_file = BLIND_DIR / f"{nm}.bpp2d"
        blind_file.write_bytes(blind_bytes)

        return {
            "name": nm,
            "upstream_path": up,
            "suite": t["suite"],
            "class_id": t["class_id"],
            "n": len(items),
            "W": W,
            "H": H,
            "area_lb": area_lb,
            "published_bks": t["published_bks"],
            "published_lb": t["published_lb"],
            "proven_optimal_published": t["proven_optimal_published"],
            "raw_bins_file": f"official_data/raw/{nm}_bins.csv",
            "raw_bins_sha256": sha256_bytes(b_bytes),
            "raw_items_file": f"official_data/raw/{nm}_items.csv",
            "raw_items_sha256": sha256_bytes(i_bytes),
            "blind_file": f"official_data/blind/{nm}.bpp2d",
            "blind_bytes": len(blind_bytes),
            "blind_sha256": sha256_bytes(blind_bytes),
        }

    rows: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        for i, rec in enumerate(ex.map(_fetch_one, targets), 1):
            rows.append(rec)
            if i % 100 == 0 or i == 500:
                print(f"  Fetched & pinned {i}/500 instances...", flush=True)

    rows.sort(key=lambda x: (x["class_id"], x["n"], x["name"]))
    tot_bks = sum(r["published_bks"] for r in rows)
    tot_lb = sum(r["published_lb"] for r in rows)
    tot_proven = sum(1 for r in rows if r["proven_optimal_published"])

    manifest = {
        "benchmark": "Official 500-Instance 2D Orthogonal Fixed-Orientation Bin Packing (2D-BPP|O|F): Berkey & Wang (1987, Classes I..VI, 300) + Martello & Vigo (1998, Classes VII..X, 200)",
        "upstream_source": "https://github.com/fontanf/packingsolver/tree/master/data/rectangle",
        "ref_csv_file": "official_data/raw/data_bin_packing_oriented.csv",
        "ref_csv_sha256": ref_sha,
        "n_instances": len(rows),
        "total_published_bks_bins": tot_bks,
        "total_published_lb_bins": tot_lb,
        "published_proven_optimal_count": tot_proven,
        "instances": rows,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"FETCH_BPP2D_500 OK: 500 instances pinned (total_bks={tot_bks}, total_lb={tot_lb}, proven_opt={tot_proven}/500)")


if __name__ == "__main__":
    main()
