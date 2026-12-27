"""Independent zero-shared-code exact integer geometric verifier for 2D Orthogonal
Fixed-Orientation Bin Packing (2D-BPP|O|F) coordinate certificates (.bpp2d.json).

Verifies from scratch directly against the strictly blind .bpp2d input:
  1. Exact JSON schema ('bins', 'n', 'W', 'H', 'placements') and exact int types (not bool).
  2. Exact bijection of items {0, ..., n-1}: every item placed once, zero missing/duplicates.
  3. Exact bin indices in [0, bins - 1] with exact bin count (no empty/out-of-range bins).
  4. Exact fixed-orientation boundary containment: 0 <= x, x + w_i <= W, 0 <= y, y + h_i <= H.
  5. Exact pairwise zero overlap inside every bin.
  6. Sound blind_lb <= bins, and zero impossible beats against published_lb / proven_opt.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_blind_bpp2d(path: Path) -> tuple[int, int, list[tuple[int, int]]]:
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    W, H, n = map(int, lines[0].split())
    if len(lines) != n + 1:
        raise ValueError(f"Line count mismatch in {path}: {len(lines)} != {n + 1}")
    items: list[tuple[int, int]] = []
    for k in range(1, n + 1):
        w, h = map(int, lines[k].split())
        if w <= 0 or h <= 0 or w > W or h > H:
            raise ValueError(f"Invalid item dimensions ({w}, {h}) for bin ({W}, {H})")
        items.append((w, h))
    return W, H, items


def _check_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"Field '{name}' must be exact int, got {type(val).__name__}")
    return val


def verify_certificate(
    blind_path: Path,
    cert: dict[str, Any],
    published_lb: int | None = None,
    proven_opt: int | None = None,
) -> dict[str, Any]:
    W, H, items = load_blind_bpp2d(blind_path)
    n = len(items)

    if not isinstance(cert, dict):
        raise ValueError("Certificate must be a JSON object")
    for req in ("bins", "placements"):
        if req not in cert:
            raise ValueError(f"Certificate missing required key '{req}'")

    claimed_bins = _check_int(cert["bins"], "bins")
    if claimed_bins <= 0 or claimed_bins > n:
        raise ValueError(f"Invalid claimed bins: {claimed_bins} for n={n}")
    if "n" in cert and _check_int(cert["n"], "n") != n:
        raise ValueError(f"Dimension n mismatch: {cert['n']} != {n}")
    if "W" in cert and _check_int(cert["W"], "W") != W:
        raise ValueError(f"Bin width W mismatch: {cert['W']} != {W}")
    if "H" in cert and _check_int(cert["H"], "H") != H:
        raise ValueError(f"Bin height H mismatch: {cert['H']} != {H}")

    placements = cert["placements"]
    if not isinstance(placements, list) or len(placements) != n:
        raise ValueError(f"Placements length mismatch: expected {n}")

    seen = [False] * n
    bins_items: dict[int, list[tuple[int, int, int, int, int]]] = {}
    for idx, pl in enumerate(placements):
        if not isinstance(pl, list) or len(pl) != 4:
            raise ValueError(f"Placement {idx} must be [item_id, bin_id, x, y]")
        item_id = _check_int(pl[0], "item_id")
        bin_id = _check_int(pl[1], "bin_id")
        x = _check_int(pl[2], "x")
        y = _check_int(pl[3], "y")
        if item_id < 0 or item_id >= n:
            raise ValueError(f"Out-of-range item_id: {item_id}")
        if seen[item_id]:
            raise ValueError(f"Duplicate item_id: {item_id}")
        seen[item_id] = True
        if bin_id < 0 or bin_id >= claimed_bins:
            raise ValueError(f"Out-of-range bin_id {bin_id} for claimed bins={claimed_bins}")

        w, h = items[item_id]
        if x < 0 or y < 0 or x + w > W or y + h > H:
            raise ValueError(
                f"Boundary violation for item {item_id} ({w}x{h}) at ({x},{y}) in bin ({W}x{H})"
            )
        bins_items.setdefault(bin_id, []).append((item_id, x, y, x + w, y + h))

    if not all(seen):
        raise ValueError("Missing item(s) in placements")

    exact_bins = len(bins_items)
    if exact_bins != claimed_bins:
        raise ValueError(f"Bin count drift: exact non-empty bins={exact_bins} vs claimed={claimed_bins}")

    # Exhaustive exact integer overlap verification inside every bin
    pairs_checked = 0
    for b_id, rects in bins_items.items():
        m = len(rects)
        for a in range(m):
            ia, x1a, y1a, x2a, y2a = rects[a]
            for b in range(a + 1, m):
                ib, x1b, y1b, x2b, y2b = rects[b]
                pairs_checked += 1
                if x1a < x2b and x1b < x2a and y1a < y2b and y1b < y2a:
                    raise ValueError(
                        f"Overlap in bin {b_id}: item {ia} [{x1a},{x2a}]x[{y1a},{y2a}] "
                        f"vs item {ib} [{x1b},{x2b}]x[{y1b},{y2b}]"
                    )

    if "blind_lb" in cert and cert["blind_lb"] is not None:
        blb = _check_int(cert["blind_lb"], "blind_lb")
        if blb > exact_bins:
            raise ValueError(f"Unsound blind_lb > exact_bins: {blb} > {exact_bins}")

    if published_lb is not None and exact_bins < published_lb:
        raise ValueError(f"Impossible published LB beat: {exact_bins} < {published_lb}")
    if proven_opt is not None and exact_bins < proven_opt:
        raise ValueError(f"Impossible proven OPT beat: {exact_bins} < {proven_opt}")

    return {
        "valid": True,
        "n": n,
        "exact_bins": exact_bins,
        "drift": abs(exact_bins - claimed_bins),
        "pairs_checked": pairs_checked,
    }


def main() -> int:
    import sys
    if len(sys.argv) != 3:
        print("Usage: verify_bpp2d.py <blind.bpp2d> <cert.bpp2d.json>")
        return 2
    res = verify_certificate(
        Path(sys.argv[1]),
        json.loads(Path(sys.argv[2]).read_text(encoding="utf-8")),
    )
    print(json.dumps(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
