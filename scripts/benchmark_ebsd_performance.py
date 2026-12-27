"""Time the EBSD workflow end to end on synthetic and measured maps.

Why this script exists
----------------------
EBSD maps routinely hold 10^5-10^6 points, and every grain statistic sits on a
handful of neighbour, segmentation and symmetry-reduction kernels. This script
times each public step on the same map so that a change to one kernel can be
judged by measured wall time rather than by expectation, and so that results
before and after a change are directly comparable (``--output`` writes JSON).

The synthetic map is a square raster of Voronoi grains with random cubic
orientations, a fixed within-grain scatter and a small fraction of noise points;
it is fully determined by ``--size`` and ``--seed``. ``--ctf`` times a measured
map instead (any CTF PyTex reads, for example the Collins et al. child map).

Usage::

    python scripts/benchmark_ebsd_performance.py --size 200
    python scripts/benchmark_ebsd_performance.py --size 300 --output before.json
    python scripts/benchmark_ebsd_performance.py --ctf path/to/map.ctf --phase-id 2
    python scripts/benchmark_ebsd_performance.py --compare before.json after.json
"""

from __future__ import annotations

import argparse
import json
import platform
import tempfile
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

#: Operations timed, in workflow order. Each receives the shared context dict.
STEPS: tuple[str, ...] = (
    "read_ctf",
    "neighbor_pairs",
    "segment_grains",
    "kam_first_shell",
    "kam_second_shell",
    "grain_mean_orientations",
    "grain_orientation_spread",
    "grod_map",
    "gam_map",
    "boundary_network",
    "grain_graph",
    "merge_small_grains",
    "majority_smoothed",
    "remove_wild_spikes",
    "classify_csl",
    "ipf_colors",
    "json_round_trip",
)


def _write_synthetic_ctf(path: Path, size: int, seed: int) -> int:
    """A size x size cubic raster of Voronoi grains, written as a CTF file."""

    from pytex.core.orientation import matrices_to_quaternions, quaternions_to_matrices

    rng = np.random.default_rng(seed)
    grain_count = max(4, size * size // 150)
    seeds = rng.uniform(0, size, size=(grain_count, 2))
    yy, xx = np.mgrid[0:size, 0:size]
    points = np.column_stack([xx.ravel(), yy.ravel()]).astype(np.float64)
    from scipy.spatial import cKDTree

    _, owner = cKDTree(seeds).query(points)
    grain_q = rng.normal(size=(grain_count, 4))
    grain_q /= np.linalg.norm(grain_q, axis=1, keepdims=True)
    # 0.3 degree within-grain scatter about each grain's orientation.
    scatter = rng.normal(scale=np.radians(0.3) / 2, size=(points.shape[0], 3))
    small = np.column_stack([np.ones(points.shape[0]), scatter])
    small /= np.linalg.norm(small, axis=1, keepdims=True)
    matrices = quaternions_to_matrices(grain_q)[owner] @ quaternions_to_matrices(small)
    # One percent of points carry an unrelated orientation (indexing noise).
    noisy = rng.random(points.shape[0]) < 0.01
    random_q = rng.normal(size=(int(noisy.sum()), 4))
    random_q /= np.linalg.norm(random_q, axis=1, keepdims=True)
    matrices[noisy] = quaternions_to_matrices(random_q)
    quaternions = matrices_to_quaternions(matrices)
    euler = _bunge_from_matrices(quaternions_to_matrices(quaternions))
    rows = "\n".join(
        f"1\t{x:.4f}\t{y:.4f}\t8\t0\t{p1:.4f}\t{pp:.4f}\t{p2:.4f}\t0.5\t150\t200"
        for (x, y), (p1, pp, p2) in zip(points * 0.5, euler, strict=True)
    )
    path.write_text(
        "Channel Text File\nJobMode\tGrid\n"
        f"XCells\t{size}\nYCells\t{size}\nXStep\t0.5\nYStep\t0.5\n"
        "Phases\t1\n3.524;3.524;3.524\t90;90;90\tNickel\t11\t225\n"
        "Phase\tX\tY\tBands\tError\tEuler1\tEuler2\tEuler3\tMAD\tBC\tBS\n" + rows + "\n",
        encoding="utf-8",
    )
    return grain_count


def _bunge_from_matrices(matrices: np.ndarray) -> np.ndarray:
    """Bunge angles (degrees) of crystal-to-specimen matrices (g^T convention)."""

    g = np.swapaxes(matrices, 1, 2)
    phi = np.arccos(np.clip(g[:, 2, 2], -1.0, 1.0))
    phi1 = np.arctan2(g[:, 2, 0], -g[:, 2, 1])
    phi2 = np.arctan2(g[:, 0, 2], g[:, 1, 2])
    degenerate = np.abs(np.sin(phi)) < 1e-8
    phi1[degenerate] = np.arctan2(g[degenerate, 0, 1], g[degenerate, 0, 0])
    phi2[degenerate] = 0.0
    return np.degrees(np.column_stack([phi1 % (2 * np.pi), phi, phi2 % (2 * np.pi)]))


def _steps() -> dict[str, Callable[[dict[str, Any]], Any]]:
    from pytex import read_json_contract, write_json_contract
    from pytex.adapters import read_ctf
    from pytex.plotting.ipf import ipf_colors

    def load(ctx: dict[str, Any]) -> Any:
        crystal_map = read_ctf(ctx["path"]).crystal_map
        if ctx.get("phase_id") is not None:
            crystal_map = crystal_map.select_phase(ctx["phase_id"])
        ctx["map"] = crystal_map
        return len(crystal_map.orientations)

    def segment(ctx: dict[str, Any]) -> Any:
        ctx["seg"] = ctx["map"].segment_grains(max_misorientation_deg=5.0)
        return len(ctx["seg"].grains)

    def json_round_trip(ctx: dict[str, Any]) -> Any:
        target = Path(ctx["workdir"]) / "map.json"
        write_json_contract(ctx["map"], target)
        return len(read_json_contract(target).orientations)

    return {
        "read_ctf": load,
        "neighbor_pairs": lambda c: len(c["map"].neighbor_pairs()),
        "segment_grains": segment,
        "kam_first_shell": lambda c: float(
            np.nanmean(c["map"].kernel_average_misorientation_deg(threshold_deg=5.0))
        ),
        "kam_second_shell": lambda c: float(
            np.nanmean(c["map"].kernel_average_misorientation_deg(order=2, threshold_deg=5.0))
        ),
        "grain_mean_orientations": lambda c: len(c["seg"].grain_mean_orientations()),
        "grain_orientation_spread": lambda c: len(c["seg"].grain_orientation_spread_deg()),
        "grod_map": lambda c: float(np.nanmean(c["seg"].grod_map_deg())),
        "gam_map": lambda c: float(np.nanmean(c["seg"].gam_map_deg())),
        "boundary_network": lambda c: c["seg"].boundary_network().count,
        "grain_graph": lambda c: c["seg"].grain_graph().edge_count,
        "merge_small_grains": lambda c: len(c["seg"].merge_small_grains(min_size=5).grains),
        "majority_smoothed": lambda c: len(c["seg"].majority_smoothed().grains),
        "remove_wild_spikes": lambda c: len(
            c["map"].remove_wild_spikes(threshold_deg=5.0).orientations
        ),
        "classify_csl": lambda c: len(c["seg"].boundary_network().classify_csl()),
        "ipf_colors": lambda c: len(ipf_colors(c["map"].orientations)),
        "json_round_trip": json_round_trip,
    }


def run(path: Path, *, phase_id: int | None, steps: Sequence[str], repeat: int) -> dict[str, Any]:
    """Time ``steps`` on the map at ``path``; returns seconds (best of ``repeat``) per step."""

    available = _steps()
    timings: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as workdir:
        context: dict[str, Any] = {"path": path, "phase_id": phase_id, "workdir": workdir}
        for name in steps:
            best = float("inf")
            result: Any = None
            error: str | None = None
            for _ in range(repeat):
                start = time.perf_counter()
                try:
                    result = available[name](context)
                except Exception as exc:  # a benchmark records failures rather than stopping
                    error = f"{type(exc).__name__}: {exc}"[:200]
                    break
                best = min(best, time.perf_counter() - start)
            timings[name] = (
                {"error": error} if error else {"seconds": round(best, 4), "result": result}
            )
            shown = error or f"{best:9.3f} s   ({result})"
            print(f"  {name:26s} {shown}", flush=True)
        points = len(context["map"].orientations) if "map" in context else 0
    return {"points": points, "steps": timings}


def compare(before: Path, after: Path) -> None:
    """Print the per-step speed-up between two result files."""

    old = json.loads(before.read_text(encoding="utf-8"))
    new = json.loads(after.read_text(encoding="utf-8"))
    print(f"{'step':26s} {'before s':>10s} {'after s':>10s} {'speed-up':>9s}")
    for name, entry in old["steps"].items():
        later = new["steps"].get(name, {})
        if "seconds" in entry and "seconds" in later:
            ratio = entry["seconds"] / max(later["seconds"], 1e-9)
            print(f"{name:26s} {entry['seconds']:10.3f} {later['seconds']:10.3f} {ratio:8.1f}x")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--size", type=int, default=200, help="Synthetic raster edge length.")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--ctf", type=Path, help="Time a measured CTF map instead.")
    parser.add_argument("--phase-id", type=int, help="Keep one phase of the measured map.")
    parser.add_argument("--steps", nargs="*", default=list(STEPS), choices=STEPS)
    parser.add_argument("--repeat", type=int, default=1, help="Best of this many runs.")
    parser.add_argument("--output", type=Path, help="Write the timings as JSON.")
    parser.add_argument("--compare", nargs=2, type=Path, metavar=("BEFORE", "AFTER"))
    args = parser.parse_args(argv)
    if args.compare:
        compare(*args.compare)
        return 0

    import pytex

    with tempfile.TemporaryDirectory() as scratch:
        if args.ctf is not None:
            path, label = args.ctf, f"measured {args.ctf.name}"
        else:
            path = Path(scratch) / "synthetic.ctf"
            grains = _write_synthetic_ctf(path, args.size, args.seed)
            label = f"synthetic {args.size}x{args.size}, {grains} grains, seed {args.seed}"
        print(f"PyTex {pytex.__version__}: {label}")
        result = run(path, phase_id=args.phase_id, steps=args.steps, repeat=args.repeat)
    result.update(
        {
            "label": label,
            "pytex_version": pytex.__version__,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "machine": platform.machine(),
        }
    )
    if args.output is not None:
        args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
