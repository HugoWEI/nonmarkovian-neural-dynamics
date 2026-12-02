"""Shared case builders and paths for the consolidated recursive-elimination comparison."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
for p in (ROOT / "benchmarks" / "heom_steady_state", ROOT / "src", ROOT / "experiments" / "two_level"):
    sys.path.insert(0, str(p))
import bench, revision_checks as rc  # noqa: E402
from bench_two_level import bosonic  # noqa: E402  (same bosonic chain as the two-level study)


def build(name):
    """Return (solver, d) for a named case.  Names are stable keys used in the JSON output."""
    kind, *a = name.split(":")
    if kind == "anderson":
        nk, n = map(int, a); return bench.build(nk, n)[0], 4
    if kind == "parity":
        nk, n = map(int, a); return rc.build_ddot(nk, n, True, pair_meV=0.15, bx_meV=0.1)[::2]
    if kind == "number":
        nk, n = map(int, a); return rc.build_ddot(nk, n, True)[::2]
    if kind == "bosonic":
        lam, n = float(a[0]), int(a[1]); return bosonic(lam=lam, depth=n)
    raise KeyError(name)
