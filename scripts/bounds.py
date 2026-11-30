"""Exact (Clopper-Pearson) bounds on every success rate -> results/bounds.csv, bounds_per_task.csv.

usage (from the repo root): python scripts/bounds.py
Reads only the committed results/summary.csv, swapped_goal.csv and per_task.csv, so it runs on
a fresh clone. Standard library only (no scipy): exact binomial tails solved by bisection.

What a bound means here: if each episode succeeds independently with probability p, then
"p >= lower" fails to hold in at most 5% of repeats of the whole experiment. The 10 start
states per task are LIBERO's first 10 fixed ones, so p is the success rate over those start
states (plus the policy's own sampling noise), not over every possible scene.
"""
import csv
from math import comb
from pathlib import Path

RES = Path("results")
ALPHA = 0.05  # one-sided: each bound alone holds with 95% confidence


def binom_cdf(k, n, p):
    """P(X <= k) for X ~ Binomial(n, p)."""
    return sum(comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k + 1))


def _bisect(too_low, iters=60):
    """Largest p in [0, 1] with too_low(p) true (too_low must be true at 0 and switch once)."""
    lo, hi = 0.0, 1.0
    for _ in range(iters):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if too_low(mid) else (lo, mid)
    return lo


def cp_lower(k, n, alpha=ALPHA):
    """One-sided Clopper-Pearson lower bound: smallest p with P(X >= k | p) >= alpha."""
    if k == 0:
        return 0.0
    return _bisect(lambda p: 1 - binom_cdf(k - 1, n, p) < alpha)


def cp_upper(k, n, alpha=ALPHA):
    """One-sided Clopper-Pearson upper bound: largest p with P(X <= k | p) >= alpha."""
    if k == n:
        return 1.0
    return _bisect(lambda p: binom_cdf(k, n, p) > alpha)


def self_check():
    # Closed forms: 0/n -> upper = 1 - alpha^(1/n); n/n -> lower = alpha^(1/n).
    for n in (10, 100):
        assert abs(cp_upper(0, n) - (1 - ALPHA ** (1 / n))) < 1e-9
        assert abs(cp_lower(n, n) - ALPHA ** (1 / n)) < 1e-9
    # Symmetry: lower(k) = 1 - upper(n - k).
    assert abs(cp_lower(74, 100) - (1 - cp_upper(26, 100))) < 1e-9


def row(label, k, n, m):
    """Bounds for k/n: one-sided 95%, two-sided 95%, and Bonferroni-simultaneous over m rates."""
    pct = lambda x: round(100 * x, 1)
    return {
        "condition": label,
        "k": k,
        "n": n,
        "success_pct": pct(k / n),
        "lower95_1sided": pct(cp_lower(k, n)),
        "upper95_1sided": pct(cp_upper(k, n)),
        "ci95_low": pct(cp_lower(k, n, ALPHA / 2)),
        "ci95_high": pct(cp_upper(k, n, ALPHA / 2)),
        "lower_simultaneous": pct(cp_lower(k, n, ALPHA / m)),
        "upper_simultaneous": pct(cp_upper(k, n, ALPHA / m)),
        "n_simultaneous": m,
    }


def read(name):
    with open(RES / name, newline="") as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with open(RES / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    self_check()

    # Condition level: 5 conditions on the scene's task + the told task in the goal-check re-run.
    rates = [(r["condition"], int(r["k"]), int(r["n"])) for r in read("summary.csv")]
    told = next(r for r in read("swapped_goal.csv") if r["scene_task"] == "all")
    rates.append(("swapped_told_task_done", int(told["k_new_task_done"]), int(told["n"])))
    cond_rows = [row(lbl, k, n, len(rates)) for lbl, k, n in rates]
    write("bounds.csv", cond_rows)

    # Per task (10 episodes each): wide, so kept out of the headline.
    tasks = read("per_task.csv")
    task_rows = []
    for r in tasks:
        b = row(r["condition"], int(r["k"]), int(r["n"]), len(tasks))
        task_rows.append({"condition": b.pop("condition"), "task_id": r["task_id"], **b})
    write("bounds_per_task.csv", task_rows)

    print(f"{'condition':24s} {'k/n':>7s} {'observed':>9s} {'>= (95%)':>9s} {'<= (95%)':>9s}"
          f" {'all-at-once':>14s}")
    for b in cond_rows:
        print(f"{b['condition']:24s} {b['k']:>3d}/{b['n']:<3d} {b['success_pct']:8.1f}%"
              f" {b['lower95_1sided']:8.1f}% {b['upper95_1sided']:8.1f}%"
              f"   {b['lower_simultaneous']:.1f}-{b['upper_simultaneous']:.1f}%")


if __name__ == "__main__":
    main()
