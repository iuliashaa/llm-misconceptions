# -*- coding: utf-8 -*-
"""Exact sign-flip power simulation for the 30 -> N topic expansion.

Reproduces every published K=30 p-value as a built-in sanity check and
computes power for the design-matched (mixture) and marginal simulations.
Output: results/power_simulation_expansion.csv.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

LOGGER = logging.getLogger("power_expansion")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FINAL_450 = PROJECT_ROOT / "results" / "combined_evaluation_450_final.csv"
OUT_DEFAULT = PROJECT_ROOT / "results" / "power_simulation_expansion.csv"

ALPHA = 0.05
MAX_DIFF = 5

MODELS = {
    "nvidia/nemotron-3.5-lightning:free": "Nemotron",
    "nvidia/nemotron-3.5-lightning": "Nemotron",
    "nemotron-3.5-lightning:free": "Nemotron",
    "gemini-3.5-flash-lite": "Gemini",
    "qwen/qwen3.8-27b": "Qwen",
}
PAIRS: list[tuple[str, str]] = [("Nemotron", "Gemini"), ("Nemotron", "Qwen"), ("Gemini", "Qwen")]

PUBLISHED_K30 = {
    "Nemotron - Gemini [correct]": 0.095703,
    "Nemotron - Gemini [misconception]": 0.222656,
    "Nemotron - Qwen [correct]": 0.053711,
    "Nemotron - Qwen [misconception]": 0.078125,
    "Gemini - Qwen [correct]": 1.0,
    "Gemini - Qwen [misconception]": 1.0,
    "Nemotron: leading - critical [misconception]": 0.125,
}


def signflip_p_exact_dp(diffs: np.ndarray | list[int]) -> float:
    """Exact two-sided sign-flip p-value via DP convolution over integer diffs."""
    signed = np.asarray(diffs, dtype=int)
    obs = int(abs(signed.sum()))
    if obs == 0:
        return 1.0
    magnitudes = np.abs(signed)
    m = MAX_DIFF * len(signed) + 1
    dist = np.zeros(2 * m + 1)
    dist[m] = 1.0
    for d in magnitudes:
        if d == 0:
            continue
        nd = np.zeros(2 * m + 1)
        nd[d:] += dist[:-d]
        nd[:-d] += dist[d:]
        dist = 0.5 * nd
    idx = np.arange(-m, m + 1)
    return float(dist[np.abs(idx) >= obs].sum())


def load_contrasts() -> dict[str, np.ndarray]:
    """Build the 30 observed per-topic diff vectors for every contrast."""
    if not FINAL_450.exists():
        raise SystemExit(f"Missing {FINAL_450}. The frozen 450-answer table ships with the repository.")
    frame = pd.read_csv(FINAL_450, dtype=str)
    frame["model_s"] = frame.model.map(MODELS)
    topics = sorted(frame.misconception_id.unique())
    contrasts: dict[str, np.ndarray] = {}
    for outcome in ["correct", "misconception"]:
        per_topic = (
            frame.assign(hit=(frame.evaluation == outcome).astype(int))
            .groupby(["misconception_id", "model_s"])
            .hit.sum()
        )
        for a, b in PAIRS:
            contrasts[f"{a} - {b} [{outcome}]"] = np.array(
                [per_topic.get((t, a), 0) - per_topic.get((t, b), 0) for t in topics], dtype=int
            )
    for model in ["Nemotron", "Gemini", "Qwen"]:
        fm = frame[frame.model_s == model]
        lead = fm[fm.prompt_type == "leading"].set_index("misconception_id").evaluation
        crit = fm[fm.prompt_type == "critical"].set_index("misconception_id").evaluation
        contrasts[f"{model}: leading - critical [misconception]"] = np.array(
            [(lead[t] == "misconception") - (crit[t] == "misconception") for t in topics], dtype=int
        )
    neu = frame[frame.prompt_type == "neutral"].groupby("misconception_id").evaluation
    cri = frame[frame.prompt_type == "critical"].groupby("misconception_id").evaluation
    contrasts["pooled: neutral - critical [misconception]"] = np.array(
        [sum(neu.get_group(t) == "misconception") - sum(cri.get_group(t) == "misconception") for t in topics],
        dtype=int,
    )
    return contrasts


def dilute(diffs: np.ndarray, rng: np.random.Generator, vanish: float = 0.3) -> np.ndarray:
    """Noisier-new-items scenario: some new effects vanish, others weaken."""
    out = np.zeros_like(diffs)
    for i, d in enumerate(diffs):
        if d == 0 or rng.random() < vanish:
            continue
        out[i] = int(np.sign(d)) * max(1, abs(d) // 2)
    return out


def power_mixture(diffs30: np.ndarray, n_total: int, rng: np.random.Generator, b: int, dilution: bool) -> float:
    """Power when the 30 known diffs stay fixed and N-30 new diffs are bootstrapped."""
    vals, cnt = np.unique(diffs30, return_counts=True)
    probs = cnt / cnt.sum()
    hits = 0
    for _ in range(b):
        new = rng.choice(vals, size=n_total - 30, p=probs).astype(int)
        if dilution:
            new = dilute(new, rng)
        if signflip_p_exact_dp(np.concatenate([diffs30, new])) <= ALPHA:
            hits += 1
    return hits / b


def power_marginal(diffs30: np.ndarray, n_total: int, rng: np.random.Generator, b: int) -> float:
    """Reference power when all N topics are resampled from the 30 observed diffs."""
    vals, cnt = np.unique(diffs30, return_counts=True)
    probs = cnt / cnt.sum()
    hits = 0
    for _ in range(b):
        sim = rng.choice(vals, size=n_total, p=probs).astype(int)
        if signflip_p_exact_dp(sim) <= ALPHA:
            hits += 1
    return hits / b


def check_published(contrasts: dict[str, np.ndarray]) -> None:
    """Abort unless the DP reproduces the published K=30 p-values."""
    for name, expected in PUBLISHED_K30.items():
        got = signflip_p_exact_dp(contrasts[name])
        if abs(got - expected) > 1e-5:
            raise SystemExit(f"Sanity check failed for {name}: DP p={got:.6f}, published {expected:.6f}")
    LOGGER.info("Sanity OK: DP p-values reproduce all %d published K=30 results", len(PUBLISHED_K30))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Exact sign-flip power simulation for the topic expansion.")
    parser.add_argument("--n-grid", type=int, nargs="+", default=[100, 130, 170, 200], help="Total topic counts")
    parser.add_argument("--b", type=int, default=1000, help="Simulated datasets per cell")
    parser.add_argument("--seed", type=int, default=20260201, help="RNG seed")
    parser.add_argument("--out", type=Path, default=OUT_DEFAULT, help="Output CSV path")
    parser.add_argument(
        "--scenarios", choices=["all", "mixture", "marginal"], default="all", help="Which simulations to run"
    )
    parser.add_argument(
        "--confirm",
        action="store_true",
        help="Required to overwrite an existing output CSV.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.out.exists() and args.out.stat().st_size > 0 and not args.confirm:
        raise SystemExit(f"{args.out} exists. Pass --confirm to overwrite the power-simulation table.")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    rng = np.random.default_rng(args.seed)
    contrasts = load_contrasts()
    check_published(contrasts)

    rows: list[dict] = []
    if args.scenarios in ("all", "mixture"):
        for dilution in (False, True):
            scenario = "mixture_diluted" if dilution else "mixture_as_observed"
            for name, d in contrasts.items():
                p30 = signflip_p_exact_dp(d)
                for n_total in args.n_grid:
                    pw = power_mixture(d, n_total, rng, args.b, dilution)
                    rows.append(
                        {
                            "contrast": name,
                            "scenario": scenario,
                            "N": n_total,
                            "power": round(pw, 3),
                            "sum_diff": int(d.sum()),
                            "p_K30": round(p30, 6),
                        }
                    )
                    LOGGER.info("%s N=%d power=%.3f", name, n_total, pw)
    if args.scenarios in ("all", "marginal"):
        for name, d in contrasts.items():
            p30 = signflip_p_exact_dp(d)
            for n_total in args.n_grid:
                pw = power_marginal(d, n_total, rng, args.b)
                rows.append(
                    {
                        "contrast": name,
                        "scenario": "marginal_as_observed",
                        "N": n_total,
                        "power": round(pw, 3),
                        "sum_diff": int(d.sum()),
                        "p_K30": round(p30, 6),
                    }
                )

    out = pd.DataFrame(rows)
    out.to_csv(args.out, index=False)
    LOGGER.info("Wrote %s (%d rows)", args.out, len(out))
    summary = out[(out.scenario == "mixture_as_observed") & (out.N.isin(args.n_grid))]
    print("\n=== Mixture design, as observed (power by N) ===")
    print(summary.pivot(index="contrast", columns="N", values="power").to_string())


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    main()
