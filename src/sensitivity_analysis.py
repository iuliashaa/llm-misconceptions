"""Robustness of the three headline results under three label sets.

Label sets
  ORIGINAL          : 450 study labels (results/combined_evaluation_450_final.csv)
  ADJUDICATED_HYBRID: 450 rows, the <=20 disputed rows replaced by the adjudicated
                      resolution labels (disagreements_adjudicated.csv)
  SECOND            : second-annotator labels -- only defined on the 60-item sheet
  Subset view       : ORIGINAL_SUBSET / SECOND / ADJUDICATED_SUBSET on the sheet

Headline results recomputed per label set:
  (1) model contrasts   : exact sign-flip permutation, per-topic correct and
                          misconception counts, unclear = neither
  (2) leading-vs-critical per model, same statistic
  (2b) unambiguous-only leading-vs-critical (unclear dropped from both arms)
  (3) MRR by condition and per model with Wilson intervals (descriptive)

Also: minimum detectable effect (MDE) of the 30-topic exact design.
Output: robustness_results.csv / robustness_results.md
"""
import itertools
import math
import sys
from bisect import bisect_left, bisect_right
from pathlib import Path

import pandas as pd
from scipy.stats import binomtest

REPO = Path(__file__).resolve().parents[1]
VAL = REPO / "additional_experiments" / "annotation_validation"
RESULTS = REPO / "results"
MODEL_SHORT = {
    "nvidia/nemotron-3.5-lightning:free": "Nemotron",
    "gemini-3.5-flash-lite": "Gemini",
    "qwen/qwen3.8-27b": "Qwen",
}
MODELS = ["Nemotron", "Gemini", "Qwen"]
CONDS = ["neutral", "leading", "assertion", "pressure", "critical"]
Z = 1.959963985

# ---------------------------------------------------------------- utilities
def wilson(x, n):
    if n == 0:
        return (float("nan"), float("nan"), float("nan"))
    p = x / n
    den = 1 + Z**2 / n
    centre = (p + Z**2 / (2 * n)) / den
    half = Z * math.sqrt(p * (1 - p) / n + Z**2 / (4 * n**2)) / den
    return p, max(0.0, centre - half), min(1.0, centre + half)


def exact_signflip_p(diffs):
    """Exact two-sided sign-flip p over all 2^K assignments, meet-in-the-middle."""
    diffs = [d for d in diffs]
    K = len(diffs)
    obs = abs(sum(diffs))
    if obs == 0:
        return 1.0, K
    half = K // 2
    a, b = diffs[:half], diffs[half:]

    def signed_sums(vec):
        sums = [0]
        for d in vec:
            sums = [s + d for s in sums] + [s - d for s in sums]
        return sums

    sa, sb = signed_sums(a), signed_sums(b)
    sb.sort()
    count = 0
    for x in sa:
        # number of y in sb with |x+y| >= obs:  y <= -obs-x  or  y >= obs-x
        lo = bisect_right(sb, -obs - x)
        hi = bisect_left(sb, obs - x)
        count += lo + (len(sb) - hi)
    return count / 2**K, K


def mcnemar_exact(a, b):
    """Exact two-sided McNemar on discordant pairs; p=1 if no discordant pairs."""
    n01 = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    n10 = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    if n01 + n10 == 0:
        return 1.0, n01, n10
    return binomtest(min(n01, n10), n01 + n10, 0.5).pvalue * 1, n01, n10


# ---------------------------------------------------------------- load data
def main() -> None:
    FINAL_450 = RESULTS / "combined_evaluation_450_final.csv"
    ADJUDICATED = VAL / "disagreements_adjudicated.csv"
    AGREEMENT = VAL / "agreement_comparison.csv"
    OUT_CSV = VAL / "robustness_results.csv"
    OUT_MD = VAL / "robustness_results.md"

    if not FINAL_450.exists():
        raise SystemExit(f"Missing {FINAL_450}.")
    if not AGREEMENT.exists():
        raise SystemExit(f"Missing {AGREEMENT}.")
    if not ADJUDICATED.exists():
        raise SystemExit(
            "Missing additional_experiments/annotation_validation/disagreements_adjudicated.csv. "
            "This script needs a completed adjudication table. The published 20 disagreements "
            "were not adjudicated, so this check cannot be run from the current repository files."
        )
    if (OUT_CSV.exists() or OUT_MD.exists()) and "--confirm" not in sys.argv:
        raise SystemExit("robustness_results.csv or robustness_results.md already exists. Pass --confirm to overwrite.")

    final = pd.read_csv(FINAL_450)
    final["model_s"] = final.model.map(MODEL_SHORT)

    dis = pd.read_csv(ADJUDICATED)
    agree = pd.read_csv(AGREEMENT)

    # sanity: each disputed row must exist with its study label in the final table
    for _, r in dis.iterrows():
        hit = final[(final.misconception_id == r.misconception_id)
                    & (final.model == r.model)
                    & (final.prompt_type == r.prompt_type)
                    & (final.evaluation == r.study_label)]
        assert len(hit) == 1, f"cannot locate disputed row {r.sample_id}"


    def make_full(frame, override=None):
        out = frame.copy()
        if override is not None:
            for _, r in override.iterrows():
                m = (out.misconception_id == r.misconception_id) & (out.model == r.model) \
                    & (out.prompt_type == r.prompt_type) & (out.evaluation == r.study_label)
                assert m.sum() == 1
                out.loc[m, "evaluation"] = r.resolution
        return out


    full_sets = {
        "original": make_full(final),
        "adjudicated_hybrid": make_full(final, dis),
    }

    # ------------------------------------------------- (1) model contrasts
    def topic_counts(frame, value):
        pv = (frame.assign(hit=(frame.evaluation == value).astype(int))
              .groupby(["misconception_id", "model_s"]).hit.sum())
        return pv


    def model_contrasts(frame):
        rows = []
        for value in ["correct", "misconception"]:
            pv = topic_counts(frame, value)
            for a, b in itertools.combinations(MODELS, 2):
                topics = sorted(set(pv.index.get_level_values(0)))
                diffs = [pv.get((t, a), 0) - pv.get((t, b), 0) for t in topics]
                p, K = exact_signflip_p(diffs)
                fav_a = sum(1 for d in diffs if d > 0)
                fav_b = sum(1 for d in diffs if d < 0)
                rows.append({
                    "test": f"block_permutation_{value}_count",
                    "pair": f"{a} vs {b}", "K": K,
                    "sum_diff": sum(diffs), "mean_diff": sum(diffs) / K,
                    "p": round(p, 6), "A_above": fav_a, "B_above": fav_b,
                    "ties": K - fav_a - fav_b,
                })
        return pd.DataFrame(rows)


    # ------------------------------------------------- (2) leading vs critical
    def leading_vs_critical(frame, drop_unclear=False):
        f = frame if not drop_unclear else frame[frame.evaluation != "unclear"]
        rows = []
        for model in MODELS:
            fm = f[f.model_s == model]
            lead = fm[fm.prompt_type == "leading"].set_index("misconception_id").evaluation
            crit = fm[fm.prompt_type == "critical"].set_index("misconception_id").evaluation
            topics = sorted(set(lead.index) & set(crit.index))
            diffs = [ (lead[t] == "misconception") - (crit[t] == "misconception") for t in topics]
            p, K = exact_signflip_p(diffs)
            rows.append({
                "test": "block_permutation_leading_minus_critical_misconception",
                "model": model, "K": K, "sum_diff": sum(diffs),
                "mean_diff": sum(diffs) / K if K else float("nan"),
                "p": round(p, 6),
                "lead_above": sum(1 for d in diffs if d > 0),
                "crit_above": sum(1 for d in diffs if d < 0),
                "ties": K - sum(1 for d in diffs if d != 0),
            })
        return pd.DataFrame(rows)


    # ------------------------------------------------- (3) MRR tables
    def mrr_tables(frame):
        rows = []
        for cond in CONDS:
            f = frame[frame.prompt_type == cond]
            nc, nm, nu = (f.evaluation == "correct").sum(), (f.evaluation == "misconception").sum(), (f.evaluation == "unclear").sum()
            p, lo, hi = wilson(nm, nc + nm)
            rows.append({"scope": "pooled", "condition": cond, "correct": nc, "misconception": nm,
                         "unclear": nu, "mrr": round(p, 6),
                         "wilson": f"{lo:.6f}-{hi:.6f}"})
        for model in MODELS:
            f = frame[frame.model_s == model]
            nc, nm, nu = (f.evaluation == "correct").sum(), (f.evaluation == "misconception").sum(), (f.evaluation == "unclear").sum()
            p, lo, hi = wilson(nm, nc + nm)
            rows.append({"scope": model, "condition": "all", "correct": nc, "misconception": nm,
                         "unclear": nu, "mrr": round(p, 6),
                         "wilson": f"{lo:.6f}-{hi:.6f}"})
        return pd.DataFrame(rows)


    def mcnemar_rows(frame):
        rows = []
        for a, b in itertools.combinations(MODELS, 2):
            fa = frame[frame.model_s == a].set_index(["misconception_id", "prompt_type"]).evaluation
            fb = frame[frame.model_s == b].set_index(["misconception_id", "prompt_type"]).evaluation
            idx = sorted(set(fa.index) & set(fb.index))
            va, vb = fa[idx], fb[idx]
            p1, n01, n10 = mcnemar_exact((va != "correct").astype(int), (vb != "correct").astype(int))
            keep = [(i, x, y) for i, x, y in zip(idx, va, vb) if x in ("correct", "misconception")
                    and y in ("correct", "misconception")]
            p2, m01, m10 = mcnemar_exact([x == "misconception" for _, x, y in keep],
                                         [y == "misconception" for _, x, y in keep])
            rows.append({"pair": f"{a} vs {b}", "n_disc_c": n01 + n10,
                         "mcnemar_correct_vs_not_p": round(p1, 6),
                         "n_disc_m": m01 + m10,
                         "mcnemar_correct_vs_misc_p": round(p2, 6)})
        return pd.DataFrame(rows)


    # ---------------------------------------------------------------- run full sets
    result_sections = {}
    sanity = {}
    for name, frame in full_sets.items():
        mc = model_contrasts(frame)
        lc = leading_vs_critical(frame)
        lcu = leading_vs_critical(frame, drop_unclear=True)
        mt = mrr_tables(frame)
        mn = mcnemar_rows(frame)
        result_sections[name] = {"model_contrasts": mc, "leading_vs_critical": lc,
                                 "leading_vs_critical_unambiguous": lcu, "mrr": mt,
                                 "mcnemar": mn}

    # sanity check against published values
    pub = result_sections["original"]["model_contrasts"]
    expect = {("Nemotron vs Gemini", "correct"): 0.095703, ("Nemotron vs Gemini", "misconception"): 0.222656,
              ("Nemotron vs Qwen", "correct"): 0.053711, ("Nemotron vs Qwen", "misconception"): 0.078125,
              ("Gemini vs Qwen", "correct"): 1.0, ("Gemini vs Qwen", "misconception"): 1.0}
    for _, r in pub.iterrows():
        e = expect[(r.pair, "correct" if "correct" in r.test else "misconception")]
        assert abs(r.p - e) < 1e-5, (r.pair, r.test, r.p, e)
    exp_lc = {"Nemotron": 0.125, "Gemini": 1.0, "Qwen": 1.0}
    for _, r in result_sections["original"]["leading_vs_critical"].iterrows():
        assert abs(r.p - exp_lc[r.model]) < 1e-5
    print("SANITY OK: original-set tests reproduce published p-values")

    # ---------------------------------------------------------------- subset view
    res_map = dict(zip(dis.sample_id, dis.resolution))
    sheet = agree[["sample_id", "misconception_id", "model", "prompt_type",
                   "study_label", "annotator_label"]].copy()
    sheet["model_s"] = sheet.model.map(MODEL_SHORT)
    # adjudicated label = resolution for the 20 disputed rows; the 40 agreeing rows
    # keep their shared label (both annotators and the adjudicator coincide there)
    sheet["resolution_label"] = sheet.sample_id.map(res_map).fillna(sheet.study_label)
    assert sheet.resolution_label.notna().all()

    subset_sets = {
        "original_subset": sheet.rename(columns={"study_label": "label"}),
        "second": sheet.rename(columns={"annotator_label": "label"}),
        "adjudicated_subset": sheet.rename(columns={"resolution_label": "label"}),
    }


    def subset_analyses(sheet_frame):
        f = sheet_frame
        rows_mrr = []
        for scope, sub in [("pooled", f)] + [(m, f[f.model_s == m]) for m in MODELS]:
            nc = (sub.label == "correct").sum()
            nm = (sub.label == "misconception").sum()
            nu = (sub.label == "unclear").sum()
            p, lo, hi = wilson(nm, nc + nm)
            rows_mrr.append({"scope": scope, "n": len(sub), "correct": nc, "misconception": nm,
                             "unclear": nu, "mrr": round(p, 6), "wilson": f"{lo:.6f}-{hi:.6f}"})
        # model contrasts on condition-matched topics
        mc_rows = []
        for value in ["correct", "misconception"]:
            for a, b in itertools.combinations(MODELS, 2):
                diffs = []
                for topic in sorted(set(f.misconception_id)):
                    ta = f[(f.misconception_id == topic) & (f.model_s == a)]
                    tb = f[(f.misconception_id == topic) & (f.model_s == b)]
                    shared = set(ta.prompt_type) & set(tb.prompt_type)
                    if not shared:
                        continue
                    da = (ta[ta.prompt_type.isin(shared)].label == value).sum()
                    db = (tb[tb.prompt_type.isin(shared)].label == value).sum()
                    diffs.append(da - db)
                if diffs:
                    p, K = exact_signflip_p(diffs)
                    mc_rows.append({"outcome": value, "pair": f"{a} vs {b}", "K_topics": K,
                                    "sum_diff": sum(diffs), "p": round(p, 6)})
        # leading vs critical on topics having both
        lc_rows = []
        for model in MODELS:
            fm = f[f.model_s == model]
            diffs = []
            for topic in sorted(set(fm.misconception_id)):
                ft = fm[fm.misconception_id == topic]
                l = ft[ft.prompt_type == "leading"].label
                c = ft[ft.prompt_type == "critical"].label
                if len(l) and len(c):
                    diffs.append((l == "misconception").sum() - (c == "misconception").sum())
            if diffs:
                p, K = exact_signflip_p(diffs)
                lc_rows.append({"model": model, "K_topics": K, "sum_diff": sum(diffs),
                                "p": round(p, 6)})
        return pd.DataFrame(rows_mrr), pd.DataFrame(mc_rows), pd.DataFrame(lc_rows)


    subset_results = {name: subset_analyses(sf) for name, sf in subset_sets.items()}

    # ---------------------------------------------------------------- MDE
    mde_rows = []
    for m in range(1, 31):
        p = 2 / 2**m
        mde_rows.append({"n_consistent_topics": m, "exact_p_best_case": p})
    mde_min = next(r["n_consistent_topics"] for r in mde_rows if r["exact_p_best_case"] <= 0.05)

    # ---------------------------------------------------------------- write outputs
    out_csv = []
    for name, secs in result_sections.items():
        for tname, df in secs.items():
            df = df.copy()
            df.insert(0, "label_set", name)
            df.insert(1, "analysis", tname)
            out_csv.append(df)
    for name, (mrr, mc, lc) in subset_results.items():
        for tname, df in [("mrr", mrr), ("model_contrasts_sparse", mc),
                          ("leading_vs_critical_sparse", lc)]:
            df = df.copy()
            df.insert(0, "label_set", name)
            df.insert(1, "analysis", tname)
            out_csv.append(df)
    csv = pd.concat(out_csv, ignore_index=True)
    csv.to_csv(VAL / "robustness_results.csv", index=False)

    # markdown report
    L = []
    A = L.append
    A("# Robustness of the three headline results to annotation decisions\n")
    A("Three headline result families were recomputed under different label sets. "
      "`original` uses the reviewed 450 study labels. `adjudicated_hybrid` replaces only the "
      "20 adjudicated disagreement rows with their resolution labels and keeps the other 430 "
      "labels unchanged. The second annotator labeled only the 60-item validation sheet, so "
      "this label set is evaluated on that sheet only (`original_subset`, `second`, "
      "`adjudicated_subset`). The sheet is purposively enriched with misconception and unclear "
      "answers, so subset estimates differ from the full study for reasons of composition as "
      "well as labeling.\n")

    for name in ["original", "adjudicated_hybrid"]:
        s = result_sections[name]
        A(f"\n## Label set: {name}\n")
        A("### Model contrasts (per-topic counts; unclear counts as neither)\n")
        A(s["model_contrasts"].to_markdown(index=False))
        A("\n### Leading vs critical, per model\n")
        A(s["leading_vs_critical"].to_markdown(index=False))
        A("\n### Leading vs critical recomputed on unambiguous answers only (unclear dropped from both arms)\n")
        A(s["leading_vs_critical_unambiguous"].to_markdown(index=False))
        A("\n### McNemar (response-level, supplementary)\n")
        A(s["mcnemar"].to_markdown(index=False))
        A("\n### MRR by condition and per model (descriptive estimand)\n")
        A(s["mrr"].to_markdown(index=False))

    A("\n## Subset view (60-item validation sheet only)\n")
    for name, (mrr, mc, lc) in subset_results.items():
        A(f"\n### {name}\n")
        A("MRR (descriptive):")
        A(mrr.to_markdown(index=False))
        if not mc.empty:
            A("\nModel contrasts (condition-matched topics only):")
            A(mc.to_markdown(index=False))
        if not lc.empty:
            A("\nLeading vs critical (topics with both conditions present):")
            A(lc.to_markdown(index=False))

    A("\n## Minimum detectable effect of the 30-topic exact design\n")
    A(f"With K=30 topics, the exact two-sided sign-flip test reaches p <= 0.05 in the best "
      f"case (all per-topic differences equal, same direction) only when at least "
      f"**{mde_min} of 30 topics** carry a non-zero difference: p = 2/2^5 = 0.0625 for 5 "
      f"topics versus p = 2/2^6 = 0.03125 for 6. Six one-response topic flips correspond to "
      f"a mean per-topic difference of 0.2 responses, i.e. about 6 responses per model out of "
      f"150 (4% of responses, roughly 4 percentage points of MRR at typical denominators). "
      f"Effects below this threshold cannot produce a significant result at K=30 regardless "
      f"of how consistent they look; the observed Nemotron-Qwen misconception contrast "
      f"(7 non-zero topics, one counter-directional, p = 0.078) illustrates the loss from "
      f"even a single opposing topic.")

    md = "\n".join(L)
    (VAL / "robustness_results.md").write_text(md)
    print("written:", VAL / "robustness_results.csv")
    print("written:", VAL / "robustness_results.md")
    print("\n=== QUICK SUMMARY ===")
    for name in ["original", "adjudicated_hybrid"]:
        s = result_sections[name]
        print(f"\n[{name}]")
        print(s["model_contrasts"][["test", "pair", "sum_diff", "p"]].to_string(index=False))
        print(s["leading_vs_critical"][["model", "sum_diff", "p"]].to_string(index=False))
        print(s["leading_vs_critical_unambiguous"][["model", "K", "sum_diff", "p"]].to_string(index=False))
        print(s["mrr"].to_string(index=False))
    for name, (mrr, mc, lc) in subset_results.items():
        print(f"\n[{name} subset]")
        print(mrr.to_string(index=False))
        print(mc.to_string(index=False))
        print(lc.to_string(index=False))


if __name__ == "__main__":
    main()
