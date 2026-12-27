"""Experiment registry for the ML-edge hunt. One function per hypothesis cycle.

Run via: python -m experiments.harness --exp <name>   (from repo root)
Every result gets logged in .agents/notes/ml_edge_iterations.md as we go —
read that file BEFORE adding new experiments so nothing repeats.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

pd.set_option("display.width", 200)


# ----------------------------------------------------------------- Iteration 0: baselines
def iter0_baselines(ds, train_mask, test_mask):
    """What must any model BEAT before calling itself an edge? (train rows only)."""
    tr_rows = ds.X.index[train_mask]
    y_meta_tr = ds.y["y_meta"].iloc[train_mask].astype(int).to_numpy()
    y_ret_tr = ds.y["y_ret"].iloc[train_mask].to_numpy(dtype=float)
    print("=== ITERATION 0: TRAIN-only baselines ===")
    print(f"rows={len(y_meta_tr)} win-rate={y_meta_tr.mean():.1%} "
          f"mean_ret={y_ret_tr.mean():+.3%} median_ret={np.median(y_ret_tr):+.3%}")
    print(f"always-majority accuracy bar      : {max(y_meta_tr.mean(), 1-y_meta_tr.mean()):.1%}")
    print(f"take-all net P&L (sum of y_ret)   : {y_ret_tr.sum():+.1%} over {len(y_ret_tr)} trades")
    from experiments.harness import walk_forward_splits
    folds = walk_forward_splits(ds, train_mask, n_folds=5)
    print(f"usable purged folds in TRAIN block: {len(folds)} "
          f"(sizes: {[(len(a), len(b)) for a, b in folds]})")
    take_all_oof = sum(float(ds.y['y_ret'].iloc[np.where(train_mask)[0][va]].sum()) for _, va in folds)
    covered = np.concatenate([np.where(train_mask)[0][va] for _, va in folds]) if folds else np.array([], int)
    cov_sum = float(ds.y["y_ret"].iloc[covered].sum()) if len(covered) else 0.0
    print(f"take-all on CV-covered rows only  : {cov_sum:+.1%} over {len(covered)} trades")


# ----------------------------------------------------------------- Iteration 1: model sweep
def _sweep_kind(ds, mask, kind, target_col, feature_cols, candidates, label):
    from experiments.harness import run_cv
    out_rows = []
    for name in candidates:
        try:
            r = run_cv(ds, mask, name, kind, target_col, feature_cols)
            m = dict(name=name, n=r.metrics.get("n"))
            m.update({k: round(v, 4) for k, v in r.metrics.items()
                      if k != "n" and isinstance(v, (int, float)) and np.isfinite(v)})
            out_rows.append(m)
            print(f"  [{label}] {name:<16} {m}")
        except Exception as e:                                   # keep the sweep moving
            print(f"  [{label}] {name:<16} FAILED: {e}")
    return pd.DataFrame(out_rows).set_index("name") if out_rows else pd.DataFrame()


def iter1_model_sweep(ds, train_mask, test_mask):
    """Which supervised family carries (any) signal on TRAIN, purged CV?

    Hypothesis H1: at n~80-100 rows the STRONGLY REGULARIZED LINEAR models are
    competitive with or better than trees/boosting; GBMs will overfit small folds.
    Selection metric: clf -> AUC; reg -> Spearman IC. Test set untouched here.
    """
    feats = list(ds.X.columns)
    print("=== ITERATION 1: model-family sweep, ALL features, purged walk-forward CV on TRAIN ===")
    print("--- classification head (y_meta), metric=auc ---")
    df_c = _sweep_kind(ds, train_mask, "clf", "y_meta", feats,
                       ["logreg_strong", "logreg_l2", "rf_clf", "hgb_clf", "xgb_clf_shallow"], "clf/auc")
    print("--- regression head (y_ret), metric=ic ---")
    df_r = _sweep_kind(ds, train_mask, "reg", "y_ret", feats,
                       ["ridge", "huber_sk", "rf_reg", "hgb_reg_l2", "xgb_reg_huber"], "reg/ic")
    if not df_c.empty and "auc" in df_c:
        print("\nbest clf by AUC:", df_c["auc"].idxmax(), round(df_c["auc"].max(), 3))
    if not df_r.empty and "ic" in df_r:
        print("best reg by IC :", df_r["ic"].idxmax(), round(df_r["ic"].max(), 3))


# ----------------------------------------------------------------- Iteration 2: permutation nulls
def iter2_permutation_nulls(ds, train_mask, test_mask):
    """Is ANY of the sweep signal above label-shuffled noise?

    H2: for at least one family+target, real CV score sits outside the 95th
    percentile of its permutation null. If nothing clears this bar on TRAIN,
    no honest edge exists to find and we should report that instead of mining
    the test set.
    """
    checks = [
        ("clf", "y_meta", "logreg_strong", "auc", True),
        ("clf", "y_meta", "xgb_clf_shallow", "auc", True),
        ("reg", "y_ret", "ridge", "ic", True),
        ("reg", "y_ret", "xgb_reg_huber", "ic", True),
    ]
    print("=== ITERATION 2: permutation p-values (200 shuffles each; TRAIN labels only) ===")
    out = {}
    for kind, tgt, model, key, hib in checks:
        real, p, n_perms = perm_pvalue(ds, train_mask, model, kind, tgt, list(ds.X.columns),
                                       metric_key=key, higher_is_better=hib)
        verdict = "SIGNAL?" if np.isfinite(p) and p <= 0.10 else ("noise" if np.isfinite(p) else "?")
        out[model] = {"real": round(real, 4) if np.isfinite(real) else None,
                      "perm_p": round(p, 3) if np.isfinite(p) else None, "verdict": verdict}
        print(f"  {model:<16}[{key}] real={out[model]['real']} p={out[model]['perm_p']} -> {verdict} (n={n_perms})")
    return out


def perm_pvalue(ds, mask, model, kind, target_col, feats, metric_key, higher_is_better=True, n=200, seed=7):
    """Proper empirical p-value helper used by iterations that need it."""
    from experiments.harness import run_cv
    real = run_cv(ds, mask, model, kind, target_col, feats).metrics.get(metric_key, np.nan)
    vals = []
    for s in range(n):
        v = run_cv(ds, mask, model, kind, target_col, feats,
                   seed=seed + 97 * (s + 1), shuffle_labels=True).metrics.get(metric_key, np.nan)
        if np.isfinite(v):
            vals.append(float(v))
    vals = np.asarray(vals)
    if not len(vals) or not np.isfinite(real):
        return float("nan"), float("nan"), 0
    extreme = (vals >= real) if higher_is_better else (vals <= real)
    p = (extreme.sum() + 1) / (len(vals) + 1)
    return float(real), float(p), int(len(vals))

# ----------------------------------------------------------------- Iteration 3: domain priors
PRIOR_FEATURES = [
    # (feature, direction, economic hypothesis) -- chosen BEFORE looking at outcomes
    ("vol_pct",      "low",   "calm-vol dips rebound more (mean reversion needs stable vol regime)"),
    ("sma_dist_200", "high",  "dips ABOVE the 200dma are pullbacks in uptrends; below = falling knives"),
    ("adx_14",       "high",  "trending markets continue after a dip; choppy ones don't"),
    ("z_20",         "deep",  "deeper stretches overextend -> bigger snap-back (contrarian depth premium)"),
]

def _slice_stats(ds, mask, feat, hi_good=True):
    rows = np.where(mask)[0]
    x = ds.X[feat].iloc[rows].to_numpy(dtype=float)
    y_ret = ds.y["y_ret"].iloc[rows].to_numpy(dtype=float)
    y_meta = ds.y["y_meta"].iloc[rows].astype(int).to_numpy()
    med = float(np.nanmedian(x))
    grp_hi = x >= med; grp_lo = ~grp_hi
    def st(g):
        return dict(n=int(g.sum()), win=float(y_meta[g].mean()) if g.any() else np.nan,
                    mean_ret=float(y_ret[g].mean()) if g.any() else np.nan)
    return st(grp_hi), st(grp_lo), med, (x, y_ret, y_meta)


def iter3_domain_priors(ds, train_mask, test_mask):
    """H3: PRE-SPECIFIED economic conditions separate winning dips from losing ones.

    Four textbook dip-buying priors tested as simple median splits on TRAIN only
    (no fitting, no selection over many variants -- these four were fixed up front
    in PRIOR_FEATURES with their hypotheses). For each: report subgroup stats and a
    permutation p-value for the HIGH-group advantage in mean net return.
    Also owes huber_sk its perm-p from iteration 2.
    """
    from experiments.harness import run_cv
    print("=== ITERATION 3a: owed permutation check for sklearn-Huber IC ===")
    real, p, n = perm_pvalue(ds, train_mask, "huber_sk", "reg", "y_ret", list(ds.X.columns),
                             metric_key="ic", higher_is_better=True, n=200)
    print(f"  huber_sk [ic] real={real:.4f} perm_p={p:.3f} -> {'SIGNAL?' if p<=0.10 else 'noise'} (n={n})")

    print("\n=== ITERATION 3b: prior-driven conditional slices (TRAIN, median split) ===")
    out = {}
    for feat, direction, hypo in PRIOR_FEATURES:
        hi, lo, med, (x, y_ret, y_meta) = _slice_stats(ds, train_mask, feat)
        # which side is 'predicted good' per the hypothesis?
        good_grp, bad_grp = (hi, lo) if direction == "high" else (lo, hi)
        if feat == "z_20":   # deeper = MORE negative z
            good_grp, bad_grp = lo, hi          # low z bucket = deepest stretches
        adv = good_grp["mean_ret"] - bad_grp["mean_ret"]
        # permutation test of group-mean-return advantage
        rng = np.random.default_rng(7)
        nulls = []
        mask_rows = np.where(train_mask)[0]
        for _ in range(500):
            yp = rng.permutation(y_ret)
            g_hi = x >= med
            d = yp[g_hi].mean() - yp[~g_hi].mean()
            nulls.append(abs(d))     # two-sided-ish magnitude check
        pv = float((np.asarray(nulls) >= abs(adv)).mean())
        out[feat] = {"direction_hypothesis": f"{direction}={hypo}", "median": round(med, 4),
                     "good_group": {k: round(v, 4) for k, v in good_grp.items()},
                     "bad_group": {k: round(v, 4) for k, v in bad_grp.items()},
                     "return_advantage": round(float(adv), 4), "perm_p": round(pv, 3)}
        tag = "SIGNAL?" if pv <= 0.10 else "noise"
        print(f"  [{feat:<12}] ({direction}) adv={adv:+.3%} p={pv:.3f} -> {tag}")
        print(f"      good n={good_grp['n']} win={good_grp['win']:.1%} ret={good_grp['mean_ret']:+.2%}"
              f" | bad n={bad_grp['n']} win={bad_grp['win']:.1%} ret={bad_grp['mean_ret']:+.2%}")
    return out


# ----------------------------------------------------------------- Iteration 4: gated strategies
def iter4_gated_strategy(ds, train_mask, test_mask):
    """H4: a GATING strategy built from priors that survived iteration 3 beats take-all
    on purged walk-forward EV-per-trade AND win-rate within TRAIN -- without hurting
    trade count so much it's just noise reduction dressed as edge.

    Gates tested (each alone and combined where both survive): vol_pct<=median,
    sma_dist_200>=median, adx_14>=median. Evaluated inside the SAME purged CV folds
    as iteration 1 so numbers are comparable to baselines (+67.5% take-all covered).
    No new fitting involved -- gates are static rules; we only MEASURE them OOF-style.
    """
    from experiments.harness import walk_forward_splits
    feats_gate = ["vol_pct", "sma_dist_200", "adx_14"]
    med = {f: float(np.nanmedian(ds.X[f].iloc[np.where(train_mask)[0]])) for f in feats_gate}
    print(f"=== ITERATION 4: static-gate strategies under purged CV (medians locked on TRAIN) ===")
    print(f"gates: { {k: round(v,4) for k,v in med.items()} }")
    rows = np.where(train_mask)[0]
    folds = walk_forward_splits(ds, train_mask, n_folds=5)

    def gate_ok(i_row, use):
        x = ds.X.iloc[i_row]
        conds = []
        if "vol_low" in use:   conds.append(x["vol_pct"] <= med["vol_pct"])
        if "trend_up" in use:  conds.append(x["sma_dist_200"] >= med["sma_dist_200"])
        if "adx_hi" in use:    conds.append(x["adx_14"] >= med["adx_14"])
        return all(conds)

    configs = {"take_all": [], "vol_low": ["vol_low"], "trend_up": ["trend_up"], "adx_hi": ["adx_hi"],
               "vol+trend": ["vol_low", "trend_up"], "all_three": ["vol_low", "trend_up", "adx_hi"]}
    summary = {}
    for label, use in configs.items():
        taken_rets, wins = [], []
        for tr_pos, va_pos in folds:
            for vp in va_pos:
                i_row = rows[vp]
                if gate_ok(i_row, use):
                    taken_rets.append(float(ds.y["y_ret"].iloc[i_row]))
                    wins.append(int(ds.y["y_meta"].iloc[i_row]))
        n_tr = len(taken_rets)
        base_n = sum(len(va_pos) for _, va_pos in folds)
        summary[label] = dict(n_taken=n_tr, coverage=n_tr / max(base_n, 1),
                              total_ret=round(sum(taken_rets), 3), ev_per_trade=round(float(np.mean(taken_rets)), 4) if taken_rets else None,
                              win_rate=round(float(np.mean(wins)), 3) if wins else None)
        print(f"  {label:<10} n={n_tr:>3}/{base_n:<3} cov={summary[label]['coverage']:.0%} "
              f"total={sum(taken_rets):+.1%} ev/trade={summary[label]['ev_per_trade']} win={summary[label]['win_rate']}")
    return summary


# ----------------------------------------------------------------- Iteration 5: leak-free gate validation
def iter5_gate_validation(ds, train_mask, test_mask):
    """H5: The ADX-high gate advantage survives (a) FOLD-LOCAL medians -- each fold's
    threshold computed only from ITS OWN training rows, killing the within-CV leak
    flagged in iter4 -- and (b) permutation testing of the EV advantage itself.

    Also owes multiplicity accounting: 4 priors x several gates tried; report how many
    tests back any single claim.
    """
    from experiments.harness import walk_forward_splits
    print("=== ITERATION 5: fold-local-median gate + permutation EV test ===")
    rows = np.where(train_mask)[0]
    folds = walk_forward_splits(ds, train_mask, n_folds=5)

    def eval_gate(feat, direction, use_fold_median=True, shuffle=False, seed=0):
        taken_rets, wins = [], []
        for tr_pos, va_pos in folds:
            if use_fold_median:
                thr = float(np.nanmedian(ds.X[feat].iloc[rows[tr_pos]]))     # ONLY this fold's train rows
            else:
                thr = MED_GLOBAL[feat]
            yv = ds.y["y_ret"].iloc[rows[va_pos]].to_numpy(dtype=float)
            xv = ds.X[feat].iloc[rows[va_pos]].to_numpy(dtype=float)
            mv = ds.y["y_meta"].iloc[rows[va_pos]].astype(int).to_numpy()
            if shuffle:                                                       # break X<->y within fold
                rng = np.random.default_rng(seed)
                xv = rng.permutation(xv); mv = mv[rng.permutation(len(mv))]
            sel = (xv >= thr) if direction == "high" else (xv <= thr)
            taken_rets.extend(yv[sel].tolist()); wins.extend(mv[sel].tolist())
        return dict(n=len(taken_rets), total=sum(taken_rets),
                    ev=float(np.mean(taken_rets)) if taken_rets else np.nan,
                    win=float(np.mean(wins)) if wins else np.nan)

    global MED_GLOBAL  # set by caller context; recompute here for clarity
    MED_GLOBAL = {f: float(np.nanmedian(ds.X[f].iloc[rows])) for f in ["adx_14", "sma_dist_200"]}

    base = eval_gate("adx_14", "high", use_fold_median=False)   # iter4 config for reference
    leaky_local = eval_gate("adx_14", "high")                   # fold-local medians
    print(f"  adx_hi (global median, iter4 style): n={base['n']} total={base['total']:+.1%} ev={base['ev']:.3%} win={base['win']:.1%}")
    print(f"  adx_hi (FOLD-LOCAL medians, clean ) : n={leaky_local['n']} total={leaky_local['total']:+.1%} ev={leaky_local['ev']:.3%} win={leaky_local['win']:.1%}")
    take_all_ev = sum(float(ds.y["y_ret"].iloc[r]) for _, va in folds for r in rows[va]) / sum(len(va) for _, va in folds)
    print(f"  take-all baseline EV/trade          : {take_all_ev:.3%}")

    # permutation: shuffle feature values within each fold's VAL block; distribution of gate EVs
    rng = np.random.default_rng(123)
    null_evs = []
    for _ in range(500):
        tot, cnt = [], []
        for tr_pos, va_pos in folds:
            thr = float(np.nanmedian(ds.X["adx_14"].iloc[rows[tr_pos]]))
            yv = ds.y["y_ret"].iloc[rows[va_pos]].to_numpy(dtype=float)
            xv = rng.permutation(ds.X["adx_14"].iloc[rows[va_pos]].to_numpy(dtype=float))
            sel = xv >= thr
            if sel.any():
                tot.append(yv[sel].mean())
        if tot:
            null_evs.append(float(np.mean(tot)))
    obs = leaky_local["ev"]
    p = float((np.asarray(null_evs) >= obs).mean())
    print(f"  observed clean-gate EV={obs:.3%} vs permuted-feature null (n={len(null_evs)}): p={p:.3f}"
          f" -> {'SIGNAL?' if p <= 0.10 else 'noise'}")

    # multiplicity ledger
    tests_run = {"clf_families": 5, "reg_families": 5, "perm_checks_iter2": 4, "huber_check": 1,
                 "prior_slices": 4, "gate_configs_iter4": 6, "foldlocal_variants_here": 2}
    total_independent_ish = sum(tests_run.values())
    print(f"\n  MULTIPLE-COMPARISONS LEDGER so far: ~{total_independent_ish} configurations tried.")
    print("  Bonferroni-ish bar for one surviving claim at alpha=0.05 would be ~",
          round(0.05 / max(total_independent_ish, 1), 4))
    return dict(base=base, fold_local=leaky_local, take_all_ev=take_all_ev, perm_p=p,
                ledger=tests_run)


# ----------------------------------------------------------------- Iteration 6: FROZEN test-set confirmation
def iter6_test_confirmation(ds, train_mask, test_mask):
    """PRE-REGISTERED before touching TEST. Candidate frozen from iterations 3-5:

        RULE: enter dip-signal trade iff adx_14 >= median(train_adx_14); else skip.
        Threshold uses TRAIN rows ONLY (no test information enters the rule).
        Baseline to beat on TEST: take-all (enter every signal).

    Metrics reported for BOTH rule and baseline on the same TEST rows: n taken,
    coverage, total net return (sum of simple y_ret), EV per traded trade, win rate.
    This is the ONE allowed test touch; no parameter tuning follows it regardless
    of outcome. If it fails we report failure and stop.
    """
    print("=== ITERATION 6: FROZEN CANDIDATE -- single TEST confirmation ===")
    tr_rows = np.where(train_mask)[0]
    thr = float(np.nanmedian(ds.X["adx_14"].iloc[tr_rows]))     # locked from TRAIN only
    te_rows = np.where(test_mask)[0]
    x_te = ds.X["adx_14"].iloc[te_rows].to_numpy(dtype=float)
    r_te = ds.y["y_ret"].iloc[te_rows].to_numpy(dtype=float)
    m_te = ds.y["y_meta"].iloc[te_rows].astype(int).to_numpy()

    sel_rule = x_te >= thr                                       # frozen gate
    def stats(sel):
        if not sel.any():
            return dict(n=0, cov=0.0, total=np.nan, ev=np.nan, win=np.nan)
        return dict(n=int(sel.sum()), cov=round(float(sel.mean()), 3),
                    total=round(float(r_te[sel].sum()), 4), ev=round(float(r_te[sel].mean()), 4),
                    win=round(float(m_te[sel].mean()), 3))
    rule_stats, base_stats = stats(sel_rule), stats(np.ones_like(sel_rule))
    print(f"threshold (train median adx_14)      : {thr:.2f}")
    print(f"TEST rows available                  : {len(te_rows)}")
    print(f"FROZEN RULE  n={rule_stats['n']:<3} cov={rule_stats['cov']:.0%} "
          f"total={rule_stats['total']:+.1%} ev/trade={rule_stats['ev']:.2%} win={rule_stats['win']:.0%}")
    print(f"TAKE-ALL     n={base_stats['n']:<3} cov={base_stats['cov']:.0%} "
          f"total={base_stats['total']:+.1%} ev/trade={base_stats['ev']:.2%} win={base_stats['win']:.0%}")
    verdict = ("CONFIRMED: gate beats take-all on EV AND total" if
               rule_stats["ev"] > base_stats["ev"] and rule_stats["total"] > base_stats["total"]
               else "FAILED confirmation: gate does NOT beat take-all cleanly -- report as unproven/negative")
    print(f"\nVERDICT: {verdict}")
    print("Per protocol this touch is final; no re-tuning against test outcomes.")
    return dict(threshold=thr, rule=rule_stats, baseline=base_stats, verdict=verdict)


# ----------------------------------------------------------------- Iteration 7: era decomposition diagnostic
def iter7_era_diagnostic(ds, train_mask, test_mask):
    """DIAGNOSTIC ONLY -- fits nothing, selects nothing, changes no decisions.

    H7: The adx-gate 'advantage' found on TRAIN was regime-specific: within TRAIN
    itself, high-ADX dips outperformed; but the RELATIONSHIP between adx_14 and
    realized y_ret flips sign or vanishes across eras. If true, any single-threshold
    gate learned from one era is unstable by construction -- explaining iteration 6's
    failure without needing to touch test parameters again.

    Method: split each block (TRAIN, TEST) into terciles of signal DATE (not outcome),
    report mean net return per tercile overall AND for adx>=median vs below, using
    thresholds locked inside each block's own history where noted. Pure description.
    """
    print("=== ITERATION 7: era diagnostic (descriptive only; no tuning follows) ===")
    thr_tr = float(np.nanmedian(ds.X["adx_14"].iloc[np.where(train_mask)[0]]))
    for label, mask in (("TRAIN", train_mask), ("TEST ", test_mask)):
        rows = np.where(mask)[0]
        years = ds.X.index[rows].year.to_numpy()
        x_adx = ds.X["adx_14"].iloc[rows].to_numpy(dtype=float)
        r = ds.y["y_ret"].iloc[rows].to_numpy(dtype=float)
        # era terciles by DATE within the block
        q = np.quantile(years.astype(float), [1/3, 2/3])
        eras = pd.cut(years, bins=[-np.inf, q[0], q[1], np.inf], labels=["early", "mid", "late"])
        hi = x_adx >= thr_tr   # TRAIN-locked threshold applied descriptively to both blocks
        print(f"\n[{label}] n={len(rows)} span {years.min()}-{years.max()} | adx gate thr(train median)={thr_tr:.1f}")
        for era_name in ["early", "mid", "late"]:
            em = np.asarray(eras == era_name)
            if em.sum() == 0: continue
            all_ev = r[em].mean(); hi_ev = r[em & hi].mean() if (em & hi).any() else float("nan")
            lo_ev = r[em & ~hi].mean() if (em & ~hi).any() else float("nan")
            spread = (hi_ev - lo_ev) if np.isfinite(hi_ev) and np.isfinite(lo_ev) else float("nan")
            print(f"   {era_name:<5} years~{sorted(set(years[em]))[:2]}..{sorted(set(years[em]))[-1]:<4} "
                  f"n={int(em.sum()):>3} | take-all ev={all_ev:+.2%} | adx>=med ev={hi_ev if np.isfinite(hi_ev) else float('nan'):+.2%}"
                  f" (<{thr_tr:.0f}) ev={lo_ev if np.isfinite(lo_ev) else float('nan'):+.2%} | hi-lo={spread:+.2%}")
    print("\nReading guide: a STABLE edge shows same-sign hi-minus-lo spread across eras AND blocks;")
    print("sign flips or near-zero spreads mean any fixed threshold is era-fitting in disguise.")


# =============================================================================
# MULTI-TICKER SECTOR PANEL TRACK (iteration 8+, new protocol per user request)
# Splits come from experiments/multi_panel.load_panel(): TRAIN signals 2000-2023
# (boundary-purged), TEST 2024-2025 (holdout-span purged), HOLDOUT 2026+ NEVER READ.
# =============================================================================

def iter8_panel_baselines(ds=None, train_mask=None, test_mask=None):
    """Iteration 8: sector-panel baselines under the NEW date protocol.

    No model yet -- establish what 'edge' must beat on THIS dataset before any
    fitting: take-all EV per trade overall AND within each sector group, split by
    TRAIN vs TEST eras, so regime instability (the SPY-track killer from iter 7)
    is visible BEFORE models touch it. Fundamentals coverage reported too, since
    ~half of TRAIN rows predate cached filings for some names.
    """
    from experiments.multi_panel import load_panel, SECTORS
    panel, splits = load_panel()
    tr = panel[splits.train]; te = panel[splits.test]
    print("=== ITERATION 8: sector-panel take-all baselines (no models) ===")
    for name, frame in (("TRAIN", tr), ("TEST ", te)):
        print(f"\n[{name}] n={len(frame)} span {frame.index.min().date()} -> {frame.index.max().date()}")
        print(f"  all tickers : win={(frame.y_meta==1).mean():.1%} ev/trade={frame.y_ret.mean():+.3%} "
              f"total={frame.y_ret.sum():+.1%}")
        for sec in sorted(frame.sector.unique()):
            sf = frame[frame.sector == sec]
            if not len(sf): continue
            print(f"  {sec:<14}: n={len(sf):>3} win={(sf.y_meta==1).mean():.1%} "
                  f"ev/trade={sf.y_ret.mean():+.3%} total={sf.y_ret.sum():+.1%}")
        # per-ticker spread of EV -- how much does the 'edge' vary by NAME?
        tev = frame.groupby("ticker")["y_ret"].mean() * 100
        print("  per-ticker ev/trade (%):", {k: round(v,2) for k,v in tev.sort_values(ascending=False).items()})
    fund_cols = [c for c in panel.columns if c.startswith("fund_")]
    cov_tr = panel.loc[splits.train, fund_cols].notna().mean()
    print(f"\nfundamental coverage on TRAIN rows: min={cov_tr.min():.0%} median={cov_tr.median():.0%} max={cov_tr.max():.0%}")
    print("rows with NO filing at all on/before signal date:",
          int(panel.loc[splits.train, "fund_eps_diluted"].isna().sum()), "/", len(tr))


def iter9_panel_gate_stability(ds=None, train_mask=None, test_mask=None):
    """Iteration 9: does the ADX-high gate (SPY-track's one suggestive candidate)
    replicate ACROSS tickers/sectors inside TRAIN under purged walk-forward CV?

    Protocol: fold-local medians computed WITHIN each fold's training block only;
    evaluated on held-out val blocks spanning all tickers. Metric: EV per traded
    trade + win rate vs take-all on identical covered rows. Also permutation p
    (shuffle adx within val block) as before. If it replicates here but failed SPY-only
    confirmation, the failure was likely single-ticker noise rather than era-instability --
    either way this settles it honestly WITHOUT touching TEST or HOLDOUT.
    """
    from experiments.multi_panel import load_panel
    panel, splits_full = load_panel()
    use_mask = np.asarray(splits_full.train) | np.asarray(splits_full.test)
    frame = panel[use_mask]                             # TRAIN+TEST rows together so fold structure spans both;
                                                        # thresholds below still come from TRAIN-fold blocks only
    in_train = np.asarray(splits_full.train)[use_mask]  # local membership inside the filtered frame
    # walk_forward over date-sorted rows with cross-ticker DATE purging (t_exit-based)
    pos_all = np.arange(len(frame))
    def _naive(s):
        s = pd.to_datetime(pd.Series(np.asarray(s)))     # always Series -> .dt available
        return s.dt.tz_convert(None) if s.dt.tz is not None else s
    dates = pd.DatetimeIndex(_naive(frame.index))       # normalize BOTH sides: yfinance index is tz-aware
    t_exit = _naive(frame["t_exit"])                    # label-side spans may be naive or aware

    k_folds = 5
    edges = np.linspace(0, len(pos_all[in_train]), k_folds + 1).astype(int)
    train_pos = pos_all[in_train]
    folds = []
    for i in range(k_folds):
        v_lo, v_hi = edges[i], edges[i+1]
        va_block = train_pos[v_lo:v_hi]
        tr_block = train_pos[:v_lo]
        if len(tr_block) < 30 or len(va_block) < 10: continue
        cutoff = dates[va_block[0]]
        keep = t_exit.iloc[np.searchsorted(pos_all, tr_block)] <= cutoff   # purge overlapping trades by DATE across tickers
        folds.append((tr_block[keep.to_numpy()] if hasattr(keep,'to_numpy') else tr_block[keep], va_block))

    adx = frame["adx_14"].to_numpy(dtype=float)
    y_ret = frame["y_ret"].to_numpy(dtype=float)
    y_meta = (frame["y_meta"] == 1).to_numpy()

    def eval_gate(shuffle=False, seed=0):
        rng = np.random.default_rng(seed)
        taken_r, taken_m, base_r, base_m = [], [], [], []
        for tr_b, va_b in folds:
            thr = float(np.nanmedian(adx[tr_b]))                     # fold-local threshold
            xv = rng.permutation(adx[va_b]) if shuffle else adx[va_b]
            sel = xv >= thr
            taken_r.extend(y_ret[va_b][sel].tolist()); taken_m.extend(y_meta[va_b][sel].tolist())
            base_r.extend(y_ret[va_b].tolist());        base_m.extend(y_meta[va_b].tolist())
        return dict(n=len(taken_r), ev=float(np.mean(taken_r)) if taken_r else np.nan,
                    win=float(np.mean(taken_m)) if taken_m else np.nan,
                    base_ev=float(np.mean(base_r)), base_win=float(np.mean(base_m)))

    clean = eval_gate()
    print("=== ITERATION 9: ADX-high gate replication across the 11-ticker panel (TRAIN only) ===")
    n_base = int(round(len([1 for _, va in folds for _ in va])))
    print(f"folds usable: {len(folds)}")
    print(f"GATE   : n={clean['n']} of ~{n_base} covered rows | ev/trade={clean['ev']:+.3%} win={clean['win']:.1%}")
    print(f"TAKEALL: same rows      | ev/trade={clean['base_ev']:+.3%} win={clean['base_win']:.1%}")
    nulls = []
    for s in range(500):
        r = eval_gate(shuffle=True, seed=100+s)
        if np.isfinite(r["ev"]): nulls.append(r["ev"])
    p = float((np.asarray(nulls) >= clean["ev"]).mean())
    print(f"permutation p (feature-shuffled within folds): {p:.3f} -> {'SIGNAL?' if p<=0.10 else 'noise'}")

    # sector/ticker breakdown of the gated subset (descriptive only; thresholds were fold-local)
    rows_sel = []
    for tr_b, va_b in folds:
        thr = float(np.nanmedian(adx[tr_b]))
        rows_sel.extend(va_b[adx[va_b] >= thr].tolist())
    gated = frame.iloc[rows_sel]
    print("\ngated-subset composition by sector/ticker:")
    if len(gated):
        comp = gated.groupby(["sector", "ticker"])["y_ret"].agg(n="size", ev_mean="mean")
        comp["ev_pct"] = (comp["ev_mean"] * 100).round(2)
        print(comp[["n", "ev_pct"]].to_string())
    else:
        print("  none")
    return dict(clean=clean, perm_p=p, n_folds=len(folds))
