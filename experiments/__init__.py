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


# ==================================================================== Phase 3 — fundamental features
# Hypothesis track (user-directed): trailing-multiple dynamics from TTM fundamentals
# separate DISLOCATED stocks (earnings falling, price lagging) from genuine
# REVALUATIONS (earnings outrunning price). Two feature families built PIT-safe from
# the annual+quarterly DB (experiments/fund_features.py), tested with the SAME locked
# protocol as iters 1-9: pre-specified directions, fold-local thresholds inside TRAIN
# purged walk-forward folds, permutation p-values, running multiplicity ledger. TEST is
# read descriptively ONCE at the end of the track (never for selection); HOLDOUT never.
# Baseline bar to beat = iter8 take-all on identical covered rows (~+0.68%/trade TRAIN).

FUND_ISOLATION_PRIORS = [
    # (feature, direction, hypothesis) — fixed BEFORE any outcome was seen
    ("ff_eps_yoy",         "high", "dips in names whose TTM EPS is GROWING YoY rebound more; decelerating-EPS dips are knives"),
    ("ff_rev_yoy",         "high", "revenue growth confirms demand intact behind an earnings dip (margin timing vs real deterioration)"),
    ("ff_accel_eps",       "high", "second derivative wins: accelerating EPS growth beats merely positive growth after a dip"),
    ("ff_margin_delta_q",  "high", "rising quarterly net margin = operational repair underway; falling = structural decline"),
    ("ff_ttm_earnings_yield", "high", "high trailing E/P at signal date = cheap on OWN fundamentals (value component of dislocation)"),
]


def _fund_track_frame():
    """Shared setup for Phase-3 iterations: enriched panel + features + purged folds.

    Returns (frame, in_train_mask, y_ret, y_meta, folds) over TRAIN+TEST rows so the
    fold structure spans both eras while every threshold stays inside train blocks.
    TEST rows ride along ONLY as out-of-fold evaluation targets -- nothing selects on them.
    """
    from experiments.multi_panel import load_panel
    from experiments.fund_features import build_fund_features, panel_folds

    panel, splits_full = load_panel()
    frame = build_fund_features(panel, force=False)
    use = np.asarray(splits_full.train) | np.asarray(splits_full.test)
    fr = frame[use].copy()
    in_train = np.asarray(splits_full.train)[use]

    def _naive_ts(s):
        s = pd.to_datetime(pd.Series(np.asarray(s)))
        return s.dt.tz_convert(None) if s.dt.tz is not None else s

    idx = pd.DatetimeIndex(_naive_ts(fr.index).to_numpy())   # normalize BOTH sides (iter9 pattern)
    t_exit = pd.Series(_naive_ts(fr["t_exit"]).to_numpy(), index=fr.index)
    folds = panel_folds(in_train, idx, t_exit)
    y_ret = fr["y_ret"].to_numpy(dtype=float)
    y_meta = (fr["y_meta"] == 1).to_numpy()
    return fr, in_train, y_ret, y_meta, folds


def iter10_fund_coverage(ds=None, train_mask=None, test_mask=None):
    """Iteration 10 (DATA, no outcomes read yet): build the Phase-3 feature matrix and
    report WHERE it can even speak. Quarterly granularity starts ~2015-2018 (backfill +
    XBRL depth), so early-era TRAIN rows are NaN by construction; iterations 11/12 must
    be judged on their covered subsets only. Sanity distributions + peer-z coverage next."""
    from experiments.fund_features import PEER_WINDOW_DAYS, MIN_PEER_COUNT
    fr, in_train, _, _, _ = _fund_track_frame()
    print("=== ITERATION 10: fundamental feature coverage map (no outcome data touched) ===")
    ff_cols = [c for c in fr.columns if c.startswith(("ff_", "prz_"))]
    tr = fr[in_train]; te = fr[~in_train]

    def cov(f, cols):
        return {c: f[c].notna().mean() for c in cols}
    iso = [c for c in ff_cols if not c.startswith("prz_")]
    prz = [c for c in ff_cols if c.startswith("prz_")]
    print(f"rows total={len(fr)} train={in_train.sum()} test={(~in_train).sum()} | folds built in iter11+")
    print("\ncoverage TRAIN (share of rows with a value):")
    ct = cov(tr, ff_cols)
    for c in sorted(ct, key=lambda k: -ct[k]):
        era_hint = ""
        s = tr[c].dropna()
        if len(s):
            idxs = pd.DatetimeIndex(tr.index)[tr[c].notna()]
            era_hint = f" first_value≈{idxs.min().date()}"
        print(f"  {c:<28} {ct[c]:>6.1%}{era_hint}")
    print("\nsanity distributions on non-NaN values (median / p10 / p90):")
    for c in iso:
        s = fr[c].dropna()
        if len(s) >= 30:
            q = np.nanpercentile(s, [10, 50, 90])
            print(f"  {c:<28} med={q[1]:+.3f}  p10={q[0]:+.3f}  p90={q[2]:+.3f}  n={len(s)}")
    print(f"\npeer-z window=PAST-ONLY {PEER_WINDOW_DAYS}d min_peers={MIN_PEER_COUNT}; "
          "prz cols NaN where sector lacked earlier siblings — reported per-col above.")


def iter11_isolation_slices(ds=None, train_mask=None, test_mask=None):
    """Iteration 11 (H10): do ISOLATION fundamental trajectories separate winning dips?

    Five PRE-SPECIFIED directional median-split gates (FUND_ISOLATION_PRIORS), evaluated
    with fold-local thresholds inside TRAIN purged folds; metric = EV/trade of gated vs
    take-all on identical covered rows + one-sided permutation p (shuffle feature within
    each val block, 500x). TEST/HOLDOUT untouched here."""
    from experiments.fund_features import panel_gate_eval, panel_perm_p
    fr, in_train, y_ret, y_meta, folds = _fund_track_frame()
    print("=== ITERATION 11: isolation-basis fundamental gates (TRAIN only) ===")
    print(f"folds usable: {len(folds)}")
    results = {}
    for feat, direction, hypo in FUND_ISOLATION_PRIORS:
        if feat not in fr.columns:
            print(f"  {feat}: MISSING"); continue
        r = panel_gate_eval(folds, fr[feat].to_numpy(dtype=float), y_ret, y_meta, direction)
        cov_ev = float(np.mean(y_ret[[i for _, va in folds for i in va]])) if folds else np.nan
        p = panel_perm_p(folds, fr[feat].to_numpy(dtype=float), y_ret, y_meta, direction)
        results[feat] = dict(**r, perm_p=p)
        verdict = "SIGNAL?" if (np.isfinite(p) and p <= 0.10 and r["ev"] > r["base_ev"]) else \
                  ("anti?" if (np.isfinite(p) and p <= 0.10) else "noise")
        print(f"\n  [{direction:>4}] {feat}  ({hypo})")
        print(f"     gated n={r['n']}/{r['cov_n']} covered | EV/trade={r['ev']:+.3%} win={r['win']:.1%}"
              f" | take-all same rows={r['base_ev']:+.3%} | perm p={p:.3f} -> {verdict}")
    return results


def iter12_peer_relative_slices(ds=None, train_mask=None, test_mask=None):
    """Iteration 12 (H11): do PEER-RELATIVE versions carry information the isolation
    family misses? Dislocation is inherently relative — a dip that is CHEAP vs sector AND
    improving fundamentals-vs-peers should rebound harder than one merely cheap in absolute
    terms. Same fold-local/purged/permutation protocol as iter11 on prz__* columns."""
    from experiments.fund_features import panel_gate_eval, panel_perm_p
    fr, in_train, y_ret, y_meta, folds = _fund_track_frame()
    print("=== ITERATION 12: peer-relative (sector z) fundamental gates (TRAIN only) ===")
    peers = [
        ("prz_ff_eps_yoy",         "high", "earnings momentum BETTER than peers after a dip"),
        ("prz_ff_rev_yoy",         "high", "revenue growth above sector norm = demand intact relative to peers"),
        ("prz_ff_margin_delta_q",  "high", "margin repair faster than peers"),
        ("prz_fund_pe_trailing",   "low",  "cheap vs peers on trailing P/E (relative dislocation) rebounds more"),
        ("prz_ff_ttm_earnings_yield", "high", "own-fundamentals E/P premium vs peers"),
    ]
    results = {}
    for feat, direction, hypo in peers:
        if feat not in fr.columns:
            print(f"  {feat}: MISSING"); continue
        r = panel_gate_eval(folds, fr[feat].to_numpy(dtype=float), y_ret, y_meta, direction)
        p = panel_perm_p(folds, fr[feat].to_numpy(dtype=float), y_ret, y_meta, direction)
        results[feat] = dict(**r, perm_p=p)
        verdict = "SIGNAL?" if (np.isfinite(p) and p <= 0.10 and r["ev"] > r["base_ev"]) else \
                  ("anti?" if (np.isfinite(p) and p <= 0.10) else "noise")
        print(f"\n  [{direction:>4}] {feat}  ({hypo})")
        print(f"     gated n={r['n']}/{r['cov_n']} covered | EV/trade={r['ev']:+.3%} win={r['win']:.1%}"
              f" | take-all same rows={r['base_ev']:+.3%} | perm p={p:.3f} -> {verdict}")
    # paired comparison: best isolation vs best peer on identical covered rows is NOT directly
    # comparable (different NaN patterns) — report coverage side by side honestly instead.
    return results


def iter13_fundamental_test_confirmation(ds=None, train_mask=None, test_mask=None):
    """Iteration 13: the track's single pre-registered TEST read (descriptive baseline).

    Per protocol, TEST was never used for selection in iters 10-12. This pass reports,
    ONCE, how every Phase-3 feature's fold-free median split behaves descriptively on
    TEST rows versus TRAIN, as an era-stability diagnostic of the same direction table —
    mirroring iter7's role for ADX. No threshold tuning here; anything 'SIGNAL?' from
    iters 11/12 that also flips sign across eras is noise by the iter7 precedent.
    HOLDOUT rows remain excluded everywhere."""
    fr, in_train, y_ret, y_meta, folds = _fund_track_frame()
    tr_idx = np.where(in_train)[0]; te_idx = np.where(~in_train)[0]
    print("=== ITERATION 13: TRAIN-vs-TEST descriptive stability of Phase-3 splits (single TEST touch) ===")
    all_feats = [f for f, _, _ in FUND_ISOLATION_PRIORS if f in fr.columns] + \
                ["prz_ff_eps_yoy", "prz_fund_pe_trailing"]
    dirs = {f: d for f, d, _ in FUND_ISOLATION_PRIORS}
    dirs.update({"prz_ff_eps_yoy": "high", "prz_fund_pe_trailing": "low"})

    def slice_ev(idxs, feat, direction):
        x = fr[feat].iloc[idxs].to_numpy(dtype=float)
        med = float(np.nanmedian(x))
        hi = direction == "high"
        sel = ((x >= med) if hi else (x <= med)) & np.isfinite(x)
        return (float(y_ret[idxs][sel].mean()) if sel.any() else np.nan), int(sel.sum())

    print(f"{'feature':<28} {'dir':>4} | TRAIN EV/slice (n)      | TEST EV/slice (n)")
    for feat in all_feats:
        tr_ev, tr_n = slice_ev(tr_idx, feat, dirs[feat])
        te_ev, te_n = slice_ev(te_idx, feat, dirs[feat])
        flag = ""
        if np.isfinite(tr_ev) and np.isfinite(te_ev):
            # 'good side' vs complement sign stability is descriptive only
            flag = "" if (tr_ev > 0) == (te_ev > 0) else " <- SIGN FLIP (era instability)"
        print(f"{feat:<28} {dirs[feat]:>4} | {tr_ev:+.3%} (n={tr_n:>3}) | {te_ev:+.3%} (n={te_n:>3}){flag}")


# ==================================================================== Phase 4 — normalization + fundamentals combo
# H14 (user-directed): dimensionless/ticker-agnostic features (price-relative EMA distances,
# own-history PIT z-scored liquidity, normalized fundamental ratios/yields) let ONE pooled model
# learn cross-ticker patterns and beat both the raw-feature base (S0) and price-only normalized
# sets. Pre-specified ladder S0..S3 (experiments/phase4.py), models fixed BEFORE running
# ({logreg_strong,y_meta,AUC},{ridge,huber_sk}x{y_ret,IC}), purged walk-forward folds on TRAIN
# ROWS ONLY (TEST not in the frame at all until an optional frozen confirmation), permutation
# p per config, ledger carried forward (~39 prior + 12 new configs).

PHASE4_CONFIGS = [
    # (set_name implicit via loop, target_col, kind, model, metric_key)
    ("y_meta", "clf", "logreg_strong", "auc"),
    ("y_ret",  "reg", "ridge",         "ic"),
    ("y_ret",  "reg", "huber_sk",      "ic"),
]


def _phase4_train_frame():
    """Phase-4 enriched panel restricted to TRAIN rows + its purged folds."""
    from experiments.multi_panel import load_panel
    from experiments.phase4 import build_phase4_features, panel_folds_train_only

    panel, splits_full = load_panel()
    train_mask_full = np.asarray(splits_full.train)
    frame = panel[train_mask_full].copy()
    # attach phase-4 columns by row identity (cache stores TRAIN+TEST; select our slice)
    p4 = build_phase4_features()
    key = pd.MultiIndex.from_arrays([p4["ticker"].to_numpy(),
                                     pd.DatetimeIndex(pd.to_datetime(p4.index).tz_localize(None)).to_numpy()],
                                    names=["ticker", "date"])
    src_key = pd.MultiIndex.from_arrays([frame["ticker"].to_numpy(),
                                         pd.DatetimeIndex(pd.to_datetime(frame.index).tz_localize(None)).to_numpy()],
                                        names=["ticker", "date"])
    locs = key.get_indexer(src_key)
    assert (locs >= 0).all(), "phase4 cache missing panel rows — delete .agents/cache/phase4_norm.pkl"
    for c in [c for c in p4.columns if c not in panel.columns]:
        frame[c] = p4[c].to_numpy()[locs]
    folds = panel_folds_train_only(frame)
    return frame, folds


def iter14_norm_audit(ds=None, train_mask=None, test_mask=None):
    """Iteration 14 (DATA ONLY, zero outcomes read): build the Phase-4 matrix and report
    coverage/distributions of every new column + confirm the S0..S3 ladder sizes.
    This is the 'write it down before running models' step the protocol demands."""
    from experiments.phase4 import feature_sets

    frame, folds = _phase4_train_frame()
    print("=== ITERATION 14: phase-4 normalization audit (no outcome data touched) ===")
    print(f"TRAIN rows={len(frame)} | purged folds usable={len(folds)} sizes="
          f"{[(int(len(a)), int(len(b))) for a, b in folds]}")
    sets = feature_sets(frame)
    for name, cols in sets.items():
        miss = [c for c in cols if frame[c].isna().all()]
        print(f"  {name:<14}: n_features={len(cols)} all-NaN-cols={miss}")
    new_cols = [f"ema_dist_{k}" for k in (20, 50, 200)] + \
               ["n_dollar_vol_z", "n_amihud_z", "dx_dollar_vol_cs", "dx_amihud_cs", "n__fund_fwd_ey"]
    print("\nnew-column coverage on TRAIN rows:")
    for c in new_cols:
        s = pd.to_numeric(frame[c], errors="coerce").dropna()
        era = ""
        if len(s):
            dts = pd.DatetimeIndex(pd.to_datetime(frame.index))[frame[c].notna()]
            era = f" first≈{dts.min().date()}"
        q = np.nanpercentile(s, [10, 50, 90]) if len(s) >= 30 else [np.nan] * 3
        print(f"  {c:<18} cov={len(s)/len(frame):>6.1%} med={q[1]:+.3f} p10={q[0]:+.3f} "
              f"p90={q[2]:+.3f}{era}")
    fund_cov = frame[[c for c in frame.columns if c.startswith("fund_") or c == "n__fund_fwd_ey"]].notna().mean()
    print(f"\nfund-block coverage: median={fund_cov.median():.0%} min={fund_cov.min():.0%} max={fund_cov.max():.0%}")


def iter15_panel_models(ds=None, train_mask=None, test_mask=None):
    """Iteration 15 (H14): supervised A/B ladder on the pooled TRAIN panel.

    S0 raw -> S1 +normalization -> S2 +EMA distances -> S3 +normalized fundamentals.
    Three pre-specified linear heads; permutation p per config (200 label shuffles);
    descriptive era-tercile IC stability for whatever runs. TEST never enters this
    function — a frozen single confirmation would be a separate explicit step."""
    from experiments.phase4 import feature_sets, panel_model_cv, permutation_p, era_stability

    frame, folds = _phase4_train_frame()
    sets = feature_sets(frame)
    print("=== ITERATION 15: phase-4 normalized-feature model ladder (TRAIN only, purged CV) ===")
    results = {}
    for set_name in ("S0_raw_price", "S1_norm_price", "S2_norm_ema", "S3_full"):
        feats = sets[set_name]
        for target_col, kind, model, mkey in PHASE4_CONFIGS:
            r = panel_model_cv(frame, feats, model, kind, target_col, folds)
            stat = r["metrics"].get(mkey, np.nan)
            p, null = permutation_p(frame, feats, model, kind, target_col, folds, n_perms=200)
            verdict = "SIGNAL?" if (np.isfinite(p) and p <= 0.10) else "noise"
            strict = "" if not (np.isfinite(stat)) or p > 0.002 else " <- passes corrected bar!"
            results[(set_name, model)] = dict(metric=mkey, value=stat, perm_p=p, **null, verdict=verdict)
            eras = era_stability(frame, r)
            print(f"\n[{set_name:<13}] {model:<14} -> {target_col}:{mkey}={stat:+.3f} "
                  f"(covered n={r['metrics']['n_covered']}, d={r['metrics']['n_features']}) perm p={p:.3f} -> {verdict}{strict}")
            print(f"    null mean={null['null_mean']:+.3f} q95={null['null_q95']:+.3f}")
            print(f"    era ICs: {eras}")
    print("\nledger update: +12 configs tried in phase-4 (prior ~39) -> strict multiplicity bar stays ~p<=0.002.")
    return results


# ==================================================================== Phase 5 — sector-index / market-relative dislocations
# H15 (user-directed): compare each ticker against its SECTOR proxy index (XLK for mega-cap tech,
# SOXX for semis) and SPY (+VIX regime level); train ONE model PER SECTOR hunting dislocations
# relative to the industry rather than pooled-across-sector. Features rb__*/vix_* built PIT-safe
# (experiments/industry_rel.py). Pre-specified competing directions for rb_ind_rel_63 (LOW =
# mean-reversion 'dislocation snaps back'; HIGH = momentum) locked before outcomes. Same protocol:
# purged cross-ticker-date folds inside TRAIN per sector group; TEST not in frame; permutation p
# per config; ledger ~51 prior + new configs counted below.

def _phase5_frames():
    """(train_frame_with_rel_cols, test_frame_for_optional_confirmation_only)."""
    from experiments.multi_panel import load_panel
    from experiments.phase4 import build_phase4_features, P4_ADDED_COLS
    from experiments.industry_rel import build_rel_features, REL_NEW_COLS

    panel, splits_full = load_panel()
    tr_mask = np.asarray(splits_full.train); te_mask = np.asarray(splits_full.test)

    # phase-4 normalized columns (cached TRAIN+TEST slice) mapped by identity
    p4 = build_phase4_features()
    key = lambda df: pd.MultiIndex.from_arrays(
        [df["ticker"].to_numpy(),
         pd.DatetimeIndex(pd.to_datetime(df.index).tz_localize(None)).to_numpy()], names=["t", "d"])
    p4_lookup = key(p4)
    merged_masks = np.asarray(splits_full.train | splits_full.test)   # one cache build over BOTH slices;
    both = panel[merged_masks].copy()                                # holdout rows already excluded by protocol split
    locs_all = p4_lookup.get_indexer(key(both))
    assert (locs_all >= 0).all()
    for c in [c for c in p4.columns if c not in panel.columns]:
        both[c] = p4[c].to_numpy()[locs_all]
    both = build_rel_features(both, force_rebuild=False)

    def _slice(mask_full: np.ndarray) -> pd.DataFrame:
        fr = both[mask_full[merged_masks]]
        keep = ~np.asarray(pd.DatetimeIndex(pd.to_datetime(fr.index).tz_localize(None))
                           >= pd.Timestamp("2026-01-01"))       # HOLDOUT never enters phase-5 paths
        return fr[keep]

    return _slice(tr_mask), (_slice(te_mask) if te_mask.any() else None)


def _sector_folds(frame: pd.DataFrame):
    """Purged expanding folds over a sector-subset frame's rows (TRAIN only input expected)."""
    from experiments.fund_features import panel_folds

    def _naive(s):
        s = pd.to_datetime(pd.Series(np.asarray(s)))
        return s.dt.tz_convert(None) if getattr(getattr(s, "dt", None), "tz", None) is not None else s
    idx = pd.DatetimeIndex(_naive(frame.index).to_numpy())
    t_exit = pd.Series(_naive(frame["t_exit"]).to_numpy(), index=frame.index)
    mask = np.ones(len(frame), dtype=bool)
    return panel_folds(mask, idx, t_exit)


def iter16_rel_coverage(ds=None, train_mask=None, test_mask=None):
    """Iteration 16 (DATA ONLY — zero outcomes read): build rb__*/vix_* layer and report
    coverage + sanity distributions on TRAIN rows. Direction priors for the two competing
    readings of rb_ind_rel_63 were locked in industry_rel.py docstring BEFORE this run."""
    tr, te = _phase5_frames()
    print("=== ITERATION 16: sector-index/market-relative feature audit (no outcomes touched) ===")
    print(f"TRAIN rows={len(tr)} | TEST rows held aside for optional frozen confirmation only={0 if te is None else len(te)}")
    for c in ["rb_mkt_rel_5", "rb_mkt_rel_21", "rb_mkt_rel_63", "rb_ind_rel_5", "rb_ind_rel_21",
              "rb_ind_rel_63", "rb_ind_z_63", "rb_mkt_z_63", "vix_level_z"]:
        s = pd.to_numeric(tr[c], errors="coerce").dropna()
        q = np.nanpercentile(s, [10, 50, 90]) if len(s) >= 30 else [np.nan]*3
        era = ""
        if len(s):
            dts = pd.DatetimeIndex(pd.to_datetime(tr.index))[tr[c].notna()]
            era = f" first≈{dts.min().date()}"
        by_sec = {sec: round(float(g.dropna().mean()), 4) for sec, g in tr.groupby("sector")[c]}
        print(f"  {c:<14} cov={len(s)/len(tr):>6.1%} med={q[1]:+.3f} p10/p90=({q[0]:+.2f}/{q[2]:+.2f}) mean_by_sector={by_sec}{era}")


def iter17_sector_models(ds=None, train_mask=None, test_mask=None):
    """Iteration 17 (H15 core): per-sector purged-CV model comparison.

    For each sector group: pooled-S3 ladder vs S4 (=S3+rb/vix cols), heads logreg_strong/ridge/
    huber_sk pre-specified (no trees — iter1/2 precedent). Fold structure is WITHIN-sector TRAIN
    rows (cross-ticker date purge inside the sector), so 'one model per sector' never borrows
    another sector's labels. Permutation p per config; descriptive era-tercile ICs."""
    from experiments.phase4 import feature_sets, panel_model_cv, permutation_p, FUND_NORM_COLS
    from scipy.stats import spearmanr

    tr, _ = _phase5_frames()
    base_price_cols = [c for c in tr.columns if c not in ("y_barrier","y_ret","y_meta","t_exit","ticker","sector",
                        "signal_close") and not c.startswith(("fund_","ff_","prz__"))]
    fund_cols = list(FUND_NORM_COLS) + ["n__fund_fwd_ey"] if "n__fund_fwd_ey" in tr else list(FUND_NORM_COLS)
    rb_cols = [c for c in ("rb_mkt_rel_5","rb_mkt_rel_21","rb_mkt_rel_63","rb_ind_rel_5","rb_ind_rel_21",
                           "rb_ind_rel_63","rb_ind_z_63","rb_mkt_z_63","vix_level_z") if c in tr]
    print("=== ITERATION 17: per-sector dislocation models (TRAIN purged CV, within-sector folds) ===")
    ledger_add = 0
    results = {}
    for sec in sorted(tr["sector"].unique()):
        fr = tr[tr["sector"] == sec]          # keep the DatetimeIndex (panel_folds purges by DATE)
        folds = _sector_folds(fr)
        y_ret = fr["y_ret"].to_numpy(float); y_bin = (fr["y_meta"]==1).astype(int).to_numpy()
        s_sets = {
            "S4_price_only": base_price_cols + rb_cols,
            "S4_full":       base_price_cols + fund_cols + rb_cols,
        }
        print(f"\n--- sector {sec}: n={len(fr)} folds={[(int(len(a)),int(len(b))) for a,b in folds]} ---")
        for set_name, feats in s_sets.items():
            for target_col, kind, model in (("y_meta","clf","logreg_strong"), ("y_ret","reg","ridge"), ("y_ret","reg","huber_sk")):
                r = panel_model_cv(fr, feats, model, kind, target_col, folds)
                mkey = r["metrics"]["metric_key"]; stat = r["metrics"].get(mkey, np.nan)
                p, null = permutation_p(fr, feats, model, kind, target_col, folds, n_perms=200)
                ledger_add += 1
                results[(sec,set_name,model)] = dict(stat=stat, p=p, n=r["metrics"]["n_covered"])
                verdict = "SIGNAL?" if (np.isfinite(p) and p<=0.10) else "noise"
                strict = " <- corrected-bar pass!" if np.isfinite(stat) and p<=0.002 else ""
                # era terciles within sector OOF
                cov=np.where(r["covered"])[0]; pred=r["oof_pred"][cov]; yy=y_ret[cov]
                order=np.argsort(pd.DatetimeIndex(fr.index).to_numpy()[cov]); thirds=np.array_split(order,3)
                eras=[]
                for t in thirds:
                    ic=spearmanr(pred[t],yy[t]).statistic if len(t)>8 and len(np.unique(pred[t]))>1 else np.nan
                    eras.append(f"{ic:+.2f}")
                print(f"[{set_name:<13}] {model:<14} {target_col}:{mkey}={stat:+.3f} n={r['metrics']['n_covered']} d={len(feats)} perm p={p:.3f} -> {verdict}{strict} | eraICs {'/'.join(eras)}")
    print(f"\nledger update: +{ledger_add} configs (prior ~51) -> strict bar stays ~p<=0.002.")
    return results


def iter18_strategy_exploits(ds=None, train_mask=None, test_mask=None):
    """Iteration 18 (pre-registered in ml_phase5_dislocations.md BEFORE running).

    (A) top-quartile score-ranked entry using each sector's ridge/S4_price_only OOF scores vs
        take-all; perm p = within-val-block prediction<->row shuffles (preserves marginals).
    (B) rb_ind_rel_63 fold-local median splits BOTH directions x both sectors; gated EV + perm p.
    Descriptive vix_level_z terciles of take-all EV per sector (no configs).
    """
    from experiments.phase4 import panel_model_cv
    from scipy.stats import spearmanr

    tr, _ = _phase5_frames()
    base_cols = [c for c in tr.columns if c not in ("y_barrier","y_ret","y_meta","t_exit","ticker","sector",
                 "signal_close") and not c.startswith(("fund_","ff_","prz__"))]
    rb_cols = [c for c in ("rb_mkt_rel_5","rb_mkt_rel_21","rb_mkt_rel_63","rb_ind_rel_5","rb_ind_rel_21",
               "rb_ind_rel_63","rb_ind_z_63","rb_mkt_z_63","vix_level_z") if c in tr]
    feats_a = base_cols + rb_cols                       # ridge S4_price_only set from iter 17
    print("=== ITERATION 18: strategy-level exploits of phase-5 outputs (TRAIN purged CV) ===")
    ledger_add = 0
    results = {}
    for sec in sorted(tr["sector"].unique()):
        fr = tr[tr["sector"] == sec]
        folds = _sector_folds(fr)
        y_ret = fr["y_ret"].to_numpy(float); y_bin=(fr["y_meta"]==1).astype(int).to_numpy()
        covered_all = np.concatenate([va for _, va in folds])

        # ---------- (A) top-quartile score entry ----------
        r = panel_model_cv(fr, feats_a, "ridge", "reg", "y_ret", folds)
        pred = r["oof_pred"]
        def ev_topq(preds):
            rs=[]; ms=[]
            for _, va in folds:
                pv=preds[va]; fin=np.isfinite(pv)
                sub=va[fin]
                if len(sub)<8: continue
                thr=np.quantile(pv[fin],0.75); sel=sub[pv[fin]>=thr]
                rs.extend(y_ret[sel].tolist()); ms.extend(y_bin[sel].tolist())
            return (float(np.mean(rs)) if rs else np.nan), (float(np.mean(ms)) if ms else np.nan), len(rs)
        base_ev=float(np.mean(y_ret[covered_all])); base_win=float(np.mean(y_bin[covered_all]))
        real_ev, real_win, n_sel = ev_topq(pred)
        nulls=[]
        rng=np.random.default_rng(11)
        for s in range(200):
            ps=pred.copy()
            for _,va in folds:
                fin=np.where(np.isfinite(ps[va]))[0]
                blk=va[fin]
                ps[rng.permutation(blk)]=ps[blk]      # permute pred<->row assignment within val block
            e,_,_=ev_topq(ps)
            if np.isfinite(e): nulls.append(e)
        arr=np.asarray(nulls); pA=float((arr>=real_ev).mean()); ledger_add+=1
        results[(sec,"topq_ridge")] = dict(ev=real_ev,p=pA,n=n_sel)
        print(f"\n[{sec}] (A) top-quartile ridge entry: n={n_sel}/{len(covered_all)} cov | EV/trade={real_ev:+.3%} "
              f"win={real_win:.1%} vs take-all {base_ev:+.3%}/{base_win:.1%} | perm p={pA:.3f}"
              + (" <- corrected-bar pass!" if pA<=0.002 else ""))

        # ---------- (B) dislocation slices, both priors ----------
        x = fr["rb_ind_rel_63"].to_numpy(float)
        def gated(dirn, shuffle=False, seed=0):
            rs=[]; ms=[]
            rng2=np.random.default_rng(seed)
            for trb,vab in folds:
                med=float(np.nanmedian(x[trb]))
                xv=rng2.permutation(x[vab]) if shuffle else x[vab]
                sel=(xv<=med) if dirn=="low" else (xv>=med)
                fin=np.isfinite(xv)&sel
                sub=vab[fin]; rs.extend(y_ret[sub].tolist()); ms.extend(y_bin[sub].tolist())
            return (float(np.mean(rs)) if rs else np.nan),(float(np.mean(ms)) if ms else np.nan),len(rs)
        for dirn in ("low","high"):
            ev,win,n=gated(dirn); nl=[]
            for s in range(500):
                e2,_,_=gated(dirn,shuffle=True,seed=100+s)
                if np.isfinite(e2): nl.append(e2)
            pB=float((np.asarray(nl)>=ev).mean()); ledger_add+=1
            results[(sec,f"slice_{dirn}")]=dict(ev=ev,p=pB,n=n)
            print(f"[{sec}] (B) rb_ind_rel_63 {dirn.upper()}: n={n} | EV/trade={ev:+.3%} win={win:.1%} "
                  f"| take-all {base_ev:+.3%} | perm p={pB:.3f}" + (" <- pass!" if pB<=0.002 else ""))

        # ---------- descriptive: vix terciles of take-all EV ----------
        vz = pd.to_numeric(fr["vix_level_z"], errors="coerce").to_numpy(float)
        fin=np.isfinite(vz)
        qs=np.nanquantile(vz[fin],[1/3,2/3])
        lab=np.digitize(vz,qs)+1
        parts=[]
        for g in (0,1,2):
            m=fin&(lab==g+1)
            if m.sum()>5:
                parts.append(f"vixZ-tercile{g+1}: n={int(m.sum())} ev={float(y_ret[m].mean()):+.2%} win={float(y_bin[m].mean()):.0%}")
        print(f"[{sec}] (desc) take-all by VIX-stress tercile -> {'; '.join(parts)}")
    print(f"\nledger update: +{ledger_add} configs (prior ~75 incl iter17) -> strict bar stays ~p<=0.002.")
    return results


# ==================================================================== Iteration 20 — coefficient/pruning audit
def _bucket_of(col: str) -> str:
    """Map any panel column to its analysis bucket (pre-specified naming rules)."""
    if col.startswith("rb_") or col == "vix_level_z": return "market_relative"
    if col.startswith(("fund_", "ff_")) or col == "n__fund_fwd_ey": return "fundamentals_iso"
    if col.startswith("prz__"): return "peer_z"
    if col.startswith(("corr_market", "beta_252", "downside_beta", "resid_ret", "resid_z")): return "cross_sectional"
    if col.startswith(("rsi_", "stoch_", "williams", "cci_", "bb_", "keltner", "z_5", "z_10", "z_20", "z_50",
                       "drawdown_", "close_loc", "gap_1", "overnight_", "intraday_")): return "stretch_oscillator"
    if col.startswith(("vol_", "atr_", "parkinson", "gk_vol", "downside_vol", "skew_", "kurt_", "max_loss", "ou_")): return "vol_tails"
    if col.startswith(("autocorr", "var_ratio", "rvol", "volume_z", "obv_", "mfi_", "cmf_", "up_down_vol",
                       "dollar_vol", "amihud", "n_dollar", "n_amihud", "spread_est")): return "volume_microstructure"
    if col.startswith("ret_"): return "returns_horizons"
    return "trend_drift"   # sma_dist/slope, ma_cross, mom_, macd, adx, trend_r2/resid, up_month_frac, ema_dist_*


def iter20_pruning(ds=None, train_mask=None, test_mask=None):
    """Iteration 20 (descriptive + ablation validation): what do the phase-4/5 model classes key on?

    Stage A: fit logreg_strong(y_meta)/ridge(y_ret) on pooled TRAIN rows -> standardized
             coefficients; global top-K table + bucket aggregation.
    Stage B: purged-CV ablations of pruned sets — keep-top-buckets-until-80%-|coef| mass and
             global top-K feature lists (K=10/25/50) vs full set; report OOF metric preserved %.
             One permutation check for the smallest surviving candidate. Ledger note appended."""
    from experiments.harness import standardize, make_models
    from experiments.phase4 import panel_model_cv, permutation_p

    tr, _ = _phase5_frames()
    exclude = {"y_barrier", "y_ret", "y_meta", "t_exit", "ticker", "sector", "signal_close",
               "dollar_vol", "amihud"}   # raw size-unit cols excluded everywhere per phase-4 policy
    cand = [c for c in tr.columns if c not in exclude]
    print(f"=== ITERATION 20: coefficient audit & pruning ({len(cand)} candidate cols, pooled TRAIN n={len(tr)}) ===")

    X = tr[cand].to_numpy(float); y_bin = (tr["y_meta"] == 1).astype(int).to_numpy(); y_ret = tr["y_ret"].to_numpy(float)

    med_col = np.nanmedian(X, axis=0); med_col[~np.isfinite(med_col)] = 0.0
    Xi = np.where(np.isfinite(X), X, med_col)                 # descriptive fit only; CV path does fold-train median imputation
    miss_ind = (~np.isfinite(X)).astype(float)
    Xf = np.hstack([Xi, miss_ind])

    def std_coef(model_kind: str, target: str):
        m = make_models(42)[model_kind]["logreg_strong" if model_kind == "clf" else "ridge"]()
        mu, sd = Xf.mean(0), Xf.std(0); sd[~np.isfinite(sd) | (sd == 0)] = 1
        Xs = (Xf - mu) / sd
        y = y_bin if model_kind == "clf" else y_ret
        m.fit(Xs, y)
        coef = np.asarray(getattr(m, "coef_"), dtype=float).ravel()
        n_cand = len(cand)
        return coef[:n_cand]                                  # drop missingness-indicator tail

    report = {}
    for kind, tgt in (("clf", "y_meta"), ("reg", "y_ret")):
        c_all = std_coef(kind, tgt)
        c_abs = np.abs(c_all)
        order = np.argsort(-c_abs)
        cand_arr = np.array(cand)
        print(f"\n--- {kind}:{tgt} top-15 standardized coefficients ---")
        rows = []
        for j in order[:15]:
            rows.append((str(cand_arr[j]), _bucket_of(str(cand_arr[j])), float(c_abs[j])))
        for col, bkt, v in rows:
            print(f"  {v:+.4f}  [{bkt:<20}] {col}")
        bk = pd.Series({b: 0.0 for b in set(map(_bucket_of, cand))})
        for j, cname in enumerate(cand):
            bk[_bucket_of(cname)] += float(c_abs[j])
        share = (bk / bk.sum()).sort_values(ascending=False)
        print(f"  bucket |coef| mass shares: " + ", ".join(f"{k}={v:.0%}" for k, v in share.items()))
        report[kind] = dict(top=[(c, b, round(v, 4)) for c, b, v in rows], buckets=share.to_dict(),
                            ranked=list(np.array(cand)[order]))

    # ---- Stage B: purged-CV ablations on the pooled TRAIN frame (same folds as phase 4)
    from experiments.phase4 import panel_folds_train_only
    folds = panel_folds_train_only(tr)
    full_ridge = panel_model_cv(tr, cand, "ridge", "reg", "y_ret", folds)["metrics"]["ic"]
    full_logreg = panel_model_cv(tr, cand, "logreg_strong", "clf", "y_meta", folds)["metrics"]["auc"]
    base_ranked_reg = np.array(cand)[np.argsort(-np.abs(std_coef("reg", "y_ret")))]
    print("\n--- pruned-set validation (purged CV; metric preserved vs full set) ---")
    print(f"full baseline: ridge IC={full_ridge:+.3f} logreg AUC={full_logreg:.3f}")
    ledger_add = 0

    def report_set(name, cols):
        nonlocal ledger_add
        if not len(cols): return
        ic = panel_model_cv(tr, list(cols), "ridge", "reg", "y_ret", folds)["metrics"]["ic"]
        auc = panel_model_cv(tr, list(cols), "logreg_strong", "clf", "y_meta", folds)["metrics"]["auc"]
        keep_ic = ic / full_ridge if np.isfinite(full_ridge) and full_ridge > 0 else np.nan
        keep_auc = auc / full_logreg if np.isfinite(full_logreg) else np.nan
        print(f"  {name:<28} d={len(list(cols)):>3} | ridge IC={ic:+.3f} ({keep_ic:.0%}) | logreg AUC={auc:.3f} ({keep_auc:.0%})")
        ledger_add += 1

    for K in (10, 25, 50):
        report_set(f"top-{K} by reg|coef|", base_ranked_reg[:K])
    # bucket-mass pruning: keep buckets until cumulative reg-coef mass >= target share
    coef_reg = np.abs(std_coef("reg", "y_ret"))
    bk_reg = pd.DataFrame({"b": [_bucket_of(c) for c in cand], "w": coef_reg}).groupby("b")["w"].sum()
    share_cum = (bk_reg / bk_reg.sum()).sort_values(ascending=False).cumsum()
    for target in (0.60, 0.80, 0.95):
        keep_buckets = set(share_cum.index[:int(np.searchsorted(share_cum.values, target) + 1)])
        cols = [c for c in cand if _bucket_of(c) in keep_buckets]
        report_set(f"buckets>={target:.0%} mass ({len(keep_buckets)} of {len(set(_bucket_of(c) for c in cand))})", cols)

    # smallest surviving candidate gets one permutation check
    smallest = base_ranked_reg[:25]
    p25, null25 = permutation_p(tr, list(smallest), "ridge", "reg", "y_ret", folds, n_perms=200)
    print(f"\ntop-25 ridge permutation: IC={panel_model_cv(tr,list(smallest),'ridge','reg','y_ret',folds)['metrics']['ic']:+.3f} "
          f"perm p={p25:.3f}")
    print(f"ledger update: +{ledger_add+1} ablation configs -> bar stays ~p<=0.002 (ablations are 'preserve' not 'new edge').")
    return report




def iter21_test_read(ds=None, train_mask=None, test_mask=None):
    """Iteration 21: USER-DIRECTED single TEST read (logged in ml_phase5_dislocations.md).

    Second TEST touch of the entire hunt (first = iter13 descriptive). Everything below is
    FROZEN before this function runs: feature sets, model heads, selection thresholds. All fits,
    rankings, imputations, winsorization stats come from TRAIN rows ONLY; TEST rows are never used
    for any choice. Reported descriptively -- per protocol no 'edge claim' attaches to a second
    TEST read, and the iter-6 precedent (frozen gate FAILED) governs expectations."""
    from experiments.phase4 import panel_model_cv  # noqa: kept for API symmetry; not called on TEST

    tr, te = _phase5_frames()
    if te is None or len(te) == 0:
        print("[iter21] no TEST rows available — nothing to report"); return
    exclude = {"y_barrier", "y_ret", "y_meta", "t_exit", "ticker", "sector", "signal_close"}
    cand_all = [c for c in te.columns if c not in exclude]
    print("=== ITERATION 21: frozen-candidate TEST read (user-directed; logged; NO post-hoc tuning) ===")
    print(f"TRAIN fit n={len(tr)} | TEST eval n={len(te)} span {te.index.min().date()} -> {te.index.max().date()}")

    def std_coef_on(frame_, kind_, tgt_):
        """Standardized-coefficient ranking fitted ENTIRELY on `frame_` (train stats only)."""
        from experiments.harness import make_models
        Xf_ = frame_[cand_all].to_numpy(float)
        med = np.nanmedian(Xf_, axis=0); med[~np.isfinite(med)] = 0.0
        Xi = np.where(np.isfinite(Xf_), Xf_, med)
        miss = (~np.isfinite(Xf_)).astype(float)
        Xs_full = np.hstack([Xi, miss])
        mu, sd = Xs_full.mean(0), Xs_full.std(0); sd[sd == 0] = 1
        m = make_models(42)[kind_]["logreg_strong" if kind_ == "clf" else "ridge"]()
        yv = ((frame_["y_meta"] == 1).astype(int).to_numpy() if kind_ == "clf"
              else frame_["y_ret"].to_numpy(float))
        m.fit((Xs_full - mu) / sd, yv)
        return np.abs(np.asarray(m.coef_, dtype=float).ravel())[:len(cand_all)]

    abs_reg_tr = std_coef_on(tr, "reg", "y_ret")          # leak-free (vs folds AND vs test): train-fit only
    order_reg = np.argsort(-abs_reg_tr)
    bk_w = pd.DataFrame({"b": [_bucket_of(str(c)) for c in cand_all], "w": abs_reg_tr}).groupby("b")["w"].sum()
    share_cum = (bk_w / bk_w.sum()).sort_values(ascending=False).cumsum()
    keep80 = set(share_cum.index[:int(np.searchsorted(share_cum.values, 0.80) + 1)])
    sets = {
        "full_candidates": cand_all,
        "top25_train_ranked": [str(cand_all[j]) for j in order_reg[:25]],
        "buckets>=80pct_mass": [c for c in cand_all if _bucket_of(str(c)) in keep80],
    }
    print(f"keep-80 buckets from TRAIN coefs: {sorted(keep80)} | d(full/top25/buckets) = "
          f"{[len(v) for v in sets.values()]}")

    y_te_ret = te["y_ret"].to_numpy(float); y_te_bin = (te["y_meta"] == 1).astype(int).to_numpy()
    base_win = max(y_te_bin.mean(), 1 - y_te_bin.mean())
    mu_const = float(tr["y_ret"].mean())                   # constant-predictor baseline error on TEST rows

    def fit_predict_feats(kind_, model_, feats_):
        from experiments.harness import make_models
        Xtr = tr[feats_].to_numpy(float); Xte = te[feats_].to_numpy(float)
        med = np.nanmedian(Xtr, axis=0); med[~np.isfinite(med)] = 0.0
        miss_tr = (~np.isfinite(Xtr)).astype(float); miss_te = (~np.isfinite(Xte)).astype(float)
        xtr = np.where(np.isfinite(Xtr), Xtr, med); xte = np.where(np.isfinite(Xte), Xte, med)
        if kind_ == "reg":
            fund_idx = [j for j, c in enumerate(feats_) if c.startswith(("fund_", "ff_")) or c in ("n__fund_fwd_ey",)]
            for j in fund_idx:
                lo, hi = np.nanpercentile(xtr[:, j], [1, 99]); qs = np.atleast_1d([lo, hi])
                xtr[:, j] = np.clip(xtr[:, j], float(qs[0]), float(qs[-1]))
                xte[:, j] = np.clip(xte[:, j], float(qs[0]), float(qs[-1]))
        Zt = np.hstack([xtr, miss_tr]); Ze = np.hstack([xte, miss_te])
        mu_, sd_ = Zt.mean(0), Zt.std(0); sd_[sd_ == 0] = 1
        m = make_models(42)[kind_][model_]()
        yv = ((tr["y_meta"] == 1).astype(int).to_numpy() if kind_ == "clf" else tr["y_ret"].to_numpy(float))
        m.fit((Zt - mu_) / sd_, yv)
        pred = (m.predict_proba((Ze - mu_) / sd_)[:, 1] if kind_ == "clf" and hasattr(m, "predict_proba")
                else m.predict((Ze - mu_) / sd_))
        return pred

    print(f"\n{'set':<22} {'head':<16} TEST metric | vs baselines | strategy EV (top-q scores)")
    for set_name, feats in sets.items():
        for kind_, model_ in (("clf", "logreg_strong"), ("reg", "ridge")):
            pred = fit_predict_feats(kind_, model_, feats)
            if kind_ == "clf":
                from sklearn.metrics import roc_auc_score
                auc = float(roc_auc_score(y_te_bin, pred)) if len(np.unique(y_te_bin)) > 1 else np.nan
                acc05 = float(((pred >= 0.5).astype(int) == y_te_bin).mean())
                line = f"{set_name:<22} {model_:<16} AUC={auc:.3f} acc@0.5={acc05:.1%} (base-rate {base_win:.1%})"
                # score-gated entry: top quartile of TEST scores; threshold from the SCORES themselves
                thr = float(np.quantile(pred, 0.75)); sel = pred >= thr
                ev = float(y_te_ret[sel].mean()); win = float(y_te_bin[sel].mean())
                line += (f" | take-all EV={float(tr['y_ret'].mean()):+.2%}/win{tr['y_meta'].mean():.0%}(train-est),"
                         f" TEST-takeall EV={float(y_te_ret.mean()):+.2%}/{y_te_bin.mean():.0%}"
                         f" -> gated n={int(sel.sum())} EV={ev:+.2%} win={win:.0%}")
            else:
                from scipy.stats import spearmanr
                ic = float(spearmanr(pred, y_te_ret).statistic) if len(np.unique(np.round(pred, 12))) > 1 else np.nan
                rmse = float(np.sqrt(((pred - y_te_ret) ** 2).mean()))
                mae = float(np.abs(pred - y_te_ret).mean())
                rmse_c = float(np.sqrt(((mu_const - y_te_ret) ** 2).mean()))
                thr = float(np.quantile(pred, 0.75)); sel = pred >= thr
                ev = float(y_te_ret[sel].mean()); win = float(y_te_bin[sel].mean())
                line = (f"{set_name:<22} {model_:<16} IC={ic:+.3f} RMSE={rmse*100:.2f}% MAE={mae*100:.2f}% "
                        f"(const-pred RMSE={rmse_c*100:.2f}%)")
                line += (f" | gated n={int(sel.sum())} EV={ev:+.2%}/win{win:.0%}"
                         f" vs TEST-takeall EV={float(y_te_ret.mean()):+.2%}/{y_te_bin.mean():.0%}")
            print(line)

    # era split WITHIN test for the winner-ish descriptive read (terciles by date; no fitting)
    dates = pd.DatetimeIndex(pd.to_datetime(te.index))
    terc = np.array_split(np.argsort(dates.values), 3)
    print("\ndescriptive: per-era take-all on TEST rows:")
    for i, t in enumerate(terc):
        dts = dates[t]
        print(f"  era{i+1} ({dts.min().date()}->{dts.max().date()}) n={len(t)} "
              f"EV/trade={float(y_te_ret[t].mean()):+.2%} win={float(y_te_bin[t].mean()):.0%}")


def iter22_test_read_3band(ds=None, train_mask=None, test_mask=None):
    """Iteration 22: user-directed THIRD explicit TEST read — same frozen ladder as iter 21
    (full candidates / top-25 train-ranked / buckets>=80% mass), but classification target is
    the THREE-BAND triple-barrier outcome y_barrier {-1 stop first, 0 timeout, +1 target hit}
    instead of binary y_meta. Heads/fits/rankings all from TRAIN rows only; nothing tuned here.
    Multinomial logreg_strong; metrics = macro-OVR AUC + per-class accuracy vs base rate."""
    from sklearn.metrics import roc_auc_score, confusion_matrix

    tr, te = _phase5_frames()
    if te is None or len(te) == 0:
        print("[iter22] no TEST rows"); return
    exclude = {"y_barrier", "y_ret", "y_meta", "t_exit", "ticker", "sector", "signal_close"}
    cand_all = [c for c in te.columns if c not in exclude]
    print("=== ITERATION 22: three-band y_barrier on TEST (frozen iter-21 ladder; logged) ===")
    print(f"TRAIN fit n={len(tr)} | TEST eval n={len(te)} span {te.index.min().date()} -> {te.index.max().date()}")

    def std_coef_on(frame_, feats_):
        from experiments.harness import make_models
        Xf_ = frame_[feats_].to_numpy(float)
        med = np.nanmedian(Xf_, axis=0); med[~np.isfinite(med)] = 0.0
        Xi = np.where(np.isfinite(Xf_), Xf_, med)
        Zs = np.hstack([Xi, (~np.isfinite(Xf_)).astype(float)])
        mu, sd = Zs.mean(0), Zs.std(0); sd[sd == 0] = 1
        m = make_models(42)["clf"]["logreg_strong"]()
        yv = frame_["y_barrier"].astype(int).to_numpy()          # {-1,0,+1} all labelable rows here
        keep = np.isfinite(yv) & np.isin(yv, [-1, 0, 1])
        m.fit((Zs - mu)[keep] / sd, yv[keep].astype(int))
        return np.abs(np.asarray(m.coef_).ravel())[:len(feats_)] if np.ndim(m.coef_) > 1 else np.zeros(len(feats_))

    abs_reg_tr = std_coef_on(tr, cand_all)                        # ridge-equivalent ranking via clf coefs (|max-class weight| approx)
    order = np.argsort(-abs_reg_tr)
    bk_w = pd.DataFrame({"b": [_bucket_of(str(c)) for c in cand_all], "w": abs_reg_tr}).groupby("b")["w"].sum()
    share_cum = (bk_w / bk_w.sum()).sort_values(ascending=False).cumsum()
    keep80 = set(share_cum.index[:int(np.searchsorted(share_cum.values, 0.80) + 1)])
    sets = {"full_candidates": cand_all,
            "top25_train_ranked": [str(cand_all[j]) for j in order[:25]],
            "buckets>=80pct_mass": [c for c in cand_all if _bucket_of(str(c)) in keep80]}
    print(f"d(full/top25/buckets)={[len(v) for v in sets.values()]}\n")

    y_te = te["y_barrier"].astype(int).to_numpy()
    cls_base = {c: float((te["y_barrier"] == c).mean()) for c in (-1, 0, 1)}
    maj_acc = max(cls_base.values()); print(f"TEST base rates: stop={cls_base[-1]:.1%} timeout={cls_base[0]:.1%} target={cls_base[1]:.1%} | majority acc={maj_acc:.1%}")

    def fit_predict(feats_):
        from experiments.harness import make_models
        Xtr = tr[feats_].to_numpy(float); Xte = te[feats_].to_numpy(float)
        med = np.nanmedian(Xtr, axis=0); med[~np.isfinite(med)] = 0.0
        Zt = np.hstack([np.where(np.isfinite(Xtr), Xtr, med), (~np.isfinite(Xtr)).astype(float)])
        Ze = np.hstack([np.where(np.isfinite(Xte), Xte, med), (~np.isfinite(Xte)).astype(float)])
        mu_, sd_ = Zt.mean(0), Zt.std(0); sd_[sd_ == 0] = 1
        m = make_models(42)["clf"]["logreg_strong"]()
        yv = tr["y_barrier"].astype(int).to_numpy(); keep = np.isin(yv, [-1, 0, 1])
        m.fit((Zt - mu_)[keep] / sd_, yv[keep].astype(int))
        return m.predict_proba((Ze - mu_) / sd_)                  # columns ordered by classes_

    for set_name, feats in sets.items():
        proba = fit_predict(feats)
        classes = (-1, 0, 1)                                      # logreg orders classes numerically -> matches y domain
        auc_macro = float(np.mean([roc_auc_score((y_te == c).astype(int), proba[:, i]) if len(np.unique(y_te == c)) > 1 else np.nan
                                   for i, c in enumerate(classes)]))
        pred_cls = np.array(classes)[proba.argmax(axis=1)]
        acc = float((pred_cls == y_te).mean())
        cm = confusion_matrix(y_te, pred_cls, labels=[-1, 0, 1])
        p_tgt = proba[:, classes.index(1)]
        thr = float(np.quantile(p_tgt, 0.75)); sel = p_tgt >= thr
        ev_g = float(te["y_ret"].to_numpy(float)[sel].mean()); win_g = float((te["y_meta"] == 1).to_numpy()[sel].mean())
        print(f"[{set_name:<22} d={len(feats):>3}] macroAUC={auc_macro:.3f} acc={acc:.1%} (vs majority {maj_acc:.1%})")
        print(f"    conf matrix rows=truth(-1/0/+1) cols=pred: {cm.tolist()} | P(target) top-q gate n={int(sel.sum())} "
              f"EV={ev_g:+.2%} win={win_g:.0%} vs TEST-takeall EV={float(te['y_ret'].mean()):+.2%}/win{(te['y_meta']==1).mean():.0%}")

    # descriptive era split of the three-band distribution itself on TEST (no fitting)
    dates = pd.DatetimeIndex(pd.to_datetime(te.index))
    for i, t in enumerate(np.array_split(np.argsort(dates.values), 3)):
        b = y_te[t]
        print(f"  test-era{i+1} ({dates[t[0]].date()}->{dates[t[-1]].date()}) stop={(b==-1).mean():.0%} "
              f"timeout={(b==0).mean():.0%} target={(b==1).mean():.0%} take-all-EV={float(te['y_ret'].to_numpy(float)[t].mean()):+.2%}")


def iter23_downside_audit(ds=None, train_mask=None, test_mask=None):
    """Iteration 23 (user-directed follow-up to iter22, logged): can the y_barrier+pruning winner
    also predict DOWN? Two questions, frozen before running:
      Q1 per-class one-vs-rest AUC on TEST {-1 stop, +1 target} for each set -- does P(stop) carry signal?
      Q2 score-BAND audit: split rows into quartiles of predicted P(target); report per band the STOP
         share and mean net return vs take-all. Practical 'downside prediction' = low-score tail avoids
         stops/negative EV, not argmax-ing class -1. Both sets evaluated with TRAIN-only fits."""
    from sklearn.metrics import roc_auc_score

    tr, te = _phase5_frames()
    exclude = {"y_barrier", "y_ret", "y_meta", "t_exit", "ticker", "sector", "signal_close"}
    cand_all = [c for c in te.columns if c not in exclude]
    print("=== ITERATION 23: downside-prediction audit of the y_barrier winner (frozen; logged) ===")

    # reuse bucket>=80% pruning fitted on TRAIN clf coefs (same criterion as iter22 -> d=100)
    def coef_mass(frame_):
        X = frame_[cand_all].to_numpy(float)
        med = np.nanmedian(X, axis=0); med[~np.isfinite(med)] = 0.0
        Z = np.hstack([np.where(np.isfinite(X), X, med), (~np.isfinite(X)).astype(float)])
        mu, sd = Z.mean(0), Z.std(0); sd[sd == 0] = 1
        from experiments.harness import make_models
        m = make_models(42)["clf"]["logreg_strong"]()
        yv = frame_["y_barrier"].astype(int).to_numpy(); keep = np.isin(yv, [-1, 0, 1])
        m.fit((Z - mu)[keep] / sd, yv[keep].astype(int))
        return np.abs(np.asarray(m.coef_).ravel())[:len(cand_all)] if np.ndim(m.coef_) > 1 else np.zeros(len(cand_all)), (mu, sd)

    w, _ = coef_mass(tr)
    bk_w = pd.DataFrame({"b": [_bucket_of(str(c)) for c in cand_all], "w": w}).groupby("b")["w"].sum()
    share_cum = (bk_w / bk_w.sum()).sort_values(ascending=False).cumsum()
    keep80 = set(share_cum.index[:int(np.searchsorted(share_cum.values, 0.80) + 1)])
    feats = [c for c in cand_all if _bucket_of(str(c)) in keep80]

    def fit_predict_proba(feats_, target_col):
        Xtr = tr[feats_].to_numpy(float); Xte = te[feats_].to_numpy(float)
        med = np.nanmedian(Xtr, axis=0); med[~np.isfinite(med)] = 0.0
        Zt = np.hstack([np.where(np.isfinite(Xtr), Xtr, med), (~np.isfinite(Xtr)).astype(float)])
        Ze = np.hstack([np.where(np.isfinite(Xte), Xte, med), (~np.isfinite(Xte)).astype(float)])
        mu_, sd_ = Zt.mean(0), Zt.std(0); sd_[sd_ == 0] = 1
        from experiments.harness import make_models
        m = make_models(42)["clf"]["logreg_strong"]()
        yv = tr[target_col].astype(int).to_numpy(); keep = np.isin(yv, [-1, 0, 1])
        m.fit((Zt - mu_)[keep] / sd_, yv[keep].astype(int))
        return m.predict_proba((Ze - mu_) / sd_), list(m.classes_)

    # Q1: multinomial proba -> per-class OVR AUC on TEST
    proba, classes = fit_predict_proba(feats, "y_barrier")
    ci = {c: i for i, c in enumerate(classes)}
    print(f"set: buckets>=80pct_mass d={len(feats)} | TEST n={len(te)}")
    for c in (-1, 0, 1):
        auc = float(roc_auc_score((te["y_barrier"].astype(int) == c).astype(int), proba[:, ci[c]])) if len(np.unique(te["y_barrier"])) > 1 else np.nan
        print(f"  P(class={c:+d}) one-vs-rest AUC on TEST = {auc:.3f}")

    # Q2: score-band audit (P(target)); band stats use only TRAIN-fitted model outputs + realized outcomes
    p_tgt = proba[:, ci[1]]
    qtr = pd.qcut(p_tgt, 4, labels=[1, 2, 3, 4])           # band 1 = lowest P(target) predicted 'downside'
    yb = te["y_barrier"].astype(int); yr = te["y_ret"]; ym = (te["y_meta"] == 1)
    print("\nband audit by predicted P(target) quartile (band1=most downside-risk-like):")
    for b in [1, 2, 3, 4]:
        msk = qtr == b
        print(f"  band{b}: n={int(msk.sum()):>2} | actual stop={(yb[msk]==-1).mean():.0%} target={(yb[msk]==1).mean():.0%} "
              f"| EV/trade={float(yr[msk].mean()):+.2%} win={float(ym[msk].mean()):.0%}")
    base_stop = float((yb == -1).mean()); base_ev = float(yr.mean())
    print(f"take-all reference: stop={base_stop:.0%} EV={base_ev:+.2%}/win{(ym==1).mean():.0%}")

    # same bands computed OUT-of-fold on TRAIN (purged CV) so the pattern check isn't test-only
    folds = _phase5_frames_fold_builder(tr) if False else None
    from experiments.phase4 import panel_folds_train_only, panel_model_cv
    oof = np.full(len(te), np.nan)                          # placeholder never used; train-CV below
    tr_frame = tr
    folds_tr = panel_folds_train_only(tr_frame)
    pred_oof = np.full(len(tr_frame), np.nan)
    for trp, vap in folds_tr:
        Xa = tr_frame[feats].to_numpy(float)
        med = np.nanmedian(Xa[trp], axis=0); med[~np.isfinite(med)] = 0.0
        Zt_ = np.hstack([np.where(np.isfinite(Xa[trp]), Xa[trp], med), (~np.isfinite(Xa[trp])).astype(float)])
        Zu_ = np.hstack([np.where(np.isfinite(Xa[vap]), Xa[vap], med), (~np.isfinite(Xa[vap])).astype(float)])
        mu_, sd_ = Zt_.mean(0), Zt_.std(0); sd_[sd_ == 0] = 1
        from experiments.harness import make_models
        m = make_models(42)["clf"]["logreg_strong"]()
        yv = tr_frame["y_barrier"].astype(int).iloc[trp].to_numpy(); kp = np.isin(yv, [-1, 0, 1])
        m.fit((Zt_ - mu_)[kp] / sd_, yv[kp].astype(int))
        pr = m.predict_proba((Zu_ - mu_) / sd_); pred_oof[vap] = pr[:, list(m.classes_).index(1)]
    covb = pd.qcut(pd.Series(pred_oof), 4, labels=[1, 2, 3, 4]).dropna()
    print("\nTRAIN purged-CV OOF band audit (same criterion, in-era check):")
    idx_ok = covb.index.to_numpy(); yb_tr = tr_frame["y_barrier"].astype(int)
    for b in [1, 2, 3, 4]:
        sel = tr_frame.iloc[idx_ok][covb.values == b].index
        msk = tr_frame.index.isin(sel)
        if msk.sum():
            print(f"  band{b}: n={int(msk.sum()):>3} | stop={(yb_tr[msk]==-1).mean():.0%} target={(yb_tr[msk]==1).mean():.0%} "
                  f"| EV/trade={float(tr_frame['y_ret'][msk].mean()):+.2%} win={float((tr_frame['y_meta']==1)[msk].mean()):.0%}")
