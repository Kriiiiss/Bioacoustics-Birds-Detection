"""Shared evaluation for M1 / M2 / M4 (use unchanged so results are comparable).

Inputs are sigmoid outputs on dev and test plus the label rows. Thresholds are tuned on dev
(F1-optimal per known species, and for the unknown head), then applied to test.

Reported on test
  known_macro_ap (+ 95% bootstrap CI over sessions/recordings), per-species AP,
  known macro-AP within each eval_type,
  unknown AP for the unknown head and for the 1 - max_k p_k baseline,
  E2 false-alarm rate at 90% unknown recall (unfamiliar known combinations flagged as unknown),
  per test case (E1-E4, empty) pass rates at the dev thresholds.
"""
import numpy as np

from common import average_precision, best_f1_threshold, macro_ap


def labels(rows, known):
    Y = np.array([[int(r[k]) for k in known] for r in rows])
    u = np.array([int(r["unknown"]) for r in rows])
    ev = np.array([r["eval_type"] for r in rows])
    return Y, u, ev


def fpr_at_recall(u, score, mask, recall=0.9):
    """Fraction of clips in `mask` flagged unknown at the threshold giving `recall` on unknown clips."""
    pos = np.sort(score[u == 1])[::-1]
    if len(pos) == 0 or mask.sum() == 0:
        return float("nan")
    thr = pos[int(np.ceil(recall * len(pos))) - 1]
    return float((score[mask] >= thr).mean())


def bootstrap_macro_ap(Y, S, groups, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in ug}
    vals = []
    for _ in range(n):
        pick = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])
        vals.append(macro_ap(Y[pick], S[pick])[0])
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def evaluate(dev_rows, dev_pk, dev_pu, test_rows, test_pk, test_pu, known, group_col):
    Yd, ud, _ = labels(dev_rows, known)
    Y, u, ev = labels(test_rows, known)
    pu = test_pu.ravel()

    # thresholds from dev
    thr_k = np.array([best_f1_threshold(Yd[:, k], dev_pk[:, k]) for k in range(len(known))])
    thr_u = best_f1_threshold(ud, dev_pu.ravel())

    m = {}
    m["known_macro_ap"], aps = macro_ap(Y, test_pk)
    m["known_macro_ap_ci95"] = bootstrap_macro_ap(Y, test_pk, np.array([r[group_col] for r in test_rows]))
    m["per_species_ap"] = dict(zip(known, aps))
    m["known_macro_ap_by_eval_type"] = {
        e: macro_ap(Y[ev == e], test_pk[ev == e])[0] for e in ("E1", "E2", "E4") if (ev == e).any()}

    max_p = 1 - test_pk.max(1)
    m["unknown_ap_head"] = average_precision(u, pu)
    m["unknown_ap_1_minus_maxp"] = average_precision(u, max_p)
    m["E2_false_alarm_at_90recall_head"] = fpr_at_recall(u, pu, ev == "E2")
    m["E2_false_alarm_at_90recall_1_minus_maxp"] = fpr_at_recall(u, max_p, ev == "E2")

    pred_k = test_pk >= thr_k
    pred_u = pu >= thr_u
    exact = (pred_k == Y.astype(bool)).all(1)
    cases = {}
    for e in ("E1", "E2", "E3", "E4", "empty"):
        s = ev == e
        if not s.any():
            continue
        c = {"n": int(s.sum())}
        if e in ("E1", "E2"):
            c["known_exact_match"] = float(exact[s].mean())
            c["known_recall"] = float((pred_k[s] & Y[s].astype(bool)).sum() / Y[s].sum())
            c["false_unknown_rate"] = float(pred_u[s].mean())
            c["pass"] = float((exact[s] & ~pred_u[s]).mean())
        elif e == "E3":
            c["unknown_detected"] = float(pred_u[s].mean())
            c["false_known_rate"] = float(pred_k[s].any(1).mean())
            c["pass"] = float((pred_u[s] & ~pred_k[s].any(1)).mean())
        elif e == "E4":
            c["unknown_detected"] = float(pred_u[s].mean())
            c["known_exact_match"] = float(exact[s].mean())
            c["pass"] = float((pred_u[s] & exact[s]).mean())
        else:
            c["false_alarm_rate"] = float((pred_k[s].any(1) | pred_u[s]).mean())
            c["pass"] = 1 - c["false_alarm_rate"]
        cases[e] = c
    m["test_cases"] = cases
    m["thresholds"] = {"known": dict(zip(known, thr_k.tolist())), "unknown": thr_u}
    return m
