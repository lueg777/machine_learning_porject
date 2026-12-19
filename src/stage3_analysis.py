"""Stage 3: evaluation, calibration, decisions, conformal, fairness and robustness.

All results are written to results/tables and results/figures.  The protocol
is intentionally conservative:

* models were selected by 3-fold CV on the chronological dev block;
* calibration parameters are fitted on the first half of the cal block;
* conformal quantiles use the second half of the cal block;
* every number reported as "test" uses the untouched final 20% block.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.inspection import PartialDependenceDisplay, permutation_importance
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from .calibration import (
    apply_calibrator,
    calibration_intercept_slope,
    em_label_shift,
    fit_calibrators,
    logit,
    prior_adjust,
)
from .config import (
    CALL_COST_EUR,
    FIGURES,
    MODELS,
    PREDICTIONS,
    REWARD_EUR,
    SEED,
    TABLES,
    TARGET,
)
from .data import (
    engineer_features,
    feature_columns,
    load_raw,
    make_pipeline,
    random_split,
    temporal_splits,
)
from .metrics import (
    bootstrap_ci,
    conformal_quantile,
    crc_fnr_threshold,
    ece_mce,
    lac_prediction_sets,
    mondrian_quantiles,
    paired_bootstrap_diff,
    reliability_table,
    weighted_conformal_quantiles,
)
from .models import model_specs
from .plotting import COHORT_COLORS, new_fig, plt, savefig


def _pct(x: float) -> str:
    return f"{100 * x:.2f}%"


def _save(df: pd.DataFrame, name: str) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLES / name, index=False)


def _pred(name: str, split: str) -> pd.DataFrame:
    return pd.read_csv(PREDICTIONS / f"{name}_{split}.csv")


def _metric_auc(y, p):
    return roc_auc_score(y, p)


def _metric_pr(y, p):
    return average_precision_score(y, p)


def _metric_brier(y, p):
    return brier_score_loss(y, p)


def _metric_ece(y, p):
    return ece_mce(y, p)[0]


def _reliability_points(y, p, n_bins=10):
    """Quantile-binned reliability points for plotting."""
    y = np.asarray(y).astype(float)
    p = np.asarray(p, dtype=float)
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 2:
        return []
    bins = np.clip(np.digitize(p, edges[1:-1], right=False), 0, len(edges) - 2)
    out = []
    for b in range(len(edges) - 1):
        m = bins == b
        if m.any():
            out.append((float(p[m].mean()), float(y[m].mean()), int(m.sum())))
    return out


def _profit(y, pred) -> dict:
    y = np.asarray(y).astype(int)
    pred = np.asarray(pred).astype(bool)
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum((~pred) & (y == 1)))
    n = len(y)
    profit = REWARD_EUR * tp - CALL_COST_EUR * (tp + fp)
    return {
        "n": int(n),
        "calls": int(pred.sum()),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "profit": float(profit),
        "profit_per_customer": float(profit / n),
        "precision": float(tp / (tp + fp)) if (tp + fp) else np.nan,
        "recall": float(tp / (tp + fn)) if (tp + fn) else np.nan,
        "fnr": float(fn / (tp + fn)) if (tp + fn) else np.nan,
        "selection_rate": float(pred.mean()),
        "lift": float((tp / max(tp + fp, 1)) / max(y.mean(), 1e-9)) if (tp + fp) else np.nan,
    }


def _group_metrics(y, p, pred, threshold):
    y = np.asarray(y).astype(int)
    pred = np.asarray(pred).astype(bool)
    n = len(y)
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    tn = int(np.sum((~pred) & (y == 0)))
    fn = int(np.sum((~pred) & (y == 1)))
    both = np.unique(y).size == 2
    return {
        "n": int(n),
        "positives": int(y.sum()),
        "prevalence": float(y.mean()) if n else np.nan,
        "roc_auc": float(roc_auc_score(y, p)) if both else np.nan,
        "selection_rate": float(pred.mean()) if n else np.nan,
        "tpr": float(tp / (tp + fn)) if (tp + fn) else np.nan,
        "fpr": float(fp / (fp + tn)) if (fp + tn) else np.nan,
        "precision": float(tp / (tp + fp)) if (tp + fp) else np.nan,
        "ece": float(ece_mce(y, p)[0]) if both else np.nan,
        "threshold": float(threshold),
    }


def _best_config(model_name: str):
    summary = pd.read_csv(TABLES / "model_cv_summary.csv")
    row = summary.loc[summary["model"] == model_name].iloc[0]
    return json.loads(row["best_params"])


def _pipeline_from_best(model_name: str, num_cols: list[str], cat_cols: list[str]):
    params = _best_config(model_name)
    est = model_specs()[model_name]["factory"]()
    est.set_params(**params)
    return make_pipeline(est, num_cols, cat_cols)


def _metrics_row(y, p, threshold=0.5):
    from .metrics import binary_metrics

    m = binary_metrics(y, p, threshold=threshold)
    ece, mce = ece_mce(y, p)
    return {
        **m,
        "ece": float(ece),
        "mce": float(mce),
        "mean_pred": float(np.asarray(p).mean()),
        "prevalence": float(np.asarray(y).mean()),
    }


def main() -> None:
    warnings.filterwarnings("ignore", category=FutureWarning)
    raw = load_raw()
    df_pre = engineer_features(raw, include_duration=False, engineered=True)
    splits = temporal_splits(df_pre)
    num_cols, cat_cols = feature_columns(df_pre)
    y_dev = splits["dev"][TARGET].to_numpy()
    y_cal = splits["cal"][TARGET].to_numpy()
    y_test = splits["test"][TARGET].to_numpy()
    X_test = splits["test"][num_cols + cat_cols]
    X_dev = splits["dev"][num_cols + cat_cols]

    summary = pd.read_csv(TABLES / "model_cv_summary.csv").sort_values("cv_roc_auc_mean", ascending=False)
    model_names = summary["model"].tolist()
    best = model_names[0]
    best_pipe = joblib.load(MODELS / f"{best}.joblib")
    best_cal = _pred(best, "cal")["p"].to_numpy()
    best_test = _pred(best, "test")["p"].to_numpy()
    print(f"Best model by dev CV ROC-AUC: {best}")

    # ------------------------------------------------------------------
    # 1. Model comparison on the untouched test block
    # ------------------------------------------------------------------
    model_rows = []
    for name in model_names:
        p = _pred(name, "test")["p"].to_numpy()
        row = _metrics_row(y_test, p)
        auc = bootstrap_ci(y_test, p, _metric_auc, n_boot=400, seed=SEED)
        pr = bootstrap_ci(y_test, p, _metric_pr, n_boot=400, seed=SEED)
        brier = bootstrap_ci(y_test, p, _metric_brier, n_boot=400, seed=SEED)
        ece_ci = bootstrap_ci(y_test, p, _metric_ece, n_boot=400, seed=SEED)
        cv_row = summary.loc[summary["model"] == name].iloc[0]
        row.update(
            {
                "model": name,
                "label": cv_row["label"],
                "cv_roc_auc_mean": float(cv_row["cv_roc_auc_mean"]),
                "cv_pr_auc_mean": float(cv_row["cv_pr_auc_mean"]),
                "auc_ci_low": auc[1],
                "auc_ci_high": auc[2],
                "pr_auc_ci_low": pr[1],
                "pr_auc_ci_high": pr[2],
                "brier_ci_low": brier[1],
                "brier_ci_high": brier[2],
                "ece_ci_low": ece_ci[1],
                "ece_ci_high": ece_ci[2],
            }
        )
        model_rows.append(row)
    model_table = pd.DataFrame(model_rows).sort_values("roc_auc", ascending=False)
    _save(model_table, "model_test_metrics.csv")

    # Paired bootstrap: best vs every other model, AUC difference.
    paired_rows = []
    for name in model_names:
        if name == best:
            continue
        p_other = _pred(name, "test")["p"].to_numpy()
        diff = paired_bootstrap_diff(y_test, best_test, p_other, _metric_auc, n_boot=400, seed=SEED)
        paired_rows.append(
            {
                "best": best,
                "other": name,
                "delta_auc": diff[0],
                "ci_low": diff[1],
                "ci_high": diff[2],
                "significant_0.05": bool(diff[1] > 0 or diff[2] < 0),
            }
        )
    _save(pd.DataFrame(paired_rows), "paired_model_comparison.csv")

    # ROC / PR curves.
    fig, axes = new_fig(1, 2, figsize=(12, 5))
    for i, name in enumerate(model_names):
        p = _pred(name, "test")["p"].to_numpy()
        fpr, tpr, _ = roc_curve(y_test, p)
        prec, rec, _ = precision_recall_curve(y_test, p)
        label = summary.loc[summary["model"] == name, "label"].iloc[0]
        axes[0].plot(fpr, tpr, label=f"{label} (AUC={roc_auc_score(y_test, p):.3f})", color=COHORT_COLORS[i % 6])
        axes[1].plot(rec, prec, label=f"{label} (AP={average_precision_score(y_test, p):.3f})", color=COHORT_COLORS[i % 6])
    axes[0].plot([0, 1], [0, 1], "k--", linewidth=1, label="随机猜测")
    axes[0].set_xlabel("假正率 FPR")
    axes[0].set_ylabel("真正率 TPR")
    axes[0].set_title("测试集 ROC 曲线")
    axes[1].axhline(y_test.mean(), color="k", linestyle="--", linewidth=1, label=f"基准正例率={y_test.mean():.3f}")
    axes[1].set_xlabel("召回率 Recall")
    axes[1].set_ylabel("精确率 Precision")
    axes[1].set_title("测试集 Precision-Recall 曲线")
    axes[0].legend(loc="lower right", fontsize=8)
    axes[1].legend(loc="upper right", fontsize=8)
    savefig(fig, "roc_pr_curves.png")

    # Model comparison bar chart with bootstrap CIs.
    fig, axes = new_fig(1, 2, figsize=(11, 4.5))
    order = model_table["model"].tolist()
    labels = [summary.loc[summary["model"] == m, "label"].iloc[0] for m in order]
    x = np.arange(len(order))
    axes[0].bar(x, model_table["roc_auc"], color=COHORT_COLORS[0], alpha=0.85)
    axes[0].errorbar(
        x,
        model_table["roc_auc"],
        yerr=[model_table["roc_auc"] - model_table["auc_ci_low"], model_table["auc_ci_high"] - model_table["roc_auc"]],
        fmt="none",
        ecolor="black",
        capsize=3,
    )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=20, ha="right")
    axes[0].set_ylabel("ROC-AUC")
    axes[0].set_title("测试集 ROC-AUC（95% Bootstrap CI）")
    axes[0].set_ylim(0, 1)
    axes[1].bar(x, model_table["pr_auc"], color=COHORT_COLORS[1], alpha=0.85)
    axes[1].errorbar(
        x,
        model_table["pr_auc"],
        yerr=[model_table["pr_auc"] - model_table["pr_auc_ci_low"], model_table["pr_auc_ci_high"] - model_table["pr_auc"]],
        fmt="none",
        ecolor="black",
        capsize=3,
    )
    axes[1].axhline(y_test.mean(), color="k", linestyle="--", label="基准正例率")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=20, ha="right")
    axes[1].set_ylabel("PR-AUC")
    axes[1].set_title("测试集 PR-AUC（95% Bootstrap CI）")
    axes[1].set_ylim(0, 1)
    axes[1].legend()
    savefig(fig, "model_comparison.png")

    # ------------------------------------------------------------------
    # 2. Calibration, label-prior EM and oracle prior diagnostics
    # ------------------------------------------------------------------
    cal_half = len(y_cal) // 2
    p_cal_fit = best_cal[:cal_half]
    y_cal_fit = y_cal[:cal_half]
    p_cal_conf = best_cal[cal_half:]
    y_cal_conf = y_cal[cal_half:]
    calibrators = fit_calibrators(p_cal_fit, y_cal_fit)
    p_test_platt = apply_calibrator(calibrators, "platt", best_test)
    p_test_iso = apply_calibrator(calibrators, "isotonic", best_test)
    p_conf_platt = apply_calibrator(calibrators, "platt", p_cal_conf)
    p_test_platt = apply_calibrator(calibrators, "platt", best_test)

    em_raw = em_label_shift(best_test, y_dev.mean())
    em_raw_from_cal = em_label_shift(best_test, y_cal_fit.mean())
    em_platt = em_label_shift(p_test_platt, y_cal_fit.mean())
    em_iso = em_label_shift(p_test_iso, y_cal_fit.mean())

    methods = {
        "raw": {"p": best_test, "label": "原始概率"},
        "platt": {"p": p_test_platt, "label": "Platt 校准"},
        "isotonic": {"p": p_test_iso, "label": "Isotonic 校准"},
        "em_raw": {"p": em_raw["posterior"], "label": "EM 先验适应（原始概率）"},
        "oracle_raw": {
            "p": prior_adjust(best_test, y_dev.mean(), y_test.mean()),
            "label": "真实先验校正（oracle，不可部署）",
        },
        "platt_oracle": {
            "p": prior_adjust(p_test_platt, y_cal_fit.mean(), y_test.mean()),
            "label": "Platt+真实先验（oracle，不可部署）",
        },
    }

    cal_rows = []
    rel_rows = []
    for key, item in methods.items():
        p = item["p"]
        row = _metrics_row(y_test, p)
        intercept, slope = calibration_intercept_slope(y_test, p)
        row.update(
            {
                "method": key,
                "label": item["label"],
                "intercept": intercept,
                "slope": slope,
            }
        )
        cal_rows.append(row)
        for r in reliability_table(y_test, p, n_bins=10):
            rel_rows.append({"method": key, **r})
    cal_table = pd.DataFrame(cal_rows)
    _save(cal_table, "calibration_metrics.csv")
    _save(pd.DataFrame(rel_rows), "reliability_bins.csv")

    em_rows = []
    histories = []
    em_cases = {
        "raw_src_dev": (best_test, y_dev.mean(), em_raw),
        "raw_src_calfit": (best_test, y_cal_fit.mean(), em_raw_from_cal),
        "platt_src_calfit": (p_test_platt, y_cal_fit.mean(), em_platt),
        "isotonic_src_calfit": (p_test_iso, y_cal_fit.mean(), em_iso),
    }
    for key, (p, src, res) in em_cases.items():
        post = res["posterior"]
        ece_em, _ = ece_mce(y_test, post)
        em_rows.append(
            {
                "method": key,
                "source_prior": float(src),
                "estimated_prior": float(res["estimated_prior"]),
                "true_test_prior": float(y_test.mean()),
                "iterations": int(res["iterations"]),
                "converged": bool(res["converged"]),
                "mean_posterior": float(post.mean()),
                "brier": float(brier_score_loss(y_test, np.clip(post, 1e-6, 1 - 1e-6))),
                "log_loss": float(log_loss(y_test, np.clip(post, 1e-6, 1 - 1e-6), labels=[0, 1])),
                "ece": float(ece_em),
            }
        )
        for i, val in enumerate(res["history"]):
            histories.append({"method": key, "iteration": i + 1, "prior": float(val)})
    _save(pd.DataFrame(em_rows), "label_shift_em.csv")
    _save(pd.DataFrame(histories), "label_shift_history.csv")

    # Reliability diagram + predicted probability distributions.
    fig, axes = new_fig(1, 2, figsize=(12, 5))
    for i, (key, item) in enumerate(methods.items()):
        pts = _reliability_points(y_test, item["p"], n_bins=10)
        if pts:
            xs, ys, _ = zip(*pts)
            axes[0].plot(xs, ys, marker="o", markersize=4, label=item["label"], color=COHORT_COLORS[i % 6])
    axes[0].plot([0, 1], [0, 1], "k--", linewidth=1)
    axes[0].set_xlabel("平均预测概率")
    axes[0].set_ylabel("实际认购率")
    axes[0].set_title("测试集可靠性曲线（分位数分箱）")
    axes[0].legend(fontsize=7, loc="upper left")
    for i, key in enumerate(["raw", "platt", "em_raw", "oracle_raw"]):
        axes[1].hist(methods[key]["p"], bins=40, alpha=0.45, label=methods[key]["label"], color=COHORT_COLORS[i % 6])
    axes[1].axvline(y_test.mean(), color="black", linestyle="--", linewidth=1, label=f"测试集正例率={y_test.mean():.3f}")
    axes[1].set_xlabel("预测认购概率")
    axes[1].set_ylabel("样本数")
    axes[1].set_title("测试集预测概率分布")
    axes[1].legend(fontsize=7)
    savefig(fig, "calibration_curves.png")

    # ------------------------------------------------------------------
    # 3. Cost-sensitive decisions and capacity-constrained targeting
    # ------------------------------------------------------------------
    decision_methods = {
        "raw": best_test,
        "platt": p_test_platt,
        "em_raw": em_raw["posterior"],
        "oracle_raw": prior_adjust(best_test, y_dev.mean(), y_test.mean()),
        "platt_oracle": prior_adjust(p_test_platt, y_cal_fit.mean(), y_test.mean()),
    }
    cost_threshold = CALL_COST_EUR / REWARD_EUR
    thresholds = np.linspace(0.01, 0.99, 197)
    curve_rows = []
    for key, p in decision_methods.items():
        for t in thresholds:
            pred = p >= t
            prof = _profit(y_test, pred)
            tn = int(np.sum((~pred) & (y_test == 0)))
            net_benefit = (prof["tp"] / len(y_test)) - (prof["fp"] / len(y_test)) * (t / (1 - t))
            curve_rows.append(
                {
                    "method": key,
                    "threshold": float(t),
                    "profit_per_customer": prof["profit_per_customer"],
                    "net_benefit": float(net_benefit),
                    "precision": prof["precision"],
                    "recall": prof["recall"],
                    "fnr": prof["fnr"],
                    "calls": prof["calls"],
                }
            )
    curves = pd.DataFrame(curve_rows)
    _save(curves, "decision_curves.csv")

    summary_rows = []
    for key, p in decision_methods.items():
        m = _profit(y_test, p >= cost_threshold)
        best_t = float(curves.loc[curves["method"] == key, "threshold"].iloc[curves.loc[curves["method"] == key, "profit_per_customer"].argmax()])
        best_profit = float(curves.loc[curves["method"] == key, "profit_per_customer"].max())
        summary_rows.append(
            {
                "method": key,
                "cost_threshold": float(cost_threshold),
                "profit_at_cost_threshold": m["profit"],
                "profit_per_customer_at_cost_threshold": m["profit_per_customer"],
                "calls_at_cost_threshold": m["calls"],
                "precision_at_cost_threshold": m["precision"],
                "recall_at_cost_threshold": m["recall"],
                "fnr_at_cost_threshold": m["fnr"],
                "best_test_threshold": best_t,
                "best_test_profit_per_customer": best_profit,
            }
        )
    _save(pd.DataFrame(summary_rows), "decision_summary.csv")

    # Capacity-constrained policies (ranking does not need calibrated probabilities).
    capacity_rows = []
    fractions = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    for key, p in decision_methods.items():
        order = np.argsort(-np.asarray(p), kind="mergesort")
        for frac in fractions:
            k = max(1, int(round(frac * len(y_test))))
            pred = np.zeros(len(y_test), dtype=bool)
            pred[order[:k]] = True
            m = _profit(y_test, pred)
            capacity_rows.append({"method": key, "capacity": frac, **{kk: m[kk] for kk in ("calls", "profit", "profit_per_customer", "precision", "recall", "fnr", "lift")}})
    capacity_table = pd.DataFrame(capacity_rows)
    _save(capacity_table, "capacity_table.csv")

    # A concrete drift-aware policy: call the top 30% ranked customers.
    order = np.argsort(-em_raw["posterior"], kind="mergesort")
    k30 = int(round(0.30 * len(y_test)))
    pred30 = np.zeros(len(y_test), dtype=bool)
    pred30[order[:k30]] = True
    policy30 = _profit(y_test, pred30)
    policy30["policy"] = "top_30pct_em_score"
    policy30["capacity"] = 0.30
    _save(pd.DataFrame([policy30]), "policy_top30.csv")

    fig, axes = new_fig(1, 2, figsize=(12, 5))
    for i, (key, p) in enumerate(decision_methods.items()):
        sub = curves[curves["method"] == key]
        axes[0].plot(sub["threshold"], sub["profit_per_customer"], label=key, color=COHORT_COLORS[i % 6])
    axes[0].axvline(cost_threshold, color="black", linestyle="--", linewidth=1, label=f"成本最优阈值={cost_threshold:.2f}")
    axes[0].set_xlabel("决策阈值")
    axes[0].set_ylabel("人均利润（假定情景）")
    axes[0].set_title("利润—阈值曲线")
    axes[0].legend(fontsize=7)
    for i, key in enumerate(["raw", "platt", "em_raw", "oracle_raw"]):
        sub = curves[curves["method"] == key]
        axes[1].plot(sub["threshold"], sub["net_benefit"], label=key, color=COHORT_COLORS[i % 6])
    axes[1].axhline(0, color="k", linewidth=1)
    axes[1].set_xlabel("决策阈值")
    axes[1].set_ylabel("净收益 Net Benefit")
    axes[1].set_title("决策曲线分析")
    axes[1].legend(fontsize=7)
    savefig(fig, "decision_profit.png")

    fig, axes = new_fig(1, 2, figsize=(12, 5))
    for i, key in enumerate(["raw", "platt", "em_raw", "oracle_raw"]):
        sub = capacity_table[capacity_table["method"] == key]
        axes[0].plot(sub["capacity"], sub["profit_per_customer"], marker="o", markersize=3, label=key, color=COHORT_COLORS[i % 6])
        axes[1].plot(sub["capacity"], sub["recall"], marker="o", markersize=3, label=key, color=COHORT_COLORS[i % 6])
    axes[0].axvline(0.30, color="black", linestyle="--", linewidth=1, label="选定容量=30%")
    axes[0].set_xlabel("外呼容量（测试集占比）")
    axes[0].set_ylabel("人均利润")
    axes[0].set_title("容量约束下的利润")
    axes[0].legend(fontsize=7)
    axes[1].set_xlabel("外呼容量（测试集占比）")
    axes[1].set_ylabel("召回率 Recall")
    axes[1].set_title("容量约束下的召回率")
    axes[1].legend(fontsize=7)
    savefig(fig, "capacity_curve.png")

    # ------------------------------------------------------------------
    # 4. Split-conformal prediction sets and FNR risk control
    # ------------------------------------------------------------------
    alpha_list = [0.05, 0.1, 0.2]
    conf_rows = []
    for alpha in alpha_list:
        # LAC: score = 1 - p(true class)
        scores_conf = 1.0 - np.where(y_cal_conf == 1, p_conf_platt, 1.0 - p_conf_platt)
        q_lac = conformal_quantile(scores_conf, alpha)
        sets = lac_prediction_sets(p_test_platt, q_lac)
        covered = sets[np.arange(len(y_test)), y_test]
        conf_rows.append(
            {
                "method": "LAC",
                "alpha": alpha,
                "target_coverage": 1 - alpha,
                "empirical_coverage": float(covered.mean()),
                "cov_class0": float(covered[y_test == 0].mean()),
                "cov_class1": float(covered[y_test == 1].mean()),
                "avg_set_size": float(sets.sum(axis=1).mean()),
                "empty_rate": float((sets.sum(axis=1) == 0).mean()),
                "both_rate": float((sets.sum(axis=1) == 2).mean()),
                "quantile": float(q_lac),
            }
        )
        qs = mondrian_quantiles(y_cal_conf, p_conf_platt, alpha)
        sets_m = np.column_stack([p_test_platt <= qs[0], (1.0 - p_test_platt) <= qs[1]])
        cov_m = sets_m[np.arange(len(y_test)), y_test]
        conf_rows.append(
            {
                "method": "Mondrian",
                "alpha": alpha,
                "target_coverage": 1 - alpha,
                "empirical_coverage": float(cov_m.mean()),
                "cov_class0": float(cov_m[y_test == 0].mean()),
                "cov_class1": float(cov_m[y_test == 1].mean()),
                "avg_set_size": float(sets_m.sum(axis=1).mean()),
                "empty_rate": float((sets_m.sum(axis=1) == 0).mean()),
                "both_rate": float((sets_m.sum(axis=1) == 2).mean()),
                "quantile": float(qs[0]),
            }
        )
        # Weighted conformal under an estimated label shift.  Platt probabilities
        # define the source posterior; source prior is the cal_conf prevalence;
        # target prior is the EM estimate from the raw model.
        src_prior = float(y_cal_conf.mean())
        tgt_prior = float(em_raw["estimated_prior"])
        w_cal = (tgt_prior / src_prior) * p_conf_platt + ((1 - tgt_prior) / (1 - src_prior)) * (1 - p_conf_platt)
        w_cal = np.clip(w_cal, 1e-6, None)
        q_w = weighted_conformal_quantiles(
            scores_conf, w_cal, np.ones(len(y_test)), alpha
        )
        sets_w = np.column_stack([p_test_platt <= q_w, (1.0 - p_test_platt) <= q_w])
        cov_w = sets_w[np.arange(len(y_test)), y_test]
        conf_rows.append(
            {
                "method": "Weighted(label-shift)",
                "alpha": alpha,
                "target_coverage": 1 - alpha,
                "empirical_coverage": float(cov_w.mean()),
                "cov_class0": float(cov_w[y_test == 0].mean()),
                "cov_class1": float(cov_w[y_test == 1].mean()),
                "avg_set_size": float(sets_w.sum(axis=1).mean()),
                "empty_rate": float((sets_w.sum(axis=1) == 0).mean()),
                "both_rate": float((sets_w.sum(axis=1) == 2).mean()),
                "quantile": float(np.mean(q_w)),
            }
        )
    conf_table = pd.DataFrame(conf_rows)
    _save(conf_table, "conformal_table.csv")

    fig, axes = new_fig(1, 2, figsize=(12, 5))
    for i, method in enumerate(["LAC", "Mondrian", "Weighted(label-shift)"]):
        sub = conf_table[conf_table["method"] == method]
        axes[0].plot(sub["alpha"], sub["empirical_coverage"], marker="o", label=method, color=COHORT_COLORS[i % 6])
        axes[1].plot(sub["alpha"], sub["avg_set_size"], marker="o", label=method, color=COHORT_COLORS[i % 6])
    axes[0].plot(alpha_list, [1 - a for a in alpha_list], "k--", label="目标覆盖率")
    axes[0].set_xlabel("显著性水平 α")
    axes[0].set_ylabel("经验覆盖率")
    axes[0].set_title("保形预测覆盖率（测试集）")
    axes[0].legend(fontsize=7)
    axes[1].set_xlabel("显著性水平 α")
    axes[1].set_ylabel("平均预测集合大小")
    axes[1].set_title("预测集合大小（二元分类，最大为2）")
    axes[1].legend(fontsize=7)
    savefig(fig, "conformal_coverage.png")

    # CRC-style FNR control on cal_conf positives.
    crc_rows = []
    for alpha in [0.05, 0.1, 0.2, 0.3]:
        lam = crc_fnr_threshold(p_conf_platt[y_cal_conf == 1], alpha)
        pred = p_test_platt >= lam
        tp = int(np.sum(pred & (y_test == 1)))
        fn = int(np.sum((~pred) & (y_test == 1)))
        fp = int(np.sum(pred & (y_test == 0)))
        crc_rows.append(
            {
                "alpha": alpha,
                "threshold": float(lam),
                "test_fnr": float(fn / max(tp + fn, 1)),
                "test_recall": float(tp / max(tp + fn, 1)),
                "selection_rate": float(pred.mean()),
                "precision": float(tp / (tp + fp)) if (tp + fp) else np.nan,
                "calls": int(pred.sum()),
            }
        )
    crc_table = pd.DataFrame(crc_rows)
    _save(crc_table, "crc_table.csv")
    fig, axes = new_fig(1, 2, figsize=(12, 5))
    axes[0].plot(crc_table["alpha"], crc_table["test_fnr"], marker="o", label="测试集 FNR")
    axes[0].plot(crc_table["alpha"], crc_table["alpha"], "k--", label="目标风险 α")
    axes[0].set_xlabel("目标 FNR 风险 α")
    axes[0].set_ylabel("测试集 FNR")
    axes[0].set_title("CRC-FNR 风险控制")
    axes[0].legend()
    axes[1].plot(crc_table["alpha"], crc_table["selection_rate"], marker="o", label="选择率")
    axes[1].plot(crc_table["alpha"], crc_table["test_recall"], marker="o", label="召回率")
    axes[1].set_xlabel("目标 FNR 风险 α")
    axes[1].set_ylabel("比例")
    axes[1].set_title("风险控制下的外呼比例与召回率")
    axes[1].legend()
    savefig(fig, "crc_fnr.png")

    # ------------------------------------------------------------------
    # 5. Fairness audit at a fixed 30% targeting capacity
    # ------------------------------------------------------------------
    test_df = splits["test"].copy()
    test_df["_score"] = em_raw["posterior"]
    test_df["_pred"] = pred30
    test_df["age_group"] = pd.cut(
        test_df["age"], bins=[0, 29, 39, 49, 59, 120], labels=["<30", "30-39", "40-49", "50-59", "60+"]
    )
    attr_groups = {
        "age_group": ["<30", "30-39", "40-49", "50-59", "60+"],
        "job": sorted(test_df["job"].astype(str).unique()),
        "marital": sorted(test_df["marital"].astype(str).unique()),
        "education": sorted(test_df["education"].astype(str).unique()),
        "housing": sorted(test_df["housing"].astype(str).unique()),
        "loan": sorted(test_df["loan"].astype(str).unique()),
        "contact": sorted(test_df["contact"].astype(str).unique()),
        "poutcome": sorted(test_df["poutcome"].astype(str).unique()),
    }
    fair_rows = []
    fair_summary_rows = []
    for attr, groups in attr_groups.items():
        for g in groups:
            m = test_df[attr].astype(str) == str(g)
            if int(m.sum()) < 50:
                continue
            gm = _group_metrics(
                test_df.loc[m, TARGET].to_numpy(),
                test_df.loc[m, "_score"].to_numpy(),
                test_df.loc[m, "_pred"].to_numpy(),
                float(test_df.loc[order[k30 - 1], "_score"]),
            )
            gm.update({"attribute": attr, "group": str(g)})
            fair_rows.append(gm)
    fair_df = pd.DataFrame(fair_rows)
    _save(fair_df, "fairness_table.csv")
    for attr in attr_groups:
        sub = fair_df[fair_df["attribute"] == attr]
        if len(sub) == 0:
            continue
        fair_summary_rows.append(
            {
                "attribute": attr,
                "n_groups": int(len(sub)),
                "min_selection_rate": float(sub["selection_rate"].min()),
                "max_selection_rate": float(sub["selection_rate"].max()),
                "selection_rate_gap": float(sub["selection_rate"].max() - sub["selection_rate"].min()),
                "disparate_impact_ratio": float(sub["selection_rate"].min() / max(sub["selection_rate"].max(), 1e-12)),
                "min_tpr": float(sub["tpr"].min()),
                "max_tpr": float(sub["tpr"].max()),
                "tpr_gap": float(sub["tpr"].max() - sub["tpr"].min()),
                "min_precision": float(sub["precision"].min()),
                "max_precision": float(sub["precision"].max()),
            }
        )
    _save(pd.DataFrame(fair_summary_rows), "fairness_summary.csv")

    fig, axes = new_fig(1, 2, figsize=(12, 5))
    for ax, attr in zip(axes, ["age_group", "job"]):
        sub = fair_df[fair_df["attribute"] == attr].copy()
        sub = sub.sort_values("group")
        x = np.arange(len(sub))
        ax.bar(x - 0.18, sub["selection_rate"], width=0.36, label="选择率", color=COHORT_COLORS[0])
        ax.bar(x + 0.18, sub["tpr"], width=0.36, label="召回率 TPR", color=COHORT_COLORS[1])
        ax.set_xticks(x)
        ax.set_xticklabels(sub["group"], rotation=35, ha="right", fontsize=8)
        ax.set_ylim(0, 1)
        ax.set_ylabel("比例")
        ax.set_title(f"分组公平性：{attr}（Top 30% 容量）")
        ax.legend(fontsize=8)
    savefig(fig, "fairness.png")

    # ------------------------------------------------------------------
    # 6. Robustness to measurement/corruption noise
    # ------------------------------------------------------------------
    num_std = X_dev[num_cols].std().replace(0, 1.0)
    cat_values = {c: X_dev[c].dropna().unique() for c in cat_cols}
    num_medians = X_dev[num_cols].median()
    robustness_rows = []

    def _record(scenario: str, level: float, p: np.ndarray, seed: int):
        robustness_rows.append(
            {
                "scenario": scenario,
                "level": level,
                "seed": seed,
                "roc_auc": float(roc_auc_score(y_test, p)),
                "pr_auc": float(average_precision_score(y_test, p)),
                "brier": float(brier_score_loss(y_test, p)),
                "ece": float(ece_mce(y_test, p)[0]),
            }
        )

    _record("clean", 0.0, best_pipe.predict_proba(X_test)[:, 1], SEED)
    rng = np.random.default_rng(SEED)
    for sigma in [0.1, 0.25, 0.5]:
        for seed in range(3):
            rng = np.random.default_rng(SEED + seed)
            Xn = X_test.copy()
            for c in num_cols:
                Xn[c] = Xn[c].to_numpy() + rng.normal(0.0, sigma * num_std[c], size=len(Xn))
            p = best_pipe.predict_proba(Xn)[:, 1]
            _record("numeric_gaussian_noise", sigma, p, seed)
    for frac in [0.1, 0.2, 0.3]:
        for seed in range(3):
            rng = np.random.default_rng(SEED + seed)
            Xc = X_test.copy()
            for c in cat_cols:
                m = rng.random(len(Xc)) < frac
                idx = np.flatnonzero(m)
                if len(idx):
                    Xc.loc[Xc.index[idx], c] = rng.choice(cat_values[c], size=len(idx))
            p = best_pipe.predict_proba(Xc)[:, 1]
            _record("categorical_random_replacement", frac, p, seed)
    for frac in [0.1, 0.2, 0.3]:
        for seed in range(3):
            rng = np.random.default_rng(SEED + seed)
            Xu = X_test.copy()
            for c in cat_cols:
                m = rng.random(len(Xu)) < frac
                idx = np.flatnonzero(m)
                if len(idx):
                    Xu.loc[Xu.index[idx], c] = "unknown"
            p = best_pipe.predict_proba(Xu)[:, 1]
            _record("categorical_to_unknown", frac, p, seed)
    for frac in [0.1, 0.2, 0.3]:
        for seed in range(3):
            rng = np.random.default_rng(SEED + seed)
            Xm = X_test.copy()
            for c in num_cols:
                m = rng.random(len(Xm)) < frac
                idx = np.flatnonzero(m)
                if len(idx):
                    Xm.loc[Xm.index[idx], c] = np.nan
            Xm[num_cols] = Xm[num_cols].fillna(num_medians)
            p = best_pipe.predict_proba(Xm)[:, 1]
            _record("numeric_missing_median_imputation", frac, p, seed)
    robust_raw = pd.DataFrame(robustness_rows)
    _save(robust_raw, "robustness_raw.csv")
    robust = (
        robust_raw.groupby(["scenario", "level"], as_index=False)
        .agg(
            roc_auc_mean=("roc_auc", "mean"),
            roc_auc_std=("roc_auc", "std"),
            pr_auc_mean=("pr_auc", "mean"),
            pr_auc_std=("pr_auc", "std"),
            brier_mean=("brier", "mean"),
            ece_mean=("ece", "mean"),
            n_seeds=("seed", "nunique"),
        )
        .sort_values(["scenario", "level"])
    )
    _save(robust, "robustness_table.csv")

    fig, axes = new_fig(2, 2, figsize=(12, 9))
    for ax, scenario in zip(axes.ravel(), ["numeric_gaussian_noise", "categorical_random_replacement", "categorical_to_unknown", "numeric_missing_median_imputation"]):
        sub = robust[robust["scenario"] == scenario]
        if len(sub) == 0:
            continue
        ax.errorbar(sub["level"], sub["roc_auc_mean"], yerr=sub["roc_auc_std"].fillna(0), marker="o", capsize=3)
        ax.set_title(scenario)
        ax.set_xlabel("扰动比例 / 噪声强度")
        ax.set_ylabel("ROC-AUC")
        ax.set_ylim(0.0, 1.0)
    fig.subplots_adjust(hspace=0.38, wspace=0.25)
    savefig(fig, "robustness.png")

    # ------------------------------------------------------------------
    # 7. Drift table and drift figure
    # ------------------------------------------------------------------
    dev_df = splits["dev"]
    test_df_raw = splits["test"]
    drift_rows = []
    for c in num_cols:
        stat, pval = stats.ks_2samp(dev_df[c].dropna(), test_df_raw[c].dropna())
        drift_rows.append(
            {
                "feature": c,
                "type": "numeric",
                "dev_mean": float(dev_df[c].mean()),
                "test_mean": float(test_df_raw[c].mean()),
                "statistic": float(stat),
                "p_value": float(pval),
                "definition": "KS",
            }
        )
    for c in cat_cols:
        cats = sorted(set(dev_df[c].astype(str)) | set(test_df_raw[c].astype(str)))
        p1 = dev_df[c].astype(str).value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
        p2 = test_df_raw[c].astype(str).value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
        tv = 0.5 * np.abs(p1 - p2).sum()
        table = np.vstack(
            [
                dev_df[c].astype(str).value_counts().reindex(cats, fill_value=0).to_numpy(),
                test_df_raw[c].astype(str).value_counts().reindex(cats, fill_value=0).to_numpy(),
            ]
        )
        try:
            chi2, pval, _, _ = stats.chi2_contingency(table)
        except Exception:
            chi2, pval = np.nan, np.nan
        drift_rows.append(
            {
                "feature": c,
                "type": "categorical",
                "dev_mean": np.nan,
                "test_mean": np.nan,
                "statistic": float(tv),
                "p_value": float(pval),
                "definition": "total_variation",
            }
        )
    drift_table = pd.DataFrame(drift_rows).sort_values("statistic", ascending=False)
    _save(drift_table, "drift_table.csv")

    fig, axes = new_fig(1, 2, figsize=(12, 5))
    num_drift = drift_table[drift_table["type"] == "numeric"].head(12).iloc[::-1]
    cat_drift = drift_table[drift_table["type"] == "categorical"].head(12).iloc[::-1]
    axes[0].barh(num_drift["feature"], num_drift["statistic"], color=COHORT_COLORS[0])
    axes[0].set_xlabel("KS 统计量")
    axes[0].set_title("数值特征漂移（dev vs test）")
    axes[1].barh(cat_drift["feature"], cat_drift["statistic"], color=COHORT_COLORS[1])
    axes[1].set_xlabel("总变差距离 TV")
    axes[1].set_title("类别特征漂移（dev vs test）")
    savefig(fig, "drift_top.png")

    # ------------------------------------------------------------------
    # 8. Permutation importance / SHAP / PDP
    # ------------------------------------------------------------------
    pi = permutation_importance(
        best_pipe,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=5,
        random_state=SEED,
        n_jobs=1,
    )
    perm = pd.DataFrame(
        {"feature": X_test.columns, "mean_importance": pi.importances_mean, "std_importance": pi.importances_std}
    ).sort_values("mean_importance", ascending=False)
    perm["rank"] = np.arange(1, len(perm) + 1)
    _save(perm, "permutation_importance.csv")

    fig, ax = new_fig(1, 1, figsize=(8, 6))
    top = perm.head(15).iloc[::-1]
    ax.barh(top["feature"], top["mean_importance"], xerr=top["std_importance"], color=COHORT_COLORS[0], capsize=3)
    ax.set_xlabel("AUC 下降（置换重要性）")
    ax.set_title(f"置换重要性 Top 15（模型：{best}）")
    savefig(fig, "permutation_importance.png")

    sharps = None
    try:
        import shap

        shap_candidates = [best] if best in ("XGBoost", "LightGBM") else ["LightGBM", "XGBoost"]
        shap_candidates = [c for c in shap_candidates if c in model_names]
        shap_name = None
        for cand in shap_candidates:
            try:
                cand_pipe = joblib.load(MODELS / f"{cand}.joblib")
                pre = cand_pipe.named_steps["pre"]
                clf = cand_pipe.named_steps["clf"]
                sample = X_test.sample(n=min(2000, len(X_test)), random_state=SEED)
                Xt = pre.transform(sample)
                names = pre.get_feature_names_out()
                explainer = shap.TreeExplainer(clf)
                explanation = explainer(Xt, check_additivity=False)
                vals = explanation.values
                while isinstance(vals, list):
                    vals = vals[-1]
                sv = np.asarray(vals)
                if sv.ndim == 3:
                    sv = sv[:, :, 1]
                if sv.ndim != 2:
                    raise ValueError(f"unexpected SHAP shape {sv.shape}")
                shap_name = cand
                break
            except Exception as exc:  # pragma: no cover - environment dependent
                print(f"SHAP candidate {cand} failed: {type(exc).__name__}: {exc}")
        if shap_name is not None:
            data = pd.DataFrame(Xt, columns=names)
            imp = pd.DataFrame(
                {"feature": names, "mean_abs_shap": np.abs(sv).mean(axis=0), "source_model": shap_name}
            ).sort_values("mean_abs_shap", ascending=False)
            imp["rank"] = np.arange(1, len(imp) + 1)
            _save(imp, "shap_importance.csv")
            plt.figure(figsize=(9, 7))
            shap.summary_plot(sv, data, max_display=15, show=False)
            plt.title(f"SHAP 摘要（{shap_name}，测试集抽样 2000 行）")
            savefig(plt.gcf(), "shap_summary.png")
            plt.figure(figsize=(9, 6))
            shap.summary_plot(sv, data, plot_type="bar", max_display=15, show=False)
            plt.title(f"SHAP 特征重要性（{shap_name}）")
            savefig(plt.gcf(), "shap_bar.png")
            sharps = {"source_model": shap_name, "n": int(len(sample)), "ok": True}
        else:
            sharps = {"ok": False}
    except Exception as exc:  # pragma: no cover - environment dependent
        print(f"SHAP unavailable: {type(exc).__name__}: {exc}")
        sharps = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    # Partial dependence for the top numeric features.
    top_numeric = [f for f in perm["feature"].tolist() if f in num_cols][:4]
    try:
        fig, axes = new_fig(2, 2, figsize=(11, 9))
        display = PartialDependenceDisplay.from_estimator(
            best_pipe,
            X_test,
            features=top_numeric,
            grid_resolution=20,
            n_jobs=1,
            ax=axes.ravel(),
        )
        fig.suptitle(f"主要数值特征的偏依赖图（{best}）")
        savefig(fig, "pdp_top.png")
    except Exception as exc:  # pragma: no cover - plotting/API dependent
        print(f"PDP failed: {type(exc).__name__}: {exc}")

    # ------------------------------------------------------------------
    # 9. Leakage / split protocol ablation
    # ------------------------------------------------------------------
    ablation_rows = []
    best_test_metrics = _metrics_row(y_test, best_test)
    ablation_rows.append(
        {
            "setting": "pre-call features + temporal split",
            "features": "pre-call",
            "split": "temporal 64/16/20",
            "train_n": len(splits["dev"]),
            "test_n": len(y_test),
            "test_positive_rate": float(y_test.mean()),
            "roc_auc": best_test_metrics["roc_auc"],
            "pr_auc": best_test_metrics["pr_auc"],
            "brier": best_test_metrics["brier"],
            "ece": best_test_metrics["ece"],
        }
    )

    raw_dur = engineer_features(raw, include_duration=True, engineered=True)
    dur_splits = temporal_splits(raw_dur)
    num_d, cat_d = feature_columns(raw_dur)
    pipe_dur = _pipeline_from_best(best, num_d, cat_d)
    pipe_dur.fit(dur_splits["dev"][num_d + cat_d], dur_splits["dev"][TARGET])
    p_dur = pipe_dur.predict_proba(dur_splits["test"][num_d + cat_d])[:, 1]
    m_dur = _metrics_row(dur_splits["test"][TARGET].to_numpy(), p_dur)
    ablation_rows.append(
        {
            "setting": "with duration (leaky) + temporal split",
            "features": "pre-call + duration",
            "split": "temporal 64/16/20",
            "train_n": len(dur_splits["dev"]),
            "test_n": len(dur_splits["test"]),
            "test_positive_rate": float(dur_splits["test"][TARGET].mean()),
            "roc_auc": m_dur["roc_auc"],
            "pr_auc": m_dur["pr_auc"],
            "brier": m_dur["brier"],
            "ece": m_dur["ece"],
        }
    )

    rnd = random_split(df_pre, test_size=0.2, seed=SEED)
    pipe_rnd = _pipeline_from_best(best, num_cols, cat_cols)
    pipe_rnd.fit(rnd["train"][num_cols + cat_cols], rnd["train"][TARGET])
    p_rnd = pipe_rnd.predict_proba(rnd["test"][num_cols + cat_cols])[:, 1]
    m_rnd = _metrics_row(rnd["test"][TARGET].to_numpy(), p_rnd)
    ablation_rows.append(
        {
            "setting": "pre-call features + random split",
            "features": "pre-call",
            "split": "stratified random 80/20",
            "train_n": len(rnd["train"]),
            "test_n": len(rnd["test"]),
            "test_positive_rate": float(rnd["test"][TARGET].mean()),
            "roc_auc": m_rnd["roc_auc"],
            "pr_auc": m_rnd["pr_auc"],
            "brier": m_rnd["brier"],
            "ece": m_rnd["ece"],
        }
    )

    rnd_dur = random_split(raw_dur, test_size=0.2, seed=SEED)
    pipe_rnd_dur = _pipeline_from_best(best, num_d, cat_d)
    pipe_rnd_dur.fit(rnd_dur["train"][num_d + cat_d], rnd_dur["train"][TARGET])
    p_rnd_dur = pipe_rnd_dur.predict_proba(rnd_dur["test"][num_d + cat_d])[:, 1]
    m_rnd_dur = _metrics_row(rnd_dur["test"][TARGET].to_numpy(), p_rnd_dur)
    ablation_rows.append(
        {
            "setting": "with duration (leaky) + random split",
            "features": "pre-call + duration",
            "split": "stratified random 80/20",
            "train_n": len(rnd_dur["train"]),
            "test_n": len(rnd_dur["test"]),
            "test_positive_rate": float(rnd_dur["test"][TARGET].mean()),
            "roc_auc": m_rnd_dur["roc_auc"],
            "pr_auc": m_rnd_dur["pr_auc"],
            "brier": m_rnd_dur["brier"],
            "ece": m_rnd_dur["ece"],
        }
    )
    ablation = pd.DataFrame(ablation_rows)
    _save(ablation, "leakage_ablation.csv")

    fig, axes = new_fig(1, 2, figsize=(12, 5))
    x = np.arange(len(ablation))
    axes[0].bar(x, ablation["roc_auc"], color=COHORT_COLORS[0], alpha=0.85)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(ablation["setting"], rotation=25, ha="right", fontsize=8)
    axes[0].set_ylabel("ROC-AUC")
    axes[0].set_title("协议 / 特征消融：ROC-AUC")
    axes[1].bar(x, ablation["pr_auc"], color=COHORT_COLORS[1], alpha=0.85)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(ablation["setting"], rotation=25, ha="right", fontsize=8)
    axes[1].set_ylabel("PR-AUC")
    axes[1].set_title("协议 / 特征消融：PR-AUC")
    savefig(fig, "leakage_ablation.png")

    # ------------------------------------------------------------------
    # 10. Report-oriented summary JSON
    # ------------------------------------------------------------------
    split_summary = pd.DataFrame(
        [
            {
                "split": name,
                "rows": len(part),
                "positives": int(part[TARGET].sum()),
                "positive_rate": float(part[TARGET].mean()),
                "row_start": int(start),
                "row_end": int(start + len(part) - 1),
            }
            for name, part, start in [
                ("dev", splits["dev"], 0),
                ("cal", splits["cal"], len(splits["dev"])),
                ("test", splits["test"], len(splits["dev"]) + len(splits["cal"])),
            ]
        ]
    )
    _save(split_summary, "split_summary.csv")

    best_cv_row = summary.iloc[0]
    best_test_row = model_table[model_table["model"] == best].iloc[0]
    report_summary = {
        "dataset": {
            "rows": int(len(raw)),
            "columns": int(raw.shape[1]),
            "positives": int(raw[TARGET].sum()),
            "positive_rate": float(raw[TARGET].mean()),
        },
        "temporal_split": {
            "dev": {"rows": int(len(splits["dev"])), "positive_rate": float(y_dev.mean())},
            "cal": {"rows": int(len(splits["cal"])), "positive_rate": float(y_cal.mean())},
            "test": {"rows": int(len(splits["test"])), "positive_rate": float(y_test.mean())},
        },
        "best_model": best,
        "best_cv_roc_auc": float(best_cv_row["cv_roc_auc_mean"]),
        "best_cv_pr_auc": float(best_cv_row["cv_pr_auc_mean"]),
        "best_test_metrics": {
            "roc_auc": float(best_test_row["roc_auc"]),
            "roc_auc_ci": [float(best_test_row["auc_ci_low"]), float(best_test_row["auc_ci_high"])],
            "pr_auc": float(best_test_row["pr_auc"]),
            "pr_auc_ci": [float(best_test_row["pr_auc_ci_low"]), float(best_test_row["pr_auc_ci_high"])],
            "brier": float(best_test_row["brier"]),
            "ece": float(best_test_row["ece"]),
            "pr_auc_baseline": float(y_test.mean()),
        },
        "cost_assumption": {"reward_eur": REWARD_EUR, "call_cost_eur": CALL_COST_EUR, "threshold": cost_threshold},
        "em": {
            "source_prior": float(em_raw["source_prior"]),
            "estimated_prior": float(em_raw["estimated_prior"]),
            "true_test_prior": float(y_test.mean()),
            "iterations": int(em_raw["iterations"]),
            "converged": bool(em_raw["converged"]),
        },
        "conformal": conf_table.to_dict(orient="records"),
        "crc": crc_table.to_dict(orient="records"),
        "policy_top30": policy30,
        "ablation": ablation.to_dict(orient="records"),
        "shap": sharps,
    }
    with open(TABLES / "report_summary.json", "w", encoding="utf-8") as f:
        json.dump(report_summary, f, ensure_ascii=False, indent=2)

    print("\nStage 3 complete. Key test results:")
    print(model_table[["model", "roc_auc", "pr_auc", "brier", "ece"]].to_string(index=False))
    print("\nBest model:", best)
    print("EM estimated prior:", em_raw["estimated_prior"], "true:", y_test.mean())
    print("Top-30% policy:", policy30)


if __name__ == "__main__":
    main()
