"""Stage 1: data audit and exploratory data analysis.

Outputs
-------
results/tables/data_summary.json
results/tables/*.csv
results/figures/eda_*.png
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .config import FIGURES, MONTH_ORDER, SEED, TABLES, TARGET, ensure_dirs
from .data import engineer_features, load_raw, temporal_splits
from .plotting import COHORT_COLORS, new_fig, savefig, plt


def infer_years(months: pd.Series) -> pd.Series:
    """Assign 2008/2009/2010 using the two Dec->Jan wraparounds in the ordered data."""
    idx = months.map({m: i for i, m in enumerate(MONTH_ORDER)}).to_numpy()
    wraps = np.where(np.diff(idx) < 0)[0]
    year = np.full(len(months), 2008, dtype=int)
    if len(wraps) >= 1:
        year[wraps[0] + 1 :] = 2009
    if len(wraps) >= 2:
        year[wraps[1] + 1 :] = 2010
    return pd.Series(year, index=months.index)


def main() -> None:
    ensure_dirs()
    raw = load_raw()
    df = engineer_features(raw, include_duration=True, engineered=True)
    df["year"] = infer_years(df["month"])

    # ------------------------------------------------------------------
    # Data audit
    # ------------------------------------------------------------------
    splits = temporal_splits(df)
    target_counts = raw[TARGET].value_counts().to_dict()
    summary = {
        "n_rows": int(len(raw)),
        "n_columns": int(raw.shape[1]),
        "feature_columns": int(raw.shape[1] - 1),
        "target": {
            "name": TARGET,
            "positive": int(target_counts.get(1, 0)),
            "negative": int(target_counts.get(0, 0)),
            "positive_rate": float(raw[TARGET].mean()),
            "imbalance_ratio_neg_to_pos": float(target_counts.get(0, 0) / max(target_counts.get(1, 1), 1)),
        },
        "missing_cells": int(raw.isna().sum().sum()),
        "exact_duplicate_rows": int(raw.duplicated().sum()),
        "temporal_span": "May 2008 - November 2010 (ordered by date)",
        "splits": {
            name: {
                "n": int(len(sub)),
                "positive": int(sub[TARGET].sum()),
                "positive_rate": float(sub[TARGET].mean()),
                "first_month": str(sub["month"].iloc[0]),
                "last_month": str(sub["month"].iloc[-1]),
                "first_year": int(sub["year"].iloc[0]),
                "last_year": int(sub["year"].iloc[-1]),
            }
            for name, sub in splits.items()
        },
        "year_segments": {
            str(y): {
                "n": int(len(g)),
                "positive": int(g[TARGET].sum()),
                "positive_rate": float(g[TARGET].mean()),
            }
            for y, g in df.groupby("year")
        },
        "random_seed": SEED,
    }
    (TABLES / "data_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Numeric summary by target
    raw_pre = engineer_features(raw, include_duration=False, engineered=True)
    raw_only = engineer_features(raw, include_duration=True, engineered=False)
    num_cols_raw = [
        "age", "balance", "day", "duration", "campaign", "pdays", "previous",
        "month_num", "campaign_log", "previous_log", "pdays_clean", "total_contacts",
    ]
    stats = []
    for col in num_cols_raw:
        for label, sub in raw_pre.groupby(TARGET) if col != "duration" else df.groupby(TARGET):
            stats.append(
                {
                    "feature": col,
                    "target": int(label),
                    "n": int(len(sub)),
                    "mean": float(sub[col].mean()),
                    "std": float(sub[col].std()),
                    "min": float(sub[col].min()),
                    "median": float(sub[col].median()),
                    "max": float(sub[col].max()),
                }
            )
    pd.DataFrame(stats).to_csv(TABLES / "numeric_stats_by_target.csv", index=False)

    # Unknown-coded missingness
    raw_cats = ["job", "education", "contact", "poutcome", "default", "housing", "loan", "marital", "month"]
    unk = (
        raw[raw_cats]
        .apply(lambda s: (s == "unknown").mean())
        .sort_values(ascending=False)
        .rename("unknown_rate")
        .reset_index()
        .rename(columns={"index": "feature"})
    )
    unk.to_csv(TABLES / "unknown_rates.csv", index=False)

    # Monthly / yearly target rates
    monthly = (
        df.groupby("month", sort=False)
        .agg(n=(TARGET, "size"), positives=(TARGET, "sum"), positive_rate=(TARGET, "mean"))
        .reset_index()
    )
    monthly["month_num"] = monthly["month"].map({m: i + 1 for i, m in enumerate(MONTH_ORDER)})
    monthly = monthly.sort_values("month_num")
    monthly.to_csv(TABLES / "monthly_target.csv", index=False)

    yearly = (
        df.groupby("year")
        .agg(n=(TARGET, "size"), positives=(TARGET, "sum"), positive_rate=(TARGET, "mean"))
        .reset_index()
    )
    yearly.to_csv(TABLES / "yearly_target.csv", index=False)

    # Point-biserial correlations with target (raw numeric features)
    corr = []
    raw_numeric = ["age", "balance", "day", "duration", "campaign", "pdays", "previous"]
    for c in raw_numeric:
        corr.append({"feature": c, "pearson_with_y": float(np.corrcoef(raw[c], raw[TARGET])[0, 1])})
    pd.DataFrame(corr).sort_values("pearson_with_y", key=abs, ascending=False).to_csv(
        TABLES / "correlation_with_target.csv", index=False
    )

    # ------------------------------------------------------------------
    # Figures
    # ------------------------------------------------------------------
    # 1) Target distribution
    fig, ax = new_fig(figsize=(7, 4.2))
    counts = raw[TARGET].value_counts().sort_index()
    bars = ax.bar(["未认购 (y=0)", "认购 (y=1)"], counts.values, color=[COHORT_COLORS[0], COHORT_COLORS[1]])
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v + 300, f"{v:,}\n({v/len(raw)*100:.2f}%)", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("样本数")
    ax.set_title("图 1  目标变量分布（类别不平衡）")
    ax.set_ylim(0, counts.max() * 1.22)
    savefig(fig, "eda_target_distribution.png")

    # 2) Monthly volume and conversion rate
    fig, ax1 = new_fig(figsize=(9, 4.4))
    x = np.arange(len(monthly))
    ax1.bar(x, monthly["n"], color=COHORT_COLORS[0], alpha=0.75, label="样本数")
    ax1.set_xticks(x)
    ax1.set_xticklabels(monthly["month"])
    ax1.set_ylabel("样本数", color=COHORT_COLORS[0])
    ax1.set_xlabel("月份")
    ax2 = ax1.twinx()
    ax2.plot(x, monthly["positive_rate"] * 100, color=COHORT_COLORS[3], marker="o", lw=2, label="认购率 (%)")
    ax2.set_ylabel("认购率 (%)", color=COHORT_COLORS[3])
    ax2.grid(False)
    ax2.spines["right"].set_visible(True)
    ax2.set_title("图 2  各月份样本量与认购率")
    savefig(fig, "eda_monthly_volume_rate.png")

    # 3) Temporal drift: rolling positive rate and yearly bars
    fig, axes = new_fig(1, 2, figsize=(11, 4.4))
    rolling = df[TARGET].rolling(500, min_periods=100).mean() * 100
    axes[0].plot(np.arange(len(df)), rolling, color=COHORT_COLORS[0], lw=1.8)
    axes[0].set_xlabel("按时间排序的样本序号")
    axes[0].set_ylabel("滚动认购率 (%)（窗口=500）")
    axes[0].set_title("(a) 认购率随时间的变化")
    for y, g in df.groupby("year"):
        axes[0].axvspan(g.index.min(), g.index.max(), alpha=0.06)
        axes[0].text((g.index.min() + g.index.max()) / 2, axes[0].get_ylim()[1] * 0.92, str(y), ha="center", fontsize=9)
    axes[1].bar(yearly["year"].astype(str), yearly["positive_rate"] * 100, color=COHORT_COLORS[1])
    for i, v in enumerate(yearly["positive_rate"] * 100):
        axes[1].text(i, v + 1.2, f"{v:.1f}%", ha="center")
    axes[1].set_ylabel("认购率 (%)")
    axes[1].set_title("(b) 各年份认购率")
    fig.suptitle("图 3  显著的时间漂移：早期低转化率、后期高转化率", y=1.02)
    savefig(fig, "eda_temporal_drift.png")

    # 4) Numeric distributions by target (raw + engineered, duration included only here)
    fig, axes = new_fig(2, 3, figsize=(12, 7.5))
    box_feats = ["age", "balance", "duration", "campaign", "pdays", "previous"]
    for ax, col in zip(axes.ravel(), box_feats):
        data = [df.loc[df[TARGET] == 0, col], df.loc[df[TARGET] == 1, col]]
        ax.boxplot(data, tick_labels=["未认购", "认购"], showfliers=False, patch_artist=True,
                   boxprops={"facecolor": "#d6e0ef"}, medianprops={"color": COHORT_COLORS[3]})
        ax.set_title(col)
        ax.tick_params(axis="x", labelsize=9)
    fig.suptitle("图 4  关键数值特征按目标变量分组（显示离群点已隐藏）", y=1.01)
    fig.tight_layout()
    savefig(fig, "eda_numeric_by_target.png")

    # 5) Correlation heatmap (raw numeric + engineered logs)
    corr_cols = ["age", "balance", "day", "duration", "campaign", "pdays", "previous", "month_num", TARGET]
    corr_mat = df[corr_cols].corr()
    fig, ax = new_fig(figsize=(8, 6.5))
    im = ax.imshow(corr_mat.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr_cols)))
    ax.set_yticks(range(len(corr_cols)))
    ax.set_xticklabels(corr_cols, rotation=45, ha="right")
    ax.set_yticklabels(corr_cols)
    for i in range(len(corr_cols)):
        for j in range(len(corr_cols)):
            ax.text(j, i, f"{corr_mat.values[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                    color="white" if abs(corr_mat.values[i, j]) > 0.55 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("图 5  数值特征与目标变量的相关性矩阵")
    savefig(fig, "eda_correlation_heatmap.png")

    # 6) Unknown-coded missingness
    fig, ax = new_fig(figsize=(8, 4))
    u = unk[unk["unknown_rate"] > 0]
    ax.barh(u["feature"], u["unknown_rate"] * 100, color=COHORT_COLORS[4])
    for i, v in enumerate(u["unknown_rate"] * 100):
        ax.text(v + 0.5, i, f"{v:.1f}%", va="center", fontsize=9)
    ax.set_xlabel("“unknown” 占比 (%)")
    ax.set_title("图 6  类别型特征中以 unknown 编码的缺失比例")
    ax.invert_yaxis()
    savefig(fig, "eda_unknown_rates.png")

    # 7) Unknown count vs target
    fig, ax = new_fig(figsize=(7, 4))
    tmp = df.groupby("unknown_count")[TARGET].agg(["mean", "size"]).reset_index()
    ax.bar(tmp["unknown_count"].astype(str), tmp["mean"] * 100, color=COHORT_COLORS[2])
    for i, (m, n) in enumerate(zip(tmp["mean"] * 100, tmp["size"])):
        ax.text(i, m + 0.7, f"n={n}", ha="center", fontsize=8)
    ax.set_xlabel("每行 unknown 编码数量")
    ax.set_ylabel("认购率 (%)")
    ax.set_title("图 7  缺失编码数量与认购率的关系")
    savefig(fig, "eda_unknown_count_rate.png")

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
