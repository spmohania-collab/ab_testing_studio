"""Statistical Hypothesis Engine & Synthetic E-Commerce A/B Experiment Generator."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


def generate_synthetic_experiment(
    n_visitors: int = 10000,
    seed: int = 42,
    simpsons_paradox: bool = True,
    save_path: Path | None = None,
) -> pd.DataFrame:
    """Generate a realistic 10,000-visitor e-commerce A/B test dataset.

    When simpsons_paradox=True, Variant_B wins overall in Conversion Rate and
    Net Profit per Visitor (via higher Desktop mix & Desktop lift), while losing
    on Mobile—demonstrating Simpson's Paradox.
    """
    rng = np.random.default_rng(seed)
    n_a = n_visitors // 2
    n_b = n_visitors - n_a

    groups = np.array(["Control_A"] * n_a + ["Variant_B"] * n_b)
    rng.shuffle(groups)

    devices = np.empty(n_visitors, dtype=object)
    converted = np.zeros(n_visitors, dtype=int)
    order_value = np.zeros(n_visitors, dtype=float)
    net_profit = np.zeros(n_visitors, dtype=float)

    mask_a = groups == "Control_A"
    mask_b = groups == "Variant_B"

    if simpsons_paradox:
        # Control_A skews Mobile; Variant_B skews Desktop
        devices[mask_a] = rng.choice(
            ["Mobile", "Desktop", "Tablet"], size=mask_a.sum(), p=[0.66, 0.24, 0.10]
        )
        devices[mask_b] = rng.choice(
            ["Mobile", "Desktop", "Tablet"], size=mask_b.sum(), p=[0.32, 0.56, 0.12]
        )
        conv_probs = {
            ("Control_A", "Mobile"): 0.088,
            ("Variant_B", "Mobile"): 0.068,  # Variant B loses on Mobile!
            ("Control_A", "Desktop"): 0.145,
            ("Variant_B", "Desktop"): 0.168,  # Variant B wins on Desktop
            ("Control_A", "Tablet"): 0.105,
            ("Variant_B", "Tablet"): 0.118,
        }
        aov_params = {
            ("Control_A", "Mobile"): (76.0, 18.0, 0.30),
            ("Variant_B", "Mobile"): (68.0, 16.0, 0.26),
            ("Control_A", "Desktop"): (122.0, 28.0, 0.36),
            ("Variant_B", "Desktop"): (134.0, 30.0, 0.38),
            ("Control_A", "Tablet"): (95.0, 22.0, 0.33),
            ("Variant_B", "Tablet"): (102.0, 24.0, 0.34),
        }
    else:
        devices[mask_a] = rng.choice(
            ["Mobile", "Desktop", "Tablet"], size=mask_a.sum(), p=[0.50, 0.38, 0.12]
        )
        devices[mask_b] = rng.choice(
            ["Mobile", "Desktop", "Tablet"], size=mask_b.sum(), p=[0.50, 0.38, 0.12]
        )
        conv_probs = {
            ("Control_A", "Mobile"): 0.078,
            ("Variant_B", "Mobile"): 0.095,
            ("Control_A", "Desktop"): 0.130,
            ("Variant_B", "Desktop"): 0.155,
            ("Control_A", "Tablet"): 0.098,
            ("Variant_B", "Tablet"): 0.115,
        }
        aov_params = {
            ("Control_A", "Mobile"): (74.0, 17.0, 0.30),
            ("Variant_B", "Mobile"): (79.0, 18.0, 0.32),
            ("Control_A", "Desktop"): (120.0, 28.0, 0.36),
            ("Variant_B", "Desktop"): (128.0, 29.0, 0.37),
            ("Control_A", "Tablet"): (94.0, 20.0, 0.33),
            ("Variant_B", "Tablet"): (99.0, 21.0, 0.34),
        }

    for grp in ("Control_A", "Variant_B"):
        for dev in ("Mobile", "Desktop", "Tablet"):
            idx = (groups == grp) & (devices == dev)
            cnt = int(idx.sum())
            if cnt == 0:
                continue
            p = conv_probs[(grp, dev)]
            conv = rng.binomial(1, p, size=cnt)
            converted[idx] = conv

            mean_aov, std_aov, margin = aov_params[(grp, dev)]
            vals = np.maximum(15.0, rng.normal(mean_aov, std_aov, size=cnt))
            vals = np.where(conv == 1, np.round(vals, 2), 0.0)
            order_value[idx] = vals

            # Subtract modest acquisition/discount cost on Variant_B conversions for realism
            cost_noise = rng.normal(1.2 if grp == "Variant_B" else 0.8, 0.4, size=cnt)
            prof = np.where(conv == 1, np.round(vals * margin - cost_noise, 2), 0.0)
            net_profit[idx] = prof

    df = pd.DataFrame(
        {
            "user_id": [f"USR_{i + 1:05d}" for i in range(n_visitors)],
            "group": groups,
            "device": devices,
            "converted": converted,
            "order_value": order_value,
            "net_profit": net_profit,
        }
    )
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_path, index=False)
    return df


def two_proportion_z_test(df: pd.DataFrame, alpha: float = 0.05) -> dict[str, Any]:
    """Run a Two-Proportion Z-Test for Conversion Rate (Variant_B vs Control_A)."""
    a = df[df["group"] == "Control_A"]["converted"].to_numpy()
    b = df[df["group"] == "Variant_B"]["converted"].to_numpy()

    n_a, n_b = len(a), len(b)
    x_a, x_b = int(a.sum()), int(b.sum())
    p_a = x_a / n_a if n_a else 0.0
    p_b = x_b / n_b if n_b else 0.0
    diff = p_b - p_a
    rel_lift_pct = (diff / p_a * 100.0) if p_a > 0 else 0.0

    p_pool = (x_a + x_b) / (n_a + n_b) if (n_a + n_b) else 0.0
    se_pool = np.sqrt(p_pool * (1.0 - p_pool) * (1.0 / n_a + 1.0 / n_b)) if (n_a and n_b) else 0.0
    z_stat = (diff / se_pool) if se_pool > 0 else 0.0
    p_value = float(2.0 * (1.0 - stats.norm.cdf(abs(z_stat))))

    se_unpooled = np.sqrt((p_a * (1.0 - p_a) / n_a) + (p_b * (1.0 - p_b) / n_b)) if (n_a and n_b) else 0.0
    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
    ci_low = diff - z_crit * se_unpooled
    ci_high = diff + z_crit * se_unpooled

    # Achieved statistical power
    if se_unpooled > 0:
        ncp = abs(diff) / se_unpooled
        power = float(1.0 - stats.norm.cdf(z_crit - ncp) + stats.norm.cdf(-z_crit - ncp))
    else:
        power = 0.0

    return {
        "metric": "Conversion Rate",
        "test_name": "Two-Proportion Z-Test",
        "n_a": n_a,
        "n_b": n_b,
        "val_a": p_a,
        "val_b": p_b,
        "abs_diff": diff,
        "rel_lift_pct": rel_lift_pct,
        "stat": float(z_stat),
        "p_value": p_value,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "se": float(se_unpooled),
        "power": min(max(power, 0.0), 1.0),
        "significant": p_value < alpha,
    }


def welch_t_test(df: pd.DataFrame, metric_col: str = "net_profit", alpha: float = 0.05) -> dict[str, Any]:
    """Run a Welch's T-Test for Net Profit per Visitor (Variant_B vs Control_A)."""
    a = df[df["group"] == "Control_A"][metric_col].to_numpy(dtype=float)
    b = df[df["group"] == "Variant_B"][metric_col].to_numpy(dtype=float)

    n_a, n_b = len(a), len(b)
    mean_a = float(np.mean(a)) if n_a else 0.0
    mean_b = float(np.mean(b)) if n_b else 0.0
    diff = mean_b - mean_a
    rel_lift_pct = (diff / mean_a * 100.0) if mean_a != 0 else 0.0

    t_res = stats.ttest_ind(b, a, equal_var=False)
    t_stat = float(t_res.statistic) if not np.isnan(t_res.statistic) else 0.0
    p_value = float(t_res.pvalue) if not np.isnan(t_res.pvalue) else 1.0

    var_a = float(np.var(a, ddof=1)) if n_a > 1 else 0.0
    var_b = float(np.var(b, ddof=1)) if n_b > 1 else 0.0
    se = float(np.sqrt(var_a / n_a + var_b / n_b)) if (n_a and n_b) else 0.0

    # Welch-Satterthwaite degrees of freedom
    num = (var_a / n_a + var_b / n_b) ** 2 if (n_a and n_b) else 0.0
    den = (
        ((var_a / n_a) ** 2) / (n_a - 1) + ((var_b / n_b) ** 2) / (n_b - 1)
        if (n_a > 1 and n_b > 1)
        else 1.0
    )
    dof = num / den if den > 0 else max(n_a + n_b - 2, 1)
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=dof))
    ci_low = diff - t_crit * se
    ci_high = diff + t_crit * se

    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
    if se > 0:
        ncp = abs(diff) / se
        power = float(1.0 - stats.norm.cdf(z_crit - ncp) + stats.norm.cdf(-z_crit - ncp))
    else:
        power = 0.0

    return {
        "metric": "Net Profit / Visitor",
        "test_name": "Welch's T-Test",
        "n_a": n_a,
        "n_b": n_b,
        "val_a": mean_a,
        "val_b": mean_b,
        "abs_diff": diff,
        "rel_lift_pct": rel_lift_pct,
        "stat": t_stat,
        "p_value": p_value,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "se": se,
        "power": min(max(power, 0.0), 1.0),
        "significant": p_value < alpha,
    }


def compute_segment_breakdown(
    df: pd.DataFrame,
    overall_conv_diff: float,
    overall_profit_diff: float,
    segment_col: str = "device",
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Break down Conversion Rate and Net Profit lift by segment and spot Simpson's Paradox."""
    rows = []
    for seg_val, seg_df in df.groupby(segment_col):
        if len(seg_df[seg_df["group"] == "Control_A"]) < 5 or len(seg_df[seg_df["group"] == "Variant_B"]) < 5:
            continue
        c_res = two_proportion_z_test(seg_df, alpha=alpha)
        p_res = welch_t_test(seg_df, metric_col="net_profit", alpha=alpha)

        conv_reversed = (overall_conv_diff > 0 and c_res["abs_diff"] < 0) or (
            overall_conv_diff < 0 and c_res["abs_diff"] > 0
        )
        profit_reversed = (overall_profit_diff > 0 and p_res["abs_diff"] < 0) or (
            overall_profit_diff < 0 and p_res["abs_diff"] > 0
        )
        paradox_flag = "SIMPSON'S PARADOX (Reversal)" if (conv_reversed or profit_reversed) else "Aligned"

        rows.append(
            {
                "Segment": seg_val,
                "Visitors_A": c_res["n_a"],
                "Visitors_B": c_res["n_b"],
                "Conv_A_%": round(c_res["val_a"] * 100.0, 2),
                "Conv_B_%": round(c_res["val_b"] * 100.0, 2),
                "Conv_Lift_%": round(c_res["rel_lift_pct"], 2),
                "Conv_p_value": round(c_res["p_value"], 4),
                "Profit_A_$": round(p_res["val_a"], 2),
                "Profit_B_$": round(p_res["val_b"], 2),
                "Profit_Lift_%": round(p_res["rel_lift_pct"], 2),
                "Profit_p_value": round(p_res["p_value"], 4),
                "Status": paradox_flag,
            }
        )
    return pd.DataFrame(rows)


def evaluate_verdict(
    conv_res: dict[str, Any],
    profit_res: dict[str, Any],
    segment_df: pd.DataFrame,
    alpha: float = 0.05,
    min_power: float = 0.80,
) -> tuple[str, str]:
    """Return (SHIP | HOLD | KILL, explanation) for the Executive Decision Board."""
    has_paradox = (
        not segment_df.empty
        and segment_df["Status"].str.contains("SIMPSON", case=False, na=False).any()
    )

    if (conv_res["significant"] and conv_res["abs_diff"] < 0) or (
        profit_res["significant"] and profit_res["abs_diff"] < 0
    ):
        return (
            "KILL",
            "Statistically significant negative impact detected on a primary KPI. Do not roll out Variant B.",
        )

    if has_paradox and (conv_res["abs_diff"] > 0 or profit_res["abs_diff"] > 0):
        reversed_segs = ", ".join(
            segment_df[segment_df["Status"].str.contains("SIMPSON", case=False)]["Segment"].tolist()
        )
        return (
            "HOLD",
            f"Simpson's Paradox detected! Variant B wins in aggregate but loses on [{reversed_segs}]. "
            "Investigate traffic-mix imbalance or ship only to winning segments.",
        )

    both_positive = conv_res["abs_diff"] > 0 and profit_res["abs_diff"] > 0
    sig_positive = (conv_res["significant"] and conv_res["abs_diff"] > 0) or (
        profit_res["significant"] and profit_res["abs_diff"] > 0
    )
    powered = max(conv_res["power"], profit_res["power"]) >= min_power

    if both_positive and sig_positive and powered:
        return (
            "SHIP",
            f"Variant B delivers statistically significant positive lift (p < {alpha:.2f}) with strong power "
            "and consistent performance across all device segments.",
        )

    return (
        "HOLD",
        "Results have not yet reached statistical significance or target power across primary KPIs. Continue collecting data.",
    )
