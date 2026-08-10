# statistical_analysis.py — Statistical comparison between HAM and PAD feature distributions
import numpy as np
import pandas as pd
from scipy import stats


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    return df.agg(["mean", "std", "min", "max"]).T.rename(columns={
        "mean": "Mean", "std": "Std", "min": "Min", "max": "Max"
    })


def compare_domains(ham_df: pd.DataFrame, pad_df: pd.DataFrame) -> pd.DataFrame:
    results = []
    common_cols = [c for c in ham_df.columns if c in pad_df.columns]
    for col in common_cols:
        h = ham_df[col].dropna()
        p = pad_df[col].dropna()
        t_stat, p_val = stats.ttest_ind(h, p, equal_var=False)
        _, ks_p = stats.ks_2samp(h, p)
        cohen_d = (h.mean() - p.mean()) / (np.sqrt((h.std()**2 + p.std()**2) / 2) + 1e-9)
        results.append({
            "Feature":       col,
            "HAM_Mean":      round(h.mean(), 4),
            "HAM_Std":       round(h.std(), 4),
            "PAD_Mean":      round(p.mean(), 4),
            "PAD_Std":       round(p.std(), 4),
            "Difference":    round(h.mean() - p.mean(), 4),
            "Cohen_d":       round(cohen_d, 4),
            "T_pvalue":      round(p_val, 6),
            "KS_pvalue":     round(ks_p, 6),
            "Significant":   bool(p_val < 0.05),
        })
    return pd.DataFrame(results).sort_values("Cohen_d", key=abs, ascending=False)


def transformation_params(ham_df: pd.DataFrame, pad_df: pd.DataFrame) -> dict:
    """Estimate per-feature shift and scale to match PAD statistics."""
    params = {}
    common_cols = [c for c in ham_df.columns if c in pad_df.columns]
    for col in common_cols:
        h_mean, h_std = ham_df[col].mean(), ham_df[col].std() + 1e-9
        p_mean, p_std = pad_df[col].mean(), pad_df[col].std() + 1e-9
        params[col] = {
            "shift": float(p_mean - h_mean),
            "scale": float(p_std / h_std),
            "ham_mean": float(h_mean),
            "ham_std":  float(h_std),
            "pad_mean": float(p_mean),
            "pad_std":  float(p_std),
        }
    return params
