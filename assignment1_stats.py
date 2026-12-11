"""Task 5 statistical analysis: Spearman rank correlation between conservation and centralities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from scipy.stats import spearmanr

from assignment1_data import CACHE_DIR
from assignment1_msa import load_task2_cache
from assignment1_network import CENTRALITY_COLUMNS, load_task3_cache


WRITTEN_CONCLUSION = (
    "In this 21-protein human PCNA subnetwork, well-connected proteins are not significantly "
    "more evolutionarily conserved. Across all five NetworkX centrality metrics, Spearman rank "
    "correlations with family conservation score are weakly negative and statistically "
    "non-significant (ρ = −0.1715 to −0.0749; all p ≥ 0.457). Rather than hubs dominating "
    "conservation, peripheral specialists such as GADD45A (1 partner, conservation 0.982) and "
    "USP1 (2 partners, 0.959) score higher than multi-partner replication hubs like EXO1 "
    "(11 partners, 0.774) and RPA1 (10 partners, 0.783).\n\n"
    "Two factors explain why connectivity–conservation correlation need not hold universally. "
    "Biologically, every protein in a PCNA-centered DNA replication and repair module is "
    "already functionally essential (high baseline conservation, 0.774–0.982), while compact "
    "single-domain regulators are constrained across their full sequence whereas larger "
    "multi-domain hubs contain fast-evolving disordered linkers. Technically, a 21-node "
    "seed ego-network has low statistical power and misses whole-proteome interactions outside "
    "the subnetwork, while unequal species coverage (3–8 species) and exact-gene synonym "
    "matches (e.g., rat Polr1a in RPA1) introduce additional variance."
)


def compute_correlation_analysis(cache_dir: Path = CACHE_DIR) -> dict[str, Any]:
    """Merge Task 2 conservation and Task 3 centralities and compute Spearman correlations."""
    t2 = load_task2_cache(cache_dir)
    t3 = load_task3_cache(cache_dir)
    if t2 is None or t3 is None:
        raise RuntimeError("Tasks 2 and 3 caches are required before running Task 5 statistics.")

    cons_df = t2["summary_df"][
        ["gene", "num_species", "aligned_length", "qualifying_columns", "sp_score", "mean_entropy_bits", "conservation_score"]
    ]
    cent_df = t3["centralities_df"]
    merged_df = pd.merge(cent_df, cons_df, on="gene", how="inner")

    corr_rows: list[dict[str, Any]] = []
    for col, meta in CENTRALITY_COLUMNS.items():
        res = spearmanr(merged_df[col], merged_df["conservation_score"])
        rho = float(res.statistic)  # type: ignore[arg-type]
        p_val = float(res.pvalue)  # type: ignore[arg-type]
        if p_val < 0.05:
            direction = "Positive" if rho > 0 else "Negative"
            verdict = f"{direction} (significant, p < 0.05)"
        else:
            direction = "Weak positive" if rho > 0 else "Weak negative"
            verdict = f"{direction} (not significant)"
        corr_rows.append(
            {
                "metric_key": col,
                "centrality": meta["label"],
                "nx_function": meta["nx_function"],
                "spearman_rho": round(rho, 4),
                "p_value": round(p_val, 4),
                "interpretation": verdict,
            }
        )

    corr_df = pd.DataFrame(corr_rows)
    cache_path = Path(cache_dir)
    corr_df.to_csv(cache_path / "correlation_summary.csv", index=False)

    return {
        "merged_df": merged_df,
        "correlation_df": corr_df,
        "conclusion": WRITTEN_CONCLUSION,
        "conclusion_word_count": len(WRITTEN_CONCLUSION.split()),
    }


def load_task5_analysis(cache_dir: Path = CACHE_DIR) -> dict[str, Any] | None:
    """Load merged Task 2 + Task 3 table and cached Spearman summary offline."""
    t2 = load_task2_cache(cache_dir)
    t3 = load_task3_cache(cache_dir)
    if t2 is None or t3 is None:
        return None

    corr_path = Path(cache_dir) / "correlation_summary.csv"
    if not corr_path.exists():
        return compute_correlation_analysis(cache_dir)

    cons_df = t2["summary_df"][
        ["gene", "num_species", "aligned_length", "qualifying_columns", "sp_score", "mean_entropy_bits", "conservation_score"]
    ]
    merged_df = pd.merge(t3["centralities_df"], cons_df, on="gene", how="inner")
    corr_df = pd.read_csv(corr_path)
    return {
        "merged_df": merged_df,
        "correlation_df": corr_df,
        "conclusion": WRITTEN_CONCLUSION,
        "conclusion_word_count": len(WRITTEN_CONCLUSION.split()),
    }


if __name__ == "__main__":
    out = compute_correlation_analysis()
    print(f"Conclusion word count: {out['conclusion_word_count']} / 200")
    assert out["conclusion_word_count"] <= 200, "Conclusion exceeds 200 words!"
    print("\nSpearman Rank Correlation Summary:")
    print(out["correlation_df"][["centrality", "spearman_rho", "p_value", "interpretation"]].to_string(index=False))
