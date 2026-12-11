"""Task 2: Multiple Sequence Alignment (MSA) and Sequence Conservation for SECB3103 Assignment 1.

All alignment and conservation calculations are implemented from scratch (own code):
1. `needleman_wunsch`: Exact global pairwise alignment (match=+2, mismatch=-1, gap=-2).
2. `build_msa(sequences)`: Centre-star multiple sequence alignment using our pairwise aligner.
3. `sp_score(alignment)`: Sum-of-pairs score across all columns (gap-to-gap = 0).
4. `column_entropy(column)`: Shannon entropy in bits across non-gap amino acids.
5. `conservation_score(alignment)`: Mean normalized log2(20) conservation across columns
   with <= 50% gaps.
6. Batch runner and local disk caching for all 21 protein families.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, overload

import numpy as np
import pandas as pd

from assignment1_data import CACHE_DIR, load_task1_cache


MATCH_SCORE = 2
MISMATCH_SCORE = -1
GAP_PENALTY = -2
GAP_GAP_SCORE = 0
GAP_CHAR = "-"
MAX_GAP_FRACTION = 0.5
LOG2_20 = math.log2(20)


def _encode_sequence(sequence: str) -> np.ndarray:
    """Convert an amino acid string to a 1D uint8 NumPy array of ASCII byte codes."""
    return np.frombuffer(sequence.upper().encode("ascii"), dtype=np.uint8)


def needleman_wunsch_score(
    seq_a: str,
    seq_b: str,
    match_score: int = MATCH_SCORE,
    mismatch_score: int = MISMATCH_SCORE,
    gap_penalty: int = GAP_PENALTY,
) -> int:
    """Compute exact Needleman-Wunsch global alignment score in O(len(seq_b)) space.

    Uses the exact linear-gap prefix-maximum identity:
        curr[j] = max(cand[j], curr[j-1] + g)
                = max_{0<=k<=j}(cand[k] - k*g) + j*g
    which yields the identical score as the scalar 2D DP recurrence.
    """
    a_arr = _encode_sequence(seq_a)
    b_arr = _encode_sequence(seq_b)
    n, m = len(a_arr), len(b_arr)

    j_idx = np.arange(m + 1, dtype=np.int32)
    gap_offsets = j_idx * gap_penalty
    prev = gap_offsets.copy()
    cand = np.empty(m + 1, dtype=np.int32)

    for i in range(1, n + 1):
        sub = np.where(b_arr == a_arr[i - 1], match_score, mismatch_score).astype(np.int32)
        cand[0] = i * gap_penalty
        np.maximum(prev[:-1] + sub, prev[1:] + gap_penalty, out=cand[1:])
        curr = np.maximum.accumulate(cand - gap_offsets) + gap_offsets
        prev = curr

    return int(prev[m])


def needleman_wunsch(
    seq_a: str,
    seq_b: str,
    match_score: int = MATCH_SCORE,
    mismatch_score: int = MISMATCH_SCORE,
    gap_penalty: int = GAP_PENALTY,
) -> tuple[int, str, str]:
    """Compute exact Needleman-Wunsch global alignment and aligned strings."""
    a_upper = seq_a.upper()
    b_upper = seq_b.upper()
    a_arr = _encode_sequence(a_upper)
    b_arr = _encode_sequence(b_upper)
    n, m = len(a_arr), len(b_arr)

    j_idx = np.arange(m + 1, dtype=np.int32)
    gap_offsets = j_idx * gap_penalty

    dp = np.empty((n + 1, m + 1), dtype=np.int32)
    dp[0, :] = gap_offsets
    cand = np.empty(m + 1, dtype=np.int32)

    for i in range(1, n + 1):
        prev = dp[i - 1]
        sub = np.where(b_arr == a_arr[i - 1], match_score, mismatch_score).astype(np.int32)
        cand[0] = i * gap_penalty
        np.maximum(prev[:-1] + sub, prev[1:] + gap_penalty, out=cand[1:])
        dp[i, :] = np.maximum.accumulate(cand - gap_offsets) + gap_offsets

    # Deterministic traceback (priority: diagonal -> up -> left)
    aligned_a: list[str] = []
    aligned_b: list[str] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            sub_val = match_score if a_upper[i - 1] == b_upper[j - 1] else mismatch_score
            if dp[i, j] == dp[i - 1, j - 1] + sub_val:
                aligned_a.append(a_upper[i - 1])
                aligned_b.append(b_upper[j - 1])
                i -= 1
                j -= 1
                continue
        if i > 0 and dp[i, j] == dp[i - 1, j] + gap_penalty:
            aligned_a.append(a_upper[i - 1])
            aligned_b.append(GAP_CHAR)
            i -= 1
        else:
            aligned_a.append(GAP_CHAR)
            aligned_b.append(b_upper[j - 1])
            j -= 1

    aligned_a.reverse()
    aligned_b.reverse()
    return int(dp[n, m]), "".join(aligned_a), "".join(aligned_b)


def _merge_star_alignment(
    master_centre: str,
    existing_rows: list[str],
    pair_centre: str,
    pair_other: str,
) -> tuple[str, list[str]]:
    """Merge a new pairwise alignment against the star centre into the growing MSA.

    Preserves all existing gaps ("once a gap, always a gap") by inserting gap
    columns whenever either `master_centre` or `pair_centre` has a gap.
    """
    new_master_chars: list[str] = []
    new_existing_cols: list[list[str]] = [[] for _ in existing_rows]
    new_other_chars: list[str] = []

    p = 0
    q = 0
    len_master = len(master_centre)
    len_pair = len(pair_centre)

    while p < len_master or q < len_pair:
        m_ch = master_centre[p] if p < len_master else None
        c_ch = pair_centre[q] if q < len_pair else None

        if m_ch is not None and c_ch is not None and m_ch == GAP_CHAR and c_ch == GAP_CHAR:
            new_master_chars.append(GAP_CHAR)
            for idx, row in enumerate(existing_rows):
                new_existing_cols[idx].append(row[p])
            new_other_chars.append(pair_other[q])
            p += 1
            q += 1
        elif m_ch == GAP_CHAR:
            # Existing MSA already has an insertion column here; gap the new sequence.
            new_master_chars.append(GAP_CHAR)
            for idx, row in enumerate(existing_rows):
                new_existing_cols[idx].append(row[p])
            new_other_chars.append(GAP_CHAR)
            p += 1
        elif c_ch == GAP_CHAR:
            # New sequence introduces an insertion relative to centre; gap all existing rows.
            new_master_chars.append(GAP_CHAR)
            for idx in range(len(existing_rows)):
                new_existing_cols[idx].append(GAP_CHAR)
            new_other_chars.append(pair_other[q])
            q += 1
        else:
            # Both pointers stand on the same residue of the centre sequence.
            assert m_ch is not None and c_ch is not None
            new_master_chars.append(m_ch)
            for idx, row in enumerate(existing_rows):
                new_existing_cols[idx].append(row[p])
            new_other_chars.append(pair_other[q])
            p += 1
            q += 1

    merged_master = "".join(new_master_chars)
    merged_rows = ["".join(col) for col in new_existing_cols]
    merged_rows.append("".join(new_other_chars))
    return merged_master, merged_rows


def _build_msa_with_details(
    sequences: Sequence[str],
    match_score: int = MATCH_SCORE,
    mismatch_score: int = MISMATCH_SCORE,
    gap_penalty: int = GAP_PENALTY,
) -> tuple[list[str], int, list[int]]:
    """Run centre-star MSA and return (aligned_sequences, centre_index, sum_scores)."""
    clean_seqs = ["".join(seq.split()).upper() for seq in sequences]
    k = len(clean_seqs)
    if k == 0:
        return [], 0, []
    if k == 1:
        return [clean_seqs[0]], 0, [0]

    # Step 1: All-vs-all pairwise Needleman-Wunsch scores to select the star centre.
    score_totals = [0] * k
    for i in range(k):
        for j in range(i + 1, k):
            pair_score = needleman_wunsch_score(
                clean_seqs[i],
                clean_seqs[j],
                match_score=match_score,
                mismatch_score=mismatch_score,
                gap_penalty=gap_penalty,
            )
            score_totals[i] += pair_score
            score_totals[j] += pair_score

    centre_idx = max(range(k), key=lambda idx: score_totals[idx])

    # Step 2: Align every non-centre sequence against the centre and merge iteratively.
    master_centre = clean_seqs[centre_idx]
    merged_rows: list[str] = [master_centre]
    row_order: list[int] = [centre_idx]

    for idx in range(k):
        if idx == centre_idx:
            continue
        _, aligned_c, aligned_other = needleman_wunsch(
            clean_seqs[centre_idx],
            clean_seqs[idx],
            match_score=match_score,
            mismatch_score=mismatch_score,
            gap_penalty=gap_penalty,
        )
        master_centre, merged_rows = _merge_star_alignment(
            master_centre, merged_rows, aligned_c, aligned_other
        )
        row_order.append(idx)

    # Restore original input sequence order.
    aligned_in_order = [""] * k
    for orig_idx, aligned_seq in zip(row_order, merged_rows):
        aligned_in_order[orig_idx] = aligned_seq

    return aligned_in_order, centre_idx, score_totals


@overload
def build_msa(sequences: dict[str, str]) -> dict[str, str]: ...


@overload
def build_msa(sequences: Sequence[str]) -> list[str]: ...


def build_msa(sequences: Sequence[str] | dict[str, str]) -> list[str] | dict[str, str]:
    """Align a family of protein sequences to equal length via centre-star MSA.

    Accepts either a list/sequence of amino acid strings or a {label: sequence}
    dictionary, returning aligned strings in the same structure and order.
    """
    if isinstance(sequences, dict):
        keys = list(sequences.keys())
        aligned_list, _, _ = _build_msa_with_details([sequences[k] for k in keys])
        return dict(zip(keys, aligned_list))

    aligned_list, _, _ = _build_msa_with_details(sequences)
    return aligned_list


def _extract_aligned_list(alignment: Sequence[str] | dict[str, str]) -> list[str]:
    """Normalize an alignment (list or dict) to a validated list of equal-length strings."""
    seqs = list(alignment.values()) if isinstance(alignment, dict) else list(alignment)
    if not seqs:
        return []
    expected_len = len(seqs[0])
    if any(len(seq) != expected_len for seq in seqs):
        raise ValueError("All aligned sequences must have equal length.")
    return [seq.upper() for seq in seqs]


def sp_score(
    alignment: Sequence[str] | dict[str, str],
    match_score: int = MATCH_SCORE,
    mismatch_score: int = MISMATCH_SCORE,
    gap_penalty: int = GAP_PENALTY,
    gap_gap_score: int = GAP_GAP_SCORE,
) -> int:
    """Compute Sum-of-Pairs (SP) score across all columns of an MSA.

    Scoring: match = +2, mismatch = -1, gap = -2, gap-to-gap = 0.
    Lecture check: sp_score(['GA-TT', 'GACTT', 'GA-TA']) == 14.
    """
    seqs = _extract_aligned_list(alignment)
    if len(seqs) < 2:
        return 0

    total = 0
    num_cols = len(seqs[0])
    num_seqs = len(seqs)

    for col_idx in range(num_cols):
        column = [seqs[row_idx][col_idx] for row_idx in range(num_seqs)]
        for i in range(num_seqs):
            ch_i = column[i]
            for j in range(i + 1, num_seqs):
                ch_j = column[j]
                if ch_i == GAP_CHAR and ch_j == GAP_CHAR:
                    total += gap_gap_score
                elif ch_i == GAP_CHAR or ch_j == GAP_CHAR:
                    total += gap_penalty
                elif ch_i == ch_j:
                    total += match_score
                else:
                    total += mismatch_score

    return total


def column_entropy(column: Iterable[str]) -> float:
    """Compute Shannon entropy in bits across non-gap amino acids in a column.

    H = -sum(p_i * log2(p_i)), ignoring '-' gap characters.
    Lecture check: column_entropy(('K', 'K', 'V')) ~= 0.918296 bits.
    """
    residues = [ch.upper() for ch in column if ch != GAP_CHAR]
    total = len(residues)
    if total == 0:
        return 0.0

    counts = Counter(residues)
    entropy = 0.0
    for count in counts.values():
        p = count / total
        if p > 0.0:
            entropy -= p * math.log2(p)
    return entropy


def per_column_conservation(
    alignment: Sequence[str] | dict[str, str],
    max_gap_fraction: float = MAX_GAP_FRACTION,
) -> list[dict[str, Any]]:
    """Compute per-column gap statistics, Shannon entropy, and normalized conservation."""
    seqs = _extract_aligned_list(alignment)
    if not seqs:
        return []

    num_seqs = len(seqs)
    num_cols = len(seqs[0])
    profile: list[dict[str, Any]] = []

    for col_idx in range(num_cols):
        col = [seqs[r][col_idx] for r in range(num_seqs)]
        gap_count = sum(1 for ch in col if ch == GAP_CHAR)
        gap_fraction = gap_count / num_seqs
        qualifies = gap_fraction <= max_gap_fraction

        non_gap = [ch for ch in col if ch != GAP_CHAR]
        consensus = Counter(non_gap).most_common(1)[0][0] if non_gap else GAP_CHAR
        entropy = column_entropy(col)
        norm_cons = max(0.0, 1.0 - (entropy / LOG2_20)) if qualifies else None

        profile.append(
            {
                "position": col_idx + 1,
                "gap_count": gap_count,
                "gap_fraction": round(gap_fraction, 4),
                "qualifies": qualifies,
                "entropy_bits": round(entropy, 6),
                "conservation": round(norm_cons, 6) if norm_cons is not None else None,
                "consensus": consensus,
            }
        )

    return profile


def conservation_score(
    alignment: Sequence[str] | dict[str, str],
    max_gap_fraction: float = MAX_GAP_FRACTION,
) -> float:
    """Compute family conservation score across columns with <= 50% gaps.

    For each qualifying column:
        c = 1 - column_entropy(column) / log2(20)
    Returns the arithmetic mean across all qualifying columns.
    """
    seqs = _extract_aligned_list(alignment)
    if not seqs:
        return 0.0

    num_seqs = len(seqs)
    num_cols = len(seqs[0])
    qualifying_scores: list[float] = []

    for col_idx in range(num_cols):
        col = [seqs[r][col_idx] for r in range(num_seqs)]
        gap_count = sum(1 for ch in col if ch == GAP_CHAR)
        if (gap_count / num_seqs) > max_gap_fraction:
            continue
        entropy = column_entropy(col)
        col_cons = max(0.0, 1.0 - (entropy / LOG2_20))
        qualifying_scores.append(col_cons)

    if not qualifying_scores:
        return 0.0
    return sum(qualifying_scores) / len(qualifying_scores)


def verify_lecture_checks() -> dict[str, Any]:
    """Verify sp_score and column_entropy against the lecture checks from Task 2."""
    sp_example = ["GA-TT", "GACTT", "GA-TA"]
    sp_val = sp_score(sp_example)
    sp_expected = 14
    sp_passed = sp_val == sp_expected

    ent_example = ("K", "K", "V")
    ent_val = column_entropy(ent_example)
    ent_expected = -(2 / 3 * math.log2(2 / 3) + 1 / 3 * math.log2(1 / 3))
    ent_passed = math.isclose(ent_val, ent_expected, rel_tol=1e-9)

    return {
        "sp_check": {
            "alignment": sp_example,
            "computed": sp_val,
            "expected": sp_expected,
            "passed": sp_passed,
        },
        "entropy_check": {
            "column": list(ent_example),
            "computed": round(ent_val, 6),
            "expected": round(ent_expected, 6),
            "passed": ent_passed,
        },
    }


def format_aligned_fasta(entries: list[dict[str, Any]], aligned_seqs: list[str], wrap_width: int = 60) -> str:
    """Format one family's aligned sequences as an aligned multi-FASTA file."""
    blocks: list[str] = []
    for entry, aligned in zip(entries, aligned_seqs):
        header = (
            f">sp|{entry['accession']}|{entry['uniprot_id']} "
            f"{entry['common_name']} ({entry['scientific_name']}) "
            f"gene={entry['gene_primary']} unaligned_len={entry['length']}"
        )
        wrapped = "\n".join(aligned[i : i + wrap_width] for i in range(0, len(aligned), wrap_width))
        blocks.append(f"{header}\n{wrapped}")
    return "\n".join(blocks) + ("\n" if blocks else "")


def format_msa_block_view(
    labels: list[str],
    aligned_seqs: list[str],
    block_width: int = 80,
) -> str:
    """Format an MSA in readable Clustal-style wrapped blocks with a conservation ruler."""
    if not aligned_seqs:
        return ""

    label_width = max(len(lbl) for lbl in labels) + 2
    total_len = len(aligned_seqs[0])
    blocks: list[str] = []

    for start in range(0, total_len, block_width):
        end = min(start + block_width, total_len)
        lines = [f"{'Position':<{label_width}}{start + 1}..{end}"]
        for label, seq in zip(labels, aligned_seqs):
            lines.append(f"{label:<{label_width}}{seq[start:end]}")

        # Consensus match indicator: '*' identical across all rows, ':' >= 75% identical, '.' >= 50%
        ruler_chars: list[str] = []
        num_rows = len(aligned_seqs)
        for col_idx in range(start, end):
            col = [seq[col_idx] for seq in aligned_seqs]
            non_gap = [ch for ch in col if ch != GAP_CHAR]
            if not non_gap or len(non_gap) * 2 < num_rows:
                ruler_chars.append(" ")
            else:
                top_count = Counter(non_gap).most_common(1)[0][1]
                if top_count == num_rows:
                    ruler_chars.append("*")
                elif top_count / num_rows >= 0.75:
                    ruler_chars.append(":")
                elif top_count / num_rows >= 0.5:
                    ruler_chars.append(".")
                else:
                    ruler_chars.append(" ")
        lines.append(f"{'':<{label_width}}{''.join(ruler_chars)}")
        blocks.append("\n".join(lines))

    return "\n\n".join(blocks)


def run_task2_pipeline(
    cache_dir: Path = CACHE_DIR,
    progress_callback: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Batch-run Task 2 (MSA, SP score, entropy, conservation) across all 21 families."""
    task1_data = load_task1_cache(cache_dir)
    if task1_data is None:
        raise RuntimeError("Task 1 cache not found. Run Task 1 first before running Task 2.")

    checks = verify_lecture_checks()
    if not (checks["sp_check"]["passed"] and checks["entropy_check"]["passed"]):
        raise RuntimeError(f"Lecture check failed: {checks}")

    selected_df = task1_data["selected_proteins_df"]
    families: dict[str, list[dict[str, Any]]] = task1_data["families"]
    role_by_gene = dict(zip(selected_df["gene"], selected_df["role"]))

    msa_fasta_dir = Path(cache_dir) / "msa_fasta"
    msa_fasta_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict[str, Any]] = []
    family_results: dict[str, dict[str, Any]] = {}
    batch_start = time.perf_counter()

    genes = selected_df["gene"].tolist()
    for idx, gene in enumerate(genes, start=1):
        entries = families[gene]
        raw_seqs = [entry["sequence"] for entry in entries]

        if progress_callback:
            progress_callback(f"[{idx}/{len(genes)}] Aligning {gene} ({len(raw_seqs)} species)...")

        t0 = time.perf_counter()
        aligned_seqs, centre_idx, centre_score_totals = _build_msa_with_details(raw_seqs)
        family_sp = sp_score(aligned_seqs)
        col_profile = per_column_conservation(aligned_seqs)
        family_cons = conservation_score(aligned_seqs)
        elapsed = time.perf_counter() - t0

        qualifying_cols = [col for col in col_profile if col["qualifies"]]
        mean_entropy = (
            sum(col["entropy_bits"] for col in qualifying_cols) / len(qualifying_cols)
            if qualifying_cols
            else 0.0
        )

        aligned_fasta_path = msa_fasta_dir / f"{gene}_aligned.fasta"
        aligned_fasta_path.write_text(
            format_aligned_fasta(entries, aligned_seqs),
            encoding="utf-8",
        )

        centre_entry = entries[centre_idx]
        summary_rows.append(
            {
                "gene": gene,
                "role": role_by_gene.get(gene, "Partner"),
                "num_species": len(entries),
                "centre_species": centre_entry["common_name"],
                "centre_accession": centre_entry["accession"],
                "aligned_length": len(aligned_seqs[0]) if aligned_seqs else 0,
                "qualifying_columns": len(qualifying_cols),
                "filtered_gap_columns": len(col_profile) - len(qualifying_cols),
                "sp_score": family_sp,
                "mean_entropy_bits": round(mean_entropy, 6),
                "conservation_score": round(family_cons, 6),
                "runtime_seconds": round(elapsed, 3),
            }
        )

        family_results[gene] = {
            "gene": gene,
            "role": role_by_gene.get(gene, "Partner"),
            "num_species": len(entries),
            "centre_index": centre_idx,
            "centre_species": centre_entry["common_name"],
            "centre_accession": centre_entry["accession"],
            "pairwise_score_totals": centre_score_totals,
            "aligned_length": len(aligned_seqs[0]) if aligned_seqs else 0,
            "qualifying_columns": len(qualifying_cols),
            "filtered_gap_columns": len(col_profile) - len(qualifying_cols),
            "sp_score": family_sp,
            "mean_entropy_bits": round(mean_entropy, 6),
            "conservation_score": round(family_cons, 6),
            "runtime_seconds": round(elapsed, 3),
            "aligned_fasta_file": aligned_fasta_path.relative_to(cache_dir).as_posix(),
            "sequences": [
                {
                    "common_name": entry["common_name"],
                    "scientific_name": entry["scientific_name"],
                    "taxon_id": entry["taxon_id"],
                    "accession": entry["accession"],
                    "uniprot_id": entry["uniprot_id"],
                    "gene_primary": entry["gene_primary"],
                    "unaligned_length": entry["length"],
                    "aligned_sequence": aligned_seq,
                }
                for entry, aligned_seq in zip(entries, aligned_seqs)
            ],
            "column_profile": col_profile,
        }

    total_runtime = round(time.perf_counter() - batch_start, 3)
    computed_dt = datetime.now(timezone.utc)
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(Path(cache_dir) / "conservation_summary.csv", index=False)

    payload = {
        "assignment": "SECB3103 Assignment 1 — Task 2",
        "seed_protein": task1_data["metadata"]["seed_protein"],
        "computed_date_iso": computed_dt.isoformat(),
        "computed_date_display": computed_dt.strftime("%Y-%m-%d %H:%M:%S UTC"),
        "algorithm": {
            "pairwise": "Exact Needleman-Wunsch global alignment (own DP implementation)",
            "msa": "Centre-star multiple sequence alignment (once-a-gap, always-a-gap)",
            "scoring": {
                "match": MATCH_SCORE,
                "mismatch": MISMATCH_SCORE,
                "gap": GAP_PENALTY,
                "gap_gap": GAP_GAP_SCORE,
            },
            "conservation": {
                "max_gap_fraction": MAX_GAP_FRACTION,
                "entropy_normalization": "1 - H / log2(20)",
            },
        },
        "lecture_checks": checks,
        "total_runtime_seconds": total_runtime,
        "families": family_results,
    }

    with (Path(cache_dir) / "msa_results.json").open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    loaded = load_task2_cache(cache_dir)
    if loaded is None:
        raise RuntimeError("Task 2 cache verification failed after saving.")
    return loaded


def load_task2_cache(cache_dir: Path = CACHE_DIR) -> dict[str, Any] | None:
    """Load cached Task 2 MSA and conservation outputs completely offline."""
    cache_dir = Path(cache_dir)
    summary_path = cache_dir / "conservation_summary.csv"
    results_path = cache_dir / "msa_results.json"
    if not (summary_path.exists() and results_path.exists()):
        return None

    summary_df = pd.read_csv(summary_path)
    with results_path.open("r", encoding="utf-8") as fh:
        results = json.load(fh)

    return {
        "cache_dir": str(cache_dir),
        "summary_df": summary_df,
        "results": results,
    }


if __name__ == "__main__":
    checks = verify_lecture_checks()
    print("=== Lecture Checks ===")
    print(f"SP check      : {checks['sp_check']}")
    print(f"Entropy check : {checks['entropy_check']}")
    print("\n=== Running Task 2 Batch MSA & Conservation ===")
    output = run_task2_pipeline(progress_callback=lambda msg: print(msg, flush=True))
    df = output["summary_df"]
    print("\n=== Task 2 Complete ===")
    print(f"Total runtime : {output['results']['total_runtime_seconds']} s")
    print(df[["gene", "num_species", "aligned_length", "qualifying_columns", "sp_score", "conservation_score"]].to_string(index=False))
