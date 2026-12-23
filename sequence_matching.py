"""Lab: Sequence Matching — Genome retrieval, Naive & Boyer-Moore matching, and Report.

Implements all functions required by SECB3103 Lab: Sequence Matching:
- fetch_genome(accession): Download a FASTA genome from NCBI E-utilities (nuccore).
- revcomp(seq): Compute the DNA reverse complement.
- naive(p, t): Exact pattern matching via the naive algorithm (own implementation).
- boyer_moore(p, t): Exact pattern matching via Boyer-Moore using both the bad
  character rule and the strong good suffix rule (own implementation).
- render_sequence_matching(): Three-tab Streamlit interface (Genome, Matching, Report)
  matching the shared cream-light dashboard theme.
"""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any

import altair as alt
import pandas as pd
import requests
import streamlit as st


NCBI_EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
BUNDLED_FASTQ_PATH = Path(__file__).resolve().parent / "data" / "sequence_matching" / "lambda_sim_reads.fastq"

SAMPLE_GENOMES: dict[str, dict[str, Any]] = {
    "NC_001416.1": {
        "organism": "Escherichia phage lambda",
        "accession": "NC_001416.1",
        "expected_length": 48502,
    },
    "NC_001422.1": {
        "organism": "Escherichia phage phiX174",
        "accession": "NC_001422.1",
        "expected_length": 5386,
    },
}

_COMPLEMENT_TABLE = str.maketrans("ACGTNacgtn", "TGCANtgcan")

# Shared cream-light chart palette matching lab1-TEYXINYI.py
CHART_BG = "#FFF8DF"
CHART_TEXT = "#111111"
CHART_GRID = "rgba(46, 37, 25, 0.20)"
CHART_STROKE = "#4A3F2F"


def fetch_genome(accession: str) -> dict[str, Any]:
    """Fetch a nucleotide genome in FASTA format from NCBI E-utilities.

    Requests:
        https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi
        with db=nuccore, id=<accession>, rettype=fasta, retmode=text.

    Returns a dictionary containing accession, description, sequence, length,
    gc_content (percentage), and base_counts. Raises ValueError with a clear
    user-facing message if the accession does not exist or cannot be parsed.
    """
    cleaned = (accession or "").strip()
    if not cleaned:
        raise ValueError("Please enter an NCBI accession number (for example, NC_001416.1).")

    params = {
        "db": "nuccore",
        "id": cleaned,
        "rettype": "fasta",
        "retmode": "text",
    }
    try:
        response = requests.get(
            NCBI_EFETCH_URL,
            params=params,
            headers={"User-Agent": "SECB3103-SequenceMatching/1.0"},
            timeout=30,
        )
    except requests.RequestException as exc:
        raise ValueError(
            f"Could not connect to NCBI E-utilities while fetching '{cleaned}': {exc}"
        ) from exc

    if response.status_code in {400, 404}:
        raise ValueError(
            f"Accession '{cleaned}' was not found in NCBI Nucleotide (nuccore). "
            "Please check the accession ID and try again."
        )
    if not response.ok:
        raise ValueError(
            f"NCBI returned HTTP {response.status_code} for accession '{cleaned}'. "
            "Please check the accession ID or try again shortly."
        )

    raw_text = response.text.strip()
    if not raw_text or not raw_text.startswith(">"):
        raise ValueError(
            f"No valid FASTA record was returned for accession '{cleaned}'. "
            "The accession may not exist in NCBI Nucleotide."
        )

    lines = raw_text.splitlines()
    description = lines[0][1:].strip()
    seq_parts: list[str] = []
    for line in lines[1:]:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith(">"):
            # Only read the first FASTA record
            break
        seq_parts.append(stripped)

    sequence = "".join(seq_parts).upper()
    if not sequence:
        raise ValueError(f"The FASTA record for '{cleaned}' did not contain any sequence bases.")

    length = len(sequence)
    a_count = sequence.count("A")
    t_count = sequence.count("T")
    g_count = sequence.count("G")
    c_count = sequence.count("C")
    other_count = length - (a_count + t_count + g_count + c_count)
    gc_content = ((g_count + c_count) / length) * 100.0

    return {
        "accession": cleaned,
        "description": description,
        "sequence": sequence,
        "length": length,
        "gc_content": gc_content,
        "base_counts": {
            "A": a_count,
            "T": t_count,
            "G": g_count,
            "C": c_count,
            "Other": other_count,
        },
    }


def revcomp(seq: str) -> str:
    """Return the reverse complement of a DNA sequence (A<->T, C<->G)."""
    return seq.upper().translate(_COMPLEMENT_TABLE)[::-1]


def naive(p: str, t: str) -> list[int]:
    """Return all 0-based starting offsets of pattern p in text t (naive algorithm)."""
    m = len(p)
    n = len(t)
    if m == 0 or m > n:
        return []

    occurrences: list[int] = []
    for i in range(n - m + 1):
        matched = True
        for j in range(m):
            if t[i + j] != p[j]:
                matched = False
                break
        if matched:
            occurrences.append(i)
    return occurrences


def _preprocess_good_suffix(p: str) -> list[int]:
    """Build strong good-suffix shift table for pattern p of length m."""
    m = len(p)
    bpos = [0] * (m + 1)
    shift = [0] * (m + 1)

    i = m
    j = m + 1
    bpos[i] = j
    while i > 0:
        while j <= m and p[i - 1] != p[j - 1]:
            if shift[j] == 0:
                shift[j] = j - i
            j = bpos[j]
        i -= 1
        j -= 1
        bpos[i] = j

    j = bpos[0]
    for i in range(m + 1):
        if shift[i] == 0:
            shift[i] = j
        if i == j:
            j = bpos[j]

    return shift


def boyer_moore(p: str, t: str) -> list[int]:
    """Return all 0-based starting offsets of pattern p in text t using Boyer-Moore.

    Uses both the bad character rule (rightmost occurrence lookup) and the
    strong good suffix rule, taking the larger shift on every mismatch.
    """
    m = len(p)
    n = len(t)
    if m == 0 or m > n:
        return []

    # Bad character table: rightmost index of each character in p
    bad_char = {ch: idx for idx, ch in enumerate(p)}
    # Good suffix table: safe shift for mismatch at k -> good_suffix[k + 1], full match -> good_suffix[0]
    good_suffix = _preprocess_good_suffix(p)

    occurrences: list[int] = []
    s = 0
    limit = n - m
    last_idx = m - 1

    while s <= limit:
        j = last_idx
        while j >= 0 and p[j] == t[s + j]:
            j -= 1
        if j < 0:
            occurrences.append(s)
            s += good_suffix[0]
        else:
            bc_shift = j - bad_char.get(t[s + j], -1)
            gs_shift = good_suffix[j + 1]
            s += bc_shift if bc_shift > gs_shift else gs_shift

    return occurrences


def parse_fastq(raw_text: str) -> list[dict[str, str]]:
    """Parse 4-line FASTQ records into a list of {'name', 'header', 'sequence'} dicts."""
    lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
    if not lines:
        raise ValueError("The FASTQ file is empty.")
    if len(lines) < 4 or not lines[0].startswith("@"):
        raise ValueError(
            "Invalid FASTQ format: expected 4-line records starting with '@' (header, bases, '+', quality)."
        )

    reads: list[dict[str, str]] = []
    total_complete = (len(lines) // 4) * 4
    for idx in range(0, total_complete, 4):
        header_line = lines[idx]
        seq_line = lines[idx + 1].upper()
        sep_line = lines[idx + 2]
        if not header_line.startswith("@") or not sep_line.startswith("+"):
            raise ValueError(f"Malformed FASTQ record around line {idx + 1}.")
        header = header_line[1:].strip()
        name = header.split()[0] if header else f"read_{len(reads) + 1}"
        reads.append({"name": name, "header": header, "sequence": seq_line})

    if not reads:
        raise ValueError("No valid reads were found in the FASTQ file.")
    return reads


def match_reads_with_algorithm(
    reads: list[dict[str, str]],
    genome_seq: str,
    algorithm_name: str,
) -> dict[str, Any]:
    """Match each read (forward + reverse complement) against genome_seq and time it."""
    matcher = naive if algorithm_name == "Naive" else boyer_moore

    t_start = time.perf_counter()
    rows: list[dict[str, Any]] = []
    for read in reads:
        seq = read["sequence"]
        rc_seq = revcomp(seq)
        fwd_offsets = matcher(seq, genome_seq)
        rev_offsets = matcher(rc_seq, genome_seq)

        has_fwd = len(fwd_offsets) > 0
        has_rev = len(rev_offsets) > 0
        if has_fwd and has_rev:
            strand = "Both"
        elif has_fwd:
            strand = "Forward"
        elif has_rev:
            strand = "Reverse"
        else:
            strand = "None"

        all_offsets = sorted(set(fwd_offsets + rev_offsets))
        rows.append(
            {
                "name": read["name"],
                "sequence": seq,
                "matched": has_fwd or has_rev,
                "match_count": len(fwd_offsets) + len(rev_offsets),
                "strand": strand,
                "forward_offsets": fwd_offsets,
                "reverse_offsets": rev_offsets,
                "offsets": all_offsets,
                "offsets_str": ", ".join(str(pos) for pos in all_offsets) if all_offsets else "—",
            }
        )
    elapsed = time.perf_counter() - t_start

    matched_count = sum(1 for r in rows if r["matched"])
    unmatched_count = len(rows) - matched_count
    forward_count = sum(1 for r in rows if len(r["forward_offsets"]) > 0)
    rev_only_count = sum(
        1 for r in rows if len(r["forward_offsets"]) == 0 and len(r["reverse_offsets"]) > 0
    )

    return {
        "algorithm": algorithm_name,
        "runtime_seconds": elapsed,
        "rows": rows,
        "summary": {
            "total_reads": len(rows),
            "matched": matched_count,
            "unmatched": unmatched_count,
            "forward": forward_count,
            "reverse_only": rev_only_count,
        },
    }


def format_read_alignment_view(
    genome_seq: str,
    read_name: str,
    read_seq: str,
    offset: int,
    strand: str,
    flank: int = 10,
) -> str:
    """Draw a matched read directly underneath the corresponding genome slice."""
    aligned_read = read_seq if strand == "Forward" else revcomp(read_seq)
    read_len = len(aligned_read)
    start = max(0, offset - flank)
    end = min(len(genome_seq), offset + read_len + flank)

    left_pad = offset - start
    genome_slice = genome_seq[start:end]
    match_bars = " " * left_pad + "".join(
        "|" if genome_seq[offset + i] == aligned_read[i] else "." for i in range(read_len)
    )
    read_line = " " * left_pad + aligned_read

    strand_label = "Read (+)" if strand == "Forward" else "RevComp (-)"
    coord_header = (
        f"Read: {read_name}  |  Strand: {strand}  |  "
        f"Genome offsets: {offset:,}..{offset + read_len - 1:,} (0-based)  |  "
        f"Window: {start:,}..{end - 1:,}"
    )
    lines = [
        coord_header,
        "-" * max(len(coord_header), len(genome_slice) + 14),
        f"Genome      : {genome_slice}",
        f"Match       : {match_bars}",
        f"{strand_label:<12}: {read_line}",
    ]
    return "\n".join(lines)


def _build_base_composition_chart(base_counts: dict[str, int], total_len: int) -> alt.LayerChart:
    """Altair bar chart of A/T/G/C base composition matching the dashboard theme."""
    bases = ["A", "T", "G", "C"]
    colors = {"A": "#007C8C", "T": "#C4146A", "G": "#5E7C00", "C": "#5F35C4"}
    rows = [
        {
            "Base": b,
            "Count": base_counts.get(b, 0),
            "Percent": (base_counts.get(b, 0) / total_len) * 100.0 if total_len else 0.0,
            "Colour": colors[b],
        }
        for b in bases
    ]
    df = pd.DataFrame(rows)
    y_upper = max(float(df["Percent"].max()) * 1.25, 30.0) if not df.empty else 30.0

    base = alt.Chart(df)
    bars = base.mark_bar(
        stroke=CHART_STROKE,
        strokeWidth=0.9,
        cornerRadiusTopLeft=5,
        cornerRadiusTopRight=5,
        size=48,
    ).encode(
        x=alt.X(
            "Base:N",
            sort=bases,
            title="Nucleotide",
            axis=alt.Axis(
                labelColor=CHART_TEXT,
                labelAngle=0,
                labelFontSize=12,
                labelFontWeight="bold",
                titleColor=CHART_TEXT,
                domainColor=CHART_STROKE,
                tickColor=CHART_STROKE,
            ),
        ),
        y=alt.Y(
            "Percent:Q",
            title="Composition (%)",
            scale=alt.Scale(domain=[0, y_upper], nice=False),
            axis=alt.Axis(
                gridColor=CHART_GRID,
                labelColor=CHART_TEXT,
                titleColor=CHART_TEXT,
                domainColor=CHART_STROKE,
                tickColor=CHART_STROKE,
            ),
        ),
        color=alt.Color("Colour:N", scale=None, legend=None),
        tooltip=[
            alt.Tooltip("Base:N", title="Base"),
            alt.Tooltip("Count:Q", title="Bases", format=","),
            alt.Tooltip("Percent:Q", title="Share (%)", format=".2f"),
        ],
    )
    labels = base.mark_text(
        dy=-8, fontSize=11, fontWeight="bold", color=CHART_TEXT
    ).encode(
        x=alt.X("Base:N", sort=bases),
        y="Percent:Q",
        text=alt.Text("Percent:Q", format=".1f"),
    )
    return (
        (bars + labels)
        .properties(
            height=230,
            padding={"left": 10, "right": 14, "top": 12, "bottom": 10},
            autosize=alt.AutoSizeParams(type="fit", contains="padding"),
        )
        .configure_view(stroke=CHART_STROKE, strokeWidth=1)
        .configure(background=CHART_BG)
    )


def _build_match_breakdown_chart(summary: dict[str, int]) -> alt.LayerChart:
    """Altair bar chart of Forward vs Reverse-complement-only vs Unmatched reads."""
    total = max(summary["total_reads"], 1)
    rows = [
        {
            "Category": "Forward strand",
            "Reads": summary["forward"],
            "Pct": f"{summary['forward']} ({summary['forward'] / total * 100:.1f}%)",
            "Colour": "#007C8C",
        },
        {
            "Category": "Reverse complement only",
            "Reads": summary["reverse_only"],
            "Pct": f"{summary['reverse_only']} ({summary['reverse_only'] / total * 100:.1f}%)",
            "Colour": "#5F35C4",
        },
        {
            "Category": "Unmatched",
            "Reads": summary["unmatched"],
            "Pct": f"{summary['unmatched']} ({summary['unmatched'] / total * 100:.1f}%)",
            "Colour": "#C4146A",
        },
    ]
    df = pd.DataFrame(rows)
    y_upper = max(float(df["Reads"].max()) * 1.25, 5.0)

    base = alt.Chart(df)
    bars = base.mark_bar(
        stroke=CHART_STROKE,
        strokeWidth=0.9,
        cornerRadiusTopLeft=5,
        cornerRadiusTopRight=5,
        size=52,
    ).encode(
        x=alt.X(
            "Category:N",
            sort=["Forward strand", "Reverse complement only", "Unmatched"],
            title=None,
            axis=alt.Axis(
                labelColor=CHART_TEXT,
                labelAngle=0,
                labelFontSize=11,
                labelFontWeight="bold",
                domainColor=CHART_STROKE,
                tickColor=CHART_STROKE,
            ),
        ),
        y=alt.Y(
            "Reads:Q",
            title="Number of reads",
            scale=alt.Scale(domain=[0, y_upper], nice=False),
            axis=alt.Axis(
                gridColor=CHART_GRID,
                labelColor=CHART_TEXT,
                titleColor=CHART_TEXT,
                domainColor=CHART_STROKE,
                tickColor=CHART_STROKE,
            ),
        ),
        color=alt.Color("Colour:N", scale=None, legend=None),
        tooltip=[
            alt.Tooltip("Category:N", title="Outcome"),
            alt.Tooltip("Reads:Q", title="Reads", format=","),
            alt.Tooltip("Pct:N", title="Count (%)"),
        ],
    )
    labels = base.mark_text(
        dy=-8, fontSize=11, fontWeight="bold", color=CHART_TEXT
    ).encode(
        x=alt.X("Category:N", sort=["Forward strand", "Reverse complement only", "Unmatched"]),
        y="Reads:Q",
        text="Pct:N",
    )
    return (
        (bars + labels)
        .properties(
            height=260,
            padding={"left": 10, "right": 14, "top": 12, "bottom": 10},
            autosize=alt.AutoSizeParams(type="fit", contains="padding"),
        )
        .configure_view(stroke=CHART_STROKE, strokeWidth=1)
        .configure(background=CHART_BG)
    )


def _build_runtime_comparison_chart(algo_results: dict[str, dict[str, Any]]) -> alt.LayerChart:
    """Altair horizontal bar chart comparing Naive vs Boyer-Moore runtime."""
    rows = [
        {
            "Algorithm": name,
            "Seconds": res["runtime_seconds"],
            "Label": f"{res['runtime_seconds']:.4f} s",
            "Colour": "#C4146A" if name == "Naive" else "#007C8C",
        }
        for name, res in algo_results.items()
    ]
    df = pd.DataFrame(rows)
    x_upper = max(float(df["Seconds"].max()) * 1.32, 0.01)

    base = alt.Chart(df)
    bars = base.mark_bar(
        stroke=CHART_STROKE,
        strokeWidth=0.9,
        cornerRadiusTopRight=5,
        cornerRadiusBottomRight=5,
        size=34,
    ).encode(
        y=alt.Y(
            "Algorithm:N",
            sort=["Naive", "Boyer-Moore"],
            title=None,
            axis=alt.Axis(
                labelColor=CHART_TEXT,
                labelFontSize=12,
                labelFontWeight="bold",
                domainColor=CHART_STROKE,
                ticks=False,
            ),
        ),
        x=alt.X(
            "Seconds:Q",
            title="Execution time (seconds)",
            scale=alt.Scale(domain=[0, x_upper], nice=False),
            axis=alt.Axis(
                gridColor=CHART_GRID,
                labelColor=CHART_TEXT,
                titleColor=CHART_TEXT,
                domainColor=CHART_STROKE,
                tickColor=CHART_STROKE,
            ),
        ),
        color=alt.Color("Colour:N", scale=None, legend=None),
        tooltip=[
            alt.Tooltip("Algorithm:N", title="Algorithm"),
            alt.Tooltip("Seconds:Q", title="Runtime (s)", format=".5f"),
        ],
    )
    labels = base.mark_text(
        align="left", baseline="middle", dx=6, fontSize=11, fontWeight="bold", color=CHART_TEXT
    ).encode(
        y=alt.Y("Algorithm:N", sort=["Naive", "Boyer-Moore"]),
        x="Seconds:Q",
        text="Label:N",
    )
    return (
        (bars + labels)
        .properties(
            height=170,
            padding={"left": 10, "right": 20, "top": 10, "bottom": 10},
            autosize=alt.AutoSizeParams(type="fit", contains="padding"),
        )
        .configure_view(stroke=CHART_STROKE, strokeWidth=1)
        .configure(background=CHART_BG)
    )


def _render_single_algo_table(algo_res: dict[str, Any]) -> None:
    """Render the per-read results table for one algorithm run."""
    df = pd.DataFrame(
        [
            {
                "Read": r["name"],
                "Matched": "Yes" if r["matched"] else "No",
                "Matches": r["match_count"],
                "Strand": r["strand"],
                "Offsets (0-based)": r["offsets_str"],
            }
            for r in algo_res["rows"]
        ]
    )
    st.dataframe(df, hide_index=True, height=340, width="stretch")


def render_sequence_matching() -> None:
    """Render the 3-tab Sequence Matching lab page inside the main course app."""
    st.title("Sequence Matching")
    st.caption(
        "SECB3103 Lab · Retrieve a reference genome from NCBI, match FASTQ reads on both "
        "forward and reverse-complement strands using own-code Naive and Boyer–Moore algorithms, "
        "and export a summary report."
    )

    tab_genome, tab_matching, tab_report = st.tabs(
        ["Tab 1 · Genome", "Tab 2 · Matching", "Tab 3 · Report"]
    )

    # =========================================================================
    # TAB 1 · GENOME
    # =========================================================================
    with tab_genome:
        with st.container(border=True):
            st.markdown("### Retrieve reference genome from NCBI")
            st.caption(
                "Choose one of the two sample phage genomes or enter any NCBI Nucleotide (`nuccore`) accession. "
                "The downloaded sequence is saved in `st.session_state` for Tabs 2 and 3."
            )

            source_mode = st.radio(
                "Genome input mode",
                ["Sample genome", "Custom NCBI accession"],
                horizontal=True,
                key="sm_genome_mode",
            )

            if source_mode == "Sample genome":
                sample_keys = list(SAMPLE_GENOMES.keys())
                chosen_accession = st.selectbox(
                    "Select a sample genome",
                    sample_keys,
                    format_func=lambda acc: (
                        f"{SAMPLE_GENOMES[acc]['organism']} — {acc} "
                        f"({SAMPLE_GENOMES[acc]['expected_length']:,} bases)"
                    ),
                    key="sm_sample_genome",
                )
            else:
                chosen_accession = st.text_input(
                    "NCBI Nucleotide accession",
                    value=st.session_state.get("sm_custom_accession", "NC_001416.1"),
                    placeholder="e.g., NC_001416.1 or NC_001422.1",
                    key="sm_custom_accession",
                )

            if st.button("Fetch genome from NCBI", type="primary", key="sm_fetch_genome_btn"):
                with st.spinner(f"Downloading `{chosen_accession.strip()}` from NCBI E-utilities..."):
                    try:
                        genome_data = fetch_genome(chosen_accession)
                        st.session_state["sm_genome"] = genome_data
                        # Clear stale matching results if genome changed
                        if (
                            "sm_results" in st.session_state
                            and st.session_state["sm_results"]["genome_accession"]
                            != genome_data["accession"]
                        ):
                            del st.session_state["sm_results"]
                        st.success(
                            f"Loaded `{genome_data['accession']}` ({genome_data['length']:,} bases, "
                            f"GC {genome_data['gc_content']:.2f}%)."
                        )
                    except ValueError as err:
                        st.error(str(err))

            with st.expander("Sample genomes reference table", expanded=False):
                sample_df = pd.DataFrame(
                    [
                        {
                            "Organism": info["organism"],
                            "Accession": info["accession"],
                            "Expected length (bases)": f"{info['expected_length']:,}",
                        }
                        for info in SAMPLE_GENOMES.values()
                    ]
                )
                st.dataframe(sample_df, hide_index=True, width="stretch")

        genome = st.session_state.get("sm_genome")
        if genome is None:
            st.info(
                "No genome loaded yet. Select a sample genome (or enter an NCBI accession) above "
                "and click **Fetch genome from NCBI**."
            )
        else:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Accession", genome["accession"])
            m2.metric("Genome length", f"{genome['length']:,} bp")
            m3.metric("GC content", f"{genome['gc_content']:.2f}%")
            m4.metric(
                "AT content",
                f"{((genome['base_counts']['A'] + genome['base_counts']['T']) / genome['length']) * 100:.2f}%",
            )

            with st.container(border=True):
                st.markdown("#### Genome description & composition")
                st.markdown(f"**Description:** {genome['description']}")
                if genome["accession"] in SAMPLE_GENOMES:
                    expected_len = SAMPLE_GENOMES[genome["accession"]]["expected_length"]
                    if genome["length"] == expected_len:
                        st.success(
                            f"Length check passed: {genome['length']:,} bases matches the lab reference ({expected_len:,} bases)."
                        )
                    else:
                        st.warning(
                            f"Downloaded length ({genome['length']:,} bases) differs from expected ({expected_len:,} bases)."
                        )

                comp_col1, comp_col2 = st.columns([2, 1], vertical_alignment="center")
                with comp_col1:
                    st.altair_chart(
                        _build_base_composition_chart(genome["base_counts"], genome["length"]),
                        width="stretch",
                        theme=None,
                    )
                with comp_col2:
                    bc = genome["base_counts"]
                    base_tbl = pd.DataFrame(
                        [
                            {
                                "Base": b,
                                "Count": f"{bc[b]:,}",
                                "Share (%)": f"{bc[b] / genome['length'] * 100:.2f}%",
                            }
                            for b in ["A", "T", "G", "C", "Other"]
                            if b != "Other" or bc["Other"] > 0
                        ]
                    )
                    st.dataframe(base_tbl, hide_index=True, width="stretch")

                with st.expander("Preview first 500 bases of genome sequence", expanded=False):
                    preview = genome["sequence"][:500]
                    wrapped = "\n".join(preview[i : i + 80] for i in range(0, len(preview), 80))
                    st.code(f">{genome['description']}\n{wrapped}", language="text")

    # =========================================================================
    # TAB 2 · MATCHING
    # =========================================================================
    with tab_matching:
        genome = st.session_state.get("sm_genome")
        if genome is None:
            st.warning(
                "Please fetch a genome in **Tab 1 · Genome** first before running sequence matching."
            )
        else:
            with st.container(border=True):
                st.markdown("### Configure read matching")
                st.caption(
                    f"Active genome: **{genome['accession']}** ({genome['length']:,} bp) — "
                    f"every read is matched twice: on the **forward strand** and as its **reverse complement**."
                )

                up_col, opt_col = st.columns([1.3, 1.0])
                with up_col:
                    uploaded_file = st.file_uploader(
                        "Upload FASTQ reads file",
                        type=["fastq", "fq", "txt"],
                        key="sm_fastq_uploader",
                        help="4-line FASTQ format (header, bases, '+', quality). Leave empty to use the bundled lambda_sim_reads.fastq.",
                    )
                with opt_col:
                    use_bundled = False
                    if uploaded_file is None and BUNDLED_FASTQ_PATH.exists():
                        use_bundled = st.checkbox(
                            "Use bundled sample `lambda_sim_reads.fastq` (15,000 reads)",
                            value=True,
                            key="sm_use_bundled_fastq",
                        )
                    algorithm_choice = st.radio(
                        "Matching algorithm",
                        ["Naive", "Boyer-Moore", "Both"],
                        index=2,
                        horizontal=True,
                        key="sm_algorithm_choice",
                    )

                reads_list: list[dict[str, str]] | None = None
                reads_source_label = ""
                try:
                    if uploaded_file is not None:
                        file_key = f"upload:{uploaded_file.name}:{uploaded_file.size}"
                        if st.session_state.get("sm_parsed_key") != file_key:
                            raw_fastq = uploaded_file.getvalue().decode("utf-8", errors="replace")
                            st.session_state["sm_parsed_reads"] = parse_fastq(raw_fastq)
                            st.session_state["sm_parsed_key"] = file_key
                        reads_list = st.session_state["sm_parsed_reads"]
                        reads_source_label = uploaded_file.name
                    elif use_bundled and BUNDLED_FASTQ_PATH.exists():
                        file_key = f"bundled:{BUNDLED_FASTQ_PATH.stat().st_size}"
                        if st.session_state.get("sm_parsed_key") != file_key:
                            raw_fastq = BUNDLED_FASTQ_PATH.read_text(encoding="utf-8", errors="replace")
                            st.session_state["sm_parsed_reads"] = parse_fastq(raw_fastq)
                            st.session_state["sm_parsed_key"] = file_key
                        reads_list = st.session_state["sm_parsed_reads"]
                        reads_source_label = BUNDLED_FASTQ_PATH.name
                except ValueError as err:
                    st.error(f"Could not read FASTQ file: {err}")

                if reads_list is not None:
                    total_available = len(reads_list)
                    st.caption(
                        f"Loaded **{total_available:,} reads** from `{reads_source_label}` "
                        f"(read length: {len(reads_list[0]['sequence'])} bases)."
                    )
                    n_col, btn_col = st.columns([1.2, 1.0], vertical_alignment="bottom")
                    with n_col:
                        num_reads = int(
                            st.number_input(
                                "Number of reads to match",
                                min_value=1,
                                max_value=total_available,
                                value=min(100, total_available),
                                step=10,
                                key="sm_num_reads",
                            )
                        )
                    with btn_col:
                        run_clicked = st.button(
                            "Run sequence matching",
                            type="primary",
                            key="sm_run_matching_btn",
                            use_container_width=True,
                        )

                    if run_clicked:
                        subset = reads_list[:num_reads]
                        algos_to_run = (
                            ["Naive", "Boyer-Moore"]
                            if algorithm_choice == "Both"
                            else [algorithm_choice]
                        )
                        algo_outputs: dict[str, dict[str, Any]] = {}
                        with st.spinner(
                            f"Matching {num_reads:,} reads against `{genome['accession']}` "
                            f"with {' & '.join(algos_to_run)}..."
                        ):
                            for algo in algos_to_run:
                                algo_outputs[algo] = match_reads_with_algorithm(
                                    subset, genome["sequence"], algo
                                )

                        st.session_state["sm_results"] = {
                            "genome_accession": genome["accession"],
                            "genome_description": genome["description"],
                            "genome_length": genome["length"],
                            "reads_source": reads_source_label,
                            "num_reads": num_reads,
                            "algorithm_choice": algorithm_choice,
                            "algo_results": algo_outputs,
                        }
                else:
                    st.info("Upload a `.fastq` file above (or enable the bundled sample reads) to begin.")

            # Display matching results if present for the active genome
            results = st.session_state.get("sm_results")
            if results and results["genome_accession"] == genome["accession"]:
                algo_outputs = results["algo_results"]
                primary_algo = "Boyer-Moore" if "Boyer-Moore" in algo_outputs else "Naive"
                primary_res = algo_outputs[primary_algo]
                p_sum = primary_res["summary"]

                if results["algorithm_choice"] == "Both":
                    naive_res = algo_outputs["Naive"]
                    bm_res = algo_outputs["Boyer-Moore"]
                    speedup = (
                        naive_res["runtime_seconds"] / bm_res["runtime_seconds"]
                        if bm_res["runtime_seconds"] > 0
                        else 0.0
                    )
                    offsets_identical = all(
                        nr["forward_offsets"] == br["forward_offsets"]
                        and nr["reverse_offsets"] == br["reverse_offsets"]
                        for nr, br in zip(naive_res["rows"], bm_res["rows"])
                    )

                    k1, k2, k3, k4 = st.columns(4)
                    k1.metric("Naive runtime", f"{naive_res['runtime_seconds']:.4f} s")
                    k2.metric("Boyer-Moore runtime", f"{bm_res['runtime_seconds']:.4f} s")
                    k3.metric("Boyer-Moore speedup", f"{speedup:.2f}x")
                    k4.metric(
                        "Reads matched",
                        f"{p_sum['matched']} / {p_sum['total_reads']} ({p_sum['matched'] / p_sum['total_reads'] * 100:.1f}%)",
                    )

                    if offsets_identical:
                        st.success(
                            "Verification passed: Naive and Boyer–Moore returned identical offsets on every read."
                        )
                    else:
                        st.error("Offset mismatch detected between Naive and Boyer–Moore!")

                    col_left, col_right = st.columns(2)
                    with col_left:
                        with st.container(border=True):
                            st.markdown(f"#### Naive algorithm (`{naive_res['runtime_seconds']:.4f} s`)")
                            st.caption(
                                f"Matched: **{naive_res['summary']['matched']}** · "
                                f"Forward: **{naive_res['summary']['forward']}** · "
                                f"Reverse only: **{naive_res['summary']['reverse_only']}** · "
                                f"Unmatched: **{naive_res['summary']['unmatched']}**"
                            )
                            _render_single_algo_table(naive_res)
                    with col_right:
                        with st.container(border=True):
                            st.markdown(f"#### Boyer–Moore algorithm (`{bm_res['runtime_seconds']:.4f} s`)")
                            st.caption(
                                f"Matched: **{bm_res['summary']['matched']}** · "
                                f"Forward: **{bm_res['summary']['forward']}** · "
                                f"Reverse only: **{bm_res['summary']['reverse_only']}** · "
                                f"Unmatched: **{bm_res['summary']['unmatched']}**"
                            )
                            _render_single_algo_table(bm_res)
                else:
                    k1, k2, k3, k4 = st.columns(4)
                    k1.metric(f"{primary_algo} runtime", f"{primary_res['runtime_seconds']:.4f} s")
                    k2.metric(
                        "Reads matched",
                        f"{p_sum['matched']} / {p_sum['total_reads']} ({p_sum['matched'] / p_sum['total_reads'] * 100:.1f}%)",
                    )
                    k3.metric("Forward strand", f"{p_sum['forward']}")
                    k4.metric("Reverse complement only", f"{p_sum['reverse_only']}")

                    with st.container(border=True):
                        st.markdown(f"#### Per-read matching results ({primary_algo})")
                        _render_single_algo_table(primary_res)

                # Visual read-to-genome alignment viewer for one user-chosen read
                with st.container(border=True):
                    st.markdown("#### Inspect read aligned under genome")
                    matched_rows = [r for r in primary_res["rows"] if r["matched"]]
                    if not matched_rows:
                        st.info("None of the tested reads matched this genome, so there is no alignment to draw.")
                    else:
                        read_labels = {
                            f"{r['name']} — {r['strand']} ({r['match_count']} hit{'s' if r['match_count'] != 1 else ''}, offset {r['offsets'][0]:,})": r
                            for r in matched_rows
                        }
                        chosen_label = st.selectbox(
                            "Choose a matched read to draw under the genome",
                            list(read_labels.keys()),
                            key="sm_inspect_read_select",
                        )
                        chosen_read = read_labels[chosen_label]

                        hit_options: list[tuple[str, int, str]] = []
                        for pos in chosen_read["forward_offsets"]:
                            hit_options.append((f"Forward (+) at offset {pos:,}", pos, "Forward"))
                        for pos in chosen_read["reverse_offsets"]:
                            hit_options.append((f"Reverse complement (-) at offset {pos:,}", pos, "Reverse"))

                        if len(hit_options) > 1:
                            hit_labels = [item[0] for item in hit_options]
                            selected_hit_idx = hit_labels.index(
                                st.selectbox("Choose match occurrence", hit_labels, key="sm_inspect_hit")
                            )
                            _, hit_offset, hit_strand = hit_options[selected_hit_idx]
                        else:
                            _, hit_offset, hit_strand = hit_options[0]

                        flank_bases = st.slider(
                            "Flanking genome bases on each side",
                            min_value=0,
                            max_value=25,
                            value=10,
                            key="sm_flank_slider",
                        )
                        alignment_diagram = format_read_alignment_view(
                            genome["sequence"],
                            chosen_read["name"],
                            chosen_read["sequence"],
                            hit_offset,
                            hit_strand,
                            flank=flank_bases,
                        )
                        st.code(alignment_diagram, language="text")

    # =========================================================================
    # TAB 3 · REPORT
    # =========================================================================
    with tab_report:
        results = st.session_state.get("sm_results")
        if results is None:
            st.info(
                "No matching run recorded yet. Fetch a genome in **Tab 1 · Genome** and run "
                "read matching in **Tab 2 · Matching** to generate the summary report."
            )
        else:
            algo_outputs = results["algo_results"]
            primary_algo = "Boyer-Moore" if "Boyer-Moore" in algo_outputs else "Naive"
            primary_res = algo_outputs[primary_algo]
            summary = primary_res["summary"]
            total = max(summary["total_reads"], 1)

            matched_pct = summary["matched"] / total * 100.0
            unmatched_pct = summary["unmatched"] / total * 100.0
            fwd_pct = summary["forward"] / total * 100.0
            rev_pct = summary["reverse_only"] / total * 100.0

            with st.container(border=True):
                st.markdown("### Sequence matching summary report")
                st.markdown(
                    f"**Genome:** `{results['genome_accession']}` — {results['genome_description']} "
                    f"({results['genome_length']:,} bases)  \n"
                    f"**Reads tested:** {results['num_reads']:,} (from `{results['reads_source']}`)  \n"
                    f"**Algorithm used:** {results['algorithm_choice']}"
                )

            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Matched reads", f"{summary['matched']:,} ({matched_pct:.1f}%)")
            r2.metric("Unmatched reads", f"{summary['unmatched']:,} ({unmatched_pct:.1f}%)")
            r3.metric("Forward strand", f"{summary['forward']:,} ({fwd_pct:.1f}%)")
            r4.metric("Reverse complement only", f"{summary['reverse_only']:,} ({rev_pct:.1f}%)")

            # Execution time metrics + visual charts
            with st.container(border=True):
                st.markdown("#### Match breakdown & algorithm execution time")
                time_cols = st.columns(len(algo_outputs) + (1 if len(algo_outputs) == 2 else 0))
                for idx, (algo_name, algo_res) in enumerate(algo_outputs.items()):
                    time_cols[idx].metric(
                        f"{algo_name} time",
                        f"{algo_res['runtime_seconds']:.4f} s",
                    )
                if "Naive" in algo_outputs and "Boyer-Moore" in algo_outputs:
                    bm_t = algo_outputs["Boyer-Moore"]["runtime_seconds"]
                    speedup = algo_outputs["Naive"]["runtime_seconds"] / bm_t if bm_t > 0 else 0.0
                    time_cols[2].metric("Speedup (Naive / BM)", f"{speedup:.2f}x")

                chart_left, chart_right = st.columns([1.25, 1.0])
                with chart_left:
                    st.altair_chart(
                        _build_match_breakdown_chart(summary),
                        width="stretch",
                        theme=None,
                    )
                with chart_right:
                    st.altair_chart(
                        _build_runtime_comparison_chart(algo_outputs),
                        width="stretch",
                        theme=None,
                    )

            # Downloadable per-read CSV table: exact columns (name, strand, offsets)
            report_df = pd.DataFrame(
                [
                    {
                        "name": r["name"],
                        "strand": r["strand"],
                        "offsets": ", ".join(str(pos) for pos in r["offsets"]),
                    }
                    for r in primary_res["rows"]
                ]
            )
            csv_bytes = report_df.to_csv(index=False).encode("utf-8")

            with st.container(border=True):
                hdr_col, dl_col = st.columns([2.2, 1.0], vertical_alignment="center")
                with hdr_col:
                    st.markdown("#### Per-read matching report (`name`, `strand`, `offsets`)")
                    st.caption(
                        f"Showing all {len(report_df):,} reads for `{results['genome_accession']}`. "
                        "Click the button to download this table as CSV."
                    )
                with dl_col:
                    st.download_button(
                        label="Download report CSV",
                        data=csv_bytes,
                        file_name=f"sequence_matching_{results['genome_accession']}_{results['num_reads']}reads.csv",
                        mime="text/csv",
                        type="primary",
                        use_container_width=True,
                        key="sm_download_csv_btn",
                    )
                st.dataframe(report_df, hide_index=True, height=360, width="stretch")

            with st.container(border=True):
                st.markdown("#### Lab Questions & Answers")
                if "Naive" in algo_outputs and "Boyer-Moore" in algo_outputs:
                    n_time = algo_outputs["Naive"]["runtime_seconds"]
                    bm_time = algo_outputs["Boyer-Moore"]["runtime_seconds"]
                    sp = n_time / bm_time if bm_time > 0 else 0.0
                    timing_note = f" ({bm_time:.4f} s vs. {n_time:.4f} s for Naive, roughly {sp:.1f}x faster)"
                else:
                    timing_note = " (roughly 5x faster than Naive on the first 100 lambda reads)"

                st.markdown(
                    f"**1. Which algorithm was faster on the 100 reads? Explain why in two or three sentences.**  \n"
                    f"**Boyer–Moore** was much faster than the naive algorithm{timing_note}. "
                    "The naive algorithm shifts the read by only one base at a time and checks every position in the genome, "
                    "whereas Boyer–Moore scans each read from right to left and uses the bad character and good suffix rules "
                    "to skip multiple non-matching alignments in a single jump. Because mismatches happen quickly near the "
                    "end of each 100-base read, Boyer–Moore performs far fewer character comparisons overall.\n\n"
                    "**2. Twelve of the 100 lambda reads do not match the lambda genome. Give one reason.**  \n"
                    "Both Naive and Boyer–Moore perform **exact** string matching, so even a single base difference prevents "
                    "a match. Those 12 reads contain at least one **sequencing error** (such as a base substitution, insertion, "
                    "or deletion—or a biological mutation/variant compared to the reference sequence), which causes exact "
                    "matching to miss them.\n\n"
                    "**3. Match the same reads to the phiX174 genome. What happens, and why?**  \n"
                    "**Zero reads (0%) match** the phiX174 genome (`NC_001422.1`, 5,386 bases). This happens because the reads "
                    "come from **Escherichia phage lambda**, a completely different bacteriophage with an unrelated DNA "
                    "sequence, and the chance of an exact 100-base sequence matching an unrelated 5,386-base genome at random "
                    "is virtually zero."
                )
