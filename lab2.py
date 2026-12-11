"""Lab 2: Manual pairwise protein sequence alignment (global & local)."""

from urllib.parse import quote
from urllib.request import Request, urlopen

import pandas as pd
import streamlit as st
from Bio import Entrez


VALID_PROTEIN_SYMBOLS = set("ACDEFGHIKLMNPQRSTVWYBZXUO*")


def pairwise_alignment(sequence_a, sequence_b, mode, match_score, mismatch_score, gap_score):
    """Manual Needleman-Wunsch (global) / Smith-Waterman (local) alignment."""
    row_count, column_count = len(sequence_a) + 1, len(sequence_b) + 1
    scores = [[0] * column_count for _ in range(row_count)]
    traceback: list[list[str | None]] = [[None] * column_count for _ in range(row_count)]

    if mode == "Global":
        for row in range(1, row_count):
            scores[row][0] = row * gap_score
            traceback[row][0] = "up"
        for column in range(1, column_count):
            scores[0][column] = column * gap_score
            traceback[0][column] = "left"

    best_score = 0
    best_position = (0, 0)
    for row in range(1, row_count):
        for column in range(1, column_count):
            substitution = match_score if sequence_a[row - 1] == sequence_b[column - 1] else mismatch_score
            choices: list[tuple[int, str | None]] = [
                (scores[row - 1][column - 1] + substitution, "diagonal"),
                (scores[row - 1][column] + gap_score, "up"),
                (scores[row][column - 1] + gap_score, "left"),
            ]
            if mode == "Local":
                choices.append((0, None))
            scores[row][column], traceback[row][column] = max(choices, key=lambda item: item[0])
            if mode == "Local" and scores[row][column] > best_score:
                best_score = scores[row][column]
                best_position = (row, column)

    if mode == "Global":
        best_score = scores[-1][-1]
        row, column = len(sequence_a), len(sequence_b)
    else:
        row, column = best_position

    aligned_a, aligned_b = [], []
    path = [(row, column)]
    while (mode == "Global" and (row > 0 or column > 0)) or (
        mode == "Local" and row > 0 and column > 0 and scores[row][column] > 0
    ):
        direction = traceback[row][column]
        if direction == "diagonal":
            aligned_a.append(sequence_a[row - 1])
            aligned_b.append(sequence_b[column - 1])
            row, column = row - 1, column - 1
        elif direction == "up":
            aligned_a.append(sequence_a[row - 1])
            aligned_b.append("-")
            row -= 1
        elif direction == "left":
            aligned_a.append("-")
            aligned_b.append(sequence_b[column - 1])
            column -= 1
        else:
            break
        path.append((row, column))

    return best_score, "".join(reversed(aligned_a)), "".join(reversed(aligned_b)), scores, path


def parse_protein_text(raw_text: str) -> tuple[str, str]:
    """Extract the first FASTA header and normalize sequence text."""
    header: str = ""
    sequence_lines = []
    for line in raw_text.splitlines():
        stripped = line.strip()
        if stripped.startswith(">"):
            if not header:
                header = stripped[1:].strip()
            elif sequence_lines:
                break
        elif stripped:
            sequence_lines.append(stripped)
    sequence = "".join("".join(sequence_lines).split()).upper()
    return sequence, header


@st.cache_data(ttl=3600, max_entries=64)
def fetch_protein_fasta(identifier, database):
    """Fetch one protein FASTA record from UniProt or NCBI Protein."""
    identifier = identifier.strip()
    if database == "UniProt":
        url = f"https://rest.uniprot.org/uniprotkb/{quote(identifier, safe='')}.fasta"
        request = Request(url, headers={"User-Agent": "Protein-Lab-Streamlit/1.0"})
        with urlopen(request, timeout=30) as response:
            return response.read().decode("utf-8")

    Entrez.email = "xinyitey1@gmail.com"  # type: ignore
    with Entrez.efetch(db="protein", id=identifier, rettype="fasta", retmode="text") as handle:
        return handle.read()


def show_protein_input(sequence_label, slot):
    """Render one paste-or-fetch input and return its raw sequence/FASTA text."""
    with st.container(border=True):
        st.markdown(f"#### {sequence_label}")
        source_mode = st.selectbox(
            f"Input method for {sequence_label}",
            ["Paste sequence / FASTA", "Fetch from UniProt", "Fetch from NCBI Protein"],
            key=f"lab2_{slot}_source_mode",
        )
        if source_mode == "Paste sequence / FASTA":
            return st.text_area(
                f"{sequence_label} raw sequence or FASTA",
                placeholder=">sp|P04637|P53_HUMAN Tumor protein p53\nMEEPQSDPSVEPPLS",
                key=f"lab2_{slot}_pasted_text",
                height=130,
            )

        database = "UniProt" if source_mode == "Fetch from UniProt" else "NCBI"
        fetched_key = f"lab2_{slot}_{database.lower()}_fetched_fasta"
        fetch_col1, fetch_col2 = st.columns([2.5, 1], vertical_alignment="bottom")
        with fetch_col1:
            identifier = st.text_input(
                f"{database} accession or Protein ID",
                placeholder="e.g., P04637" if database == "UniProt" else "e.g., NP_000537.3",
                key=f"lab2_{slot}_accession",
            )
        with fetch_col2:
            fetch_clicked = st.button("Fetch", key=f"lab2_{slot}_fetch", width="stretch")

        if fetch_clicked:
            st.session_state.pop(fetched_key, None)
            if not identifier.strip():
                st.error(f"Enter a {database} accession or Protein ID first.")
            else:
                try:
                    with st.spinner(f"Fetching {sequence_label} from {database}..."):
                        st.session_state[fetched_key] = fetch_protein_fasta(identifier, database)
                except Exception as error:
                    st.error(f"Could not fetch {sequence_label}: {error}")
        raw_text = st.session_state.get(fetched_key, "")
        if raw_text:
            st.success(f"{sequence_label} record loaded from {database}.")
        return raw_text


def render_lab2():
    """Render manual global/local protein alignment and matrix backtrace."""
    st.title("Pairwise sequence alignment")
    st.caption("Align two proteins using a manual dynamic programming implementation.")
    st.caption("Allowed symbols: the 20 canonical amino acids plus B, Z, X, U, O, and * (stop codon).")
    st.caption("Symbols are compared literally: identical symbols receive the match score; differing symbols receive the mismatch score.")

    input_col1, input_col2 = st.columns(2)
    with input_col1:
        raw_a = show_protein_input("Sequence 1", "sequence_a")
    with input_col2:
        raw_b = show_protein_input("Sequence 2", "sequence_b")
    sequence_a, header_a = parse_protein_text(raw_a)
    sequence_b, header_b = parse_protein_text(raw_b)
    if header_a:
        st.caption(f"Sequence 1 record: {header_a} · {len(sequence_a)} residues")
    if header_b:
        st.caption(f"Sequence 2 record: {header_b} · {len(sequence_b)} residues")

    with st.container(border=True):
        st.markdown("#### Alignment configuration")
        settings_col1, settings_col2 = st.columns([1.2, 2.8], vertical_alignment="center")
        with settings_col1:
            mode = st.radio("Alignment type", ["Global", "Local"], horizontal=True, key="lab2_alignment_mode")
        with settings_col2:
            score_col1, score_col2, score_col3 = st.columns(3)
            match_score = score_col1.number_input("Match score", value=1, step=1, key="lab2_match_score")
            mismatch_score = score_col2.number_input("Mismatch score", value=-1, step=1, key="lab2_mismatch_score")
            gap_score = score_col3.number_input("Gap penalty", value=-1, step=1, key="lab2_gap_score")

        matrix_cap = st.slider(
            "Matrix display limit per sequence", 20, 500, 100, step=10,
            help="The full matrix is computed; for long sequences, the visual table can show a selected slice.",
            key="lab2_matrix_cap",
        )

    signature = (sequence_a, sequence_b, mode, match_score, mismatch_score, gap_score)

    align_col, _ = st.columns([1, 3])
    with align_col:
        align_clicked = st.button("Align sequences", type="primary", key="lab2_align_button", width="stretch")

    if align_clicked:
        st.session_state.pop("lab2_alignment_result", None)
        invalid_a = sorted(set(sequence_a) - VALID_PROTEIN_SYMBOLS)
        invalid_b = sorted(set(sequence_b) - VALID_PROTEIN_SYMBOLS)
        if not sequence_a or not sequence_b:
            st.error("Enter both protein sequences before aligning.")
        elif invalid_a or invalid_b:
            if invalid_a:
                st.error(f"Sequence 1 contains invalid character(s): {', '.join(repr(char) for char in invalid_a)}")
            if invalid_b:
                st.error(f"Sequence 2 contains invalid character(s): {', '.join(repr(char) for char in invalid_b)}")
        else:
            with st.spinner("Computing the full dynamic programming matrix and alignment..."):
                alignment = pairwise_alignment(sequence_a, sequence_b, mode, match_score, mismatch_score, gap_score)
            st.session_state["lab2_alignment_result"] = {"signature": signature, "alignment": alignment}

    saved = st.session_state.get("lab2_alignment_result")
    if not saved or saved["signature"] != signature:
        return

    score, aligned_a, aligned_b, full_matrix, path = saved["alignment"]
    with st.container(border=True):
        st.markdown(f"#### {mode} alignment result")
        metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
        metric_col1.metric("Alignment score", score)
        metric_col2.metric("Aligned length", f"{len(aligned_a)} cols")
        identity_count = sum(a == b for a, b in zip(aligned_a, aligned_b))
        metric_col3.metric("Exact matches", f"{identity_count}")
        identity_pct = (identity_count / len(aligned_a) * 100) if aligned_a else 0
        metric_col4.metric("Identity", f"{identity_pct:.1f}%")

        st.markdown("##### Aligned sequences")
        st.code(
            f"Sequence 1  {aligned_a}\n"
            f"             {''.join('|' if a == b else ' ' for a, b in zip(aligned_a, aligned_b))}\n"
            f"Sequence 2  {aligned_b}",
            language="text",
        )

    row_count, column_count = len(sequence_a), len(sequence_b)
    if row_count > matrix_cap or column_count > matrix_cap:
        st.warning(
            f"The full {row_count + 1} × {column_count + 1} dynamic programming matrix was computed. "
            f"For display performance, choose a slice of up to {matrix_cap} residues per sequence."
        )
        show_matrix = st.checkbox("Show a slice of the full scoring matrix", value=False, key="lab2_show_matrix_slice")
        if show_matrix:
            slice_col1, slice_col2 = st.columns(2)
            row_start = slice_col1.number_input("Matrix row start (sequence 1 coordinate)", 0, row_count, 0, key="lab2_matrix_row_start")
            col_start = slice_col2.number_input("Matrix column start (sequence 2 coordinate)", 0, column_count, 0, key="lab2_matrix_col_start")
            row_end = min(row_start + matrix_cap, row_count)
            col_end = min(col_start + matrix_cap, column_count)
        else:
            row_start = col_start = row_end = col_end = 0
    else:
        show_matrix = True
        row_start, col_start = 0, 0
        row_end, col_end = row_count, column_count

    if show_matrix:
        row_labels = ["(0) -"] + [f"({index}) {residue}" for index, residue in enumerate(sequence_a, start=1)]
        column_labels = ["(0) -"] + [f"({index}) {residue}" for index, residue in enumerate(sequence_b, start=1)]
        visible_matrix = pd.DataFrame(
            [line[col_start:col_end + 1] for line in full_matrix[row_start:row_end + 1]],
            index=row_labels[row_start:row_end + 1],
            columns=column_labels[col_start:col_end + 1],
        )
        visible_path = {
            (row - row_start, column - col_start)
            for row, column in path
            if row_start <= row <= row_end and col_start <= column <= col_end
        }

        def highlight_backtrace(_):
            styles = pd.DataFrame("", index=visible_matrix.index, columns=visible_matrix.columns)
            for row, column in visible_path:
                styles.iat[row, column] = (
                    "background-color: #F6D96B; color: #141414; font-weight: 800"
                )
            return styles

        with st.container(border=True):
            st.markdown("#### Dynamic programming scoring matrix")
            st.caption("Amber gold cells mark the backtrace path within the displayed matrix.")
            st.dataframe(
                visible_matrix.style.set_properties(**{"background-color": "#FFF8DF", "color": "#111111"})
                .apply(highlight_backtrace, axis=None),
                width="stretch",
                alt="Dynamic programming scoring matrix with the backtrace path highlighted",
            )

    with st.expander("Show full backtrace path"):
        st.write("Coordinates from the full matrix, listed from endpoint to start as (row, column).")
        st.code(" → ".join(f"({row}, {column})" for row, column in path), language="text")


if __name__ == "__main__":
    st.set_page_config(page_title="Lab 2 · Pairwise Alignment", page_icon="🧬", layout="wide")
    render_lab2()
