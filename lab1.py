"""Lab 1: Protein retrieval and basic biochemical analysis."""

import colorsys
from io import StringIO
from urllib.parse import quote
from urllib.request import Request, urlopen

import altair as alt
import pandas as pd
import streamlit as st
from Bio import Entrez, SeqIO
from Bio.SeqUtils.ProtParam import ProteinAnalysis


AA_NAMES = {
    "A": "Ala", "C": "Cys", "D": "Asp", "E": "Glu", "F": "Phe",
    "G": "Gly", "H": "His", "I": "Ile", "K": "Lys", "L": "Leu",
    "M": "Met", "N": "Asn", "P": "Pro", "Q": "Gln", "R": "Arg",
    "S": "Ser", "T": "Thr", "V": "Val", "W": "Trp", "Y": "Tyr",
}


def retrieve_data(identifier, database="NCBI Protein"):
    """Retrieve a protein record from UniProt or NCBI Protein as a SeqRecord."""
    identifier = identifier.strip()
    if database == "UniProt":
        url = f"https://rest.uniprot.org/uniprotkb/{quote(identifier, safe='')}.fasta"
        request = Request(url, headers={"User-Agent": "Protein-Lab-Streamlit/1.0"})
        with urlopen(request, timeout=30) as response:
            fasta_text = response.read().decode("utf-8")
        return SeqIO.read(StringIO(fasta_text), "fasta")

    Entrez.email = "xinyitey1@gmail.com"  # type: ignore
    with Entrez.efetch(db="protein", id=identifier, rettype="fasta", retmode="text") as handle:
        return SeqIO.read(handle, "fasta")


def get_basic_analysis(sequence):
    """Return length, molecular weight, pI, and amino acid counts."""
    clean_sequence = "".join(str(sequence).split()).upper()
    analysis = ProteinAnalysis(clean_sequence)
    return {
        "length": len(clean_sequence),
        "molecular_weight": analysis.molecular_weight(),
        "isoelectric_point": analysis.isoelectric_point(),
        "aa_composition": analysis.count_amino_acids(),
    }


def _blend_hsl(hue_start, hue_end, ratio, saturation=0.70, lightness=0.42):
    """Sweep hue between two angles at fixed S/L so mid-tones stay vivid."""
    ratio = max(0.0, min(1.0, ratio))
    hue = (hue_start + (hue_end - hue_start) * ratio) % 360
    red, green, blue = colorsys.hls_to_rgb(hue / 360.0, lightness, saturation)
    return "#{:02X}{:02X}{:02X}".format(
        round(red * 255), round(green * 255), round(blue * 255)
    )


def build_composition_chart(aa_items, total_len):
    """Build a fully self-themed bar chart of amino acid counts.

    Bar colours are computed per row and passed to Vega as literal values
    (scale=None), so neither the app theme nor Streamlit's chart theme can
    repaint them.
    """
    counts = [count for _, count in aa_items]
    low, high = min(counts), max(counts)
    span = (high - low) or 1
    frame = pd.DataFrame(
        {
            "Residue": [f"{aa} \u00b7 {AA_NAMES.get(aa, aa)}" for aa, _ in aa_items],
            "Count": counts,
            "Frequency": [(count / total_len * 100) for count in counts],
            "Colour": [
                _blend_hsl(327, 189, (count - low) / span) for count in counts
            ],
        }
    )
    base = alt.Chart(frame)
    bars = base.mark_bar(cornerRadius=3).encode(
        y=alt.Y(
            "Residue:N",
            sort="-x",
            title=None,
            axis=alt.Axis(
                labelColor="#111111",
                labelFontSize=11,
                labelFontWeight="bold",
                labelLimit=220,
                ticks=False,
                domainColor="#4A3F2F",
                titleColor="#111111",
            ),
        ),
        x=alt.X(
            "Count:Q",
            title="Residue count",
            axis=alt.Axis(
                gridColor="rgba(46, 37, 25, 0.20)",
                labelColor="#111111",
                titleColor="#111111",
                domainColor="#4A3F2F",
                tickColor="#4A3F2F",
            ),
        ),
        color=alt.Color("Colour:N", scale=None, legend=None),
        tooltip=[
            alt.Tooltip("Residue:N", title="Residue"),
            alt.Tooltip("Count:Q", title="Count"),
            alt.Tooltip("Frequency:Q", title="Frequency (%)", format=".1f"),
        ],
    )
    value_labels = base.mark_text(
        align="left", baseline="middle", dx=5, fontSize=10, fontWeight="bold", color="#111111"
    ).encode(
        y=alt.Y("Residue:N", sort="-x"),
        x="Count:Q",
        text=alt.Text("Count:Q"),
    )
    return (
        (bars + value_labels)
        .properties(height=max(360, 24 * len(frame)))
        .configure_view(stroke="#4A3F2F", strokeWidth=1)
        .configure(background="#FFF8DF")
    )


def render_lab1():
    """Render protein retrieval and biochemical analysis."""
    st.title("Protein retrieval & basic analysis")
    st.caption("Retrieve a protein record from UniProt or NCBI, then review its sequence and properties.")

    with st.container(border=True):
        input_col, source_col, action_col = st.columns([2.2, 1.2, 1], vertical_alignment="bottom")
        with input_col:
            protein_id = st.text_input("Accession or protein ID", placeholder="e.g., P04637", key="lab1_protein_id")
        with source_col:
            database = st.selectbox("Database", ["UniProt", "NCBI Protein"], key="lab1_database")
        with action_col:
            retrieve_clicked = st.button("Retrieve", key="lab1_retrieve", type="primary", width="stretch")

    signature = (protein_id.strip(), database)
    if retrieve_clicked:
        st.session_state.pop("lab1_record", None)
        if not protein_id.strip():
            st.warning("Enter an accession or protein ID first.")
        else:
            try:
                with st.spinner(f"Fetching the record from {database}..."):
                    record = retrieve_data(protein_id, database)
                st.session_state["lab1_record"] = {
                    "signature": signature,
                    "name": record.name,
                    "description": record.description,
                    "sequence": str(record.seq),
                }
            except Exception as error:
                st.error(f"Error retrieving or analyzing data: {error}")

    saved_record = st.session_state.get("lab1_record")
    if saved_record and saved_record["signature"] == signature:
        sequence = saved_record["sequence"]
        analysis = get_basic_analysis(sequence)
        total_len = analysis["length"] if analysis["length"] > 0 else 1
        st.success("Protein sequence retrieved successfully.")
        st.markdown(f"### {saved_record['description']}")
        st.caption(f"Accession/name: {saved_record['name']} · Source: {database}")

        with st.container(border=True):
            st.markdown("#### FASTA sequence")
            wrapped_sequence = "\n".join(
                sequence[index : index + 60] for index in range(0, len(sequence), 60)
            )
            st.code(f">{saved_record['description']}\n{wrapped_sequence}", language="text")

        metric_col1, metric_col2, metric_col3 = st.columns(3)
        metric_col1.metric("Sequence length", f"{analysis['length']} aa")
        metric_col2.metric("Molecular weight", f"{analysis['molecular_weight']:.2f} Da")
        metric_col3.metric("Isoelectric point", f"{analysis['isoelectric_point']:.2f}")

        aa_items = list(analysis["aa_composition"].items())
        with st.container(border=True):
            st.markdown("#### Amino acid composition")
            chart_tab, table_tab = st.tabs(["Composition chart", "Composition table"])
            with chart_tab:
                st.altair_chart(
                    build_composition_chart(aa_items, total_len),
                    width="stretch",
                    theme=None,
                )
            with table_tab:
                st.caption(f"Compact breakdown of all 20 canonical amino acids ({total_len} total residues):")
                sub_cols = st.columns(4)
                for col_idx, col in enumerate(sub_cols):
                    with col:
                        chunk = aa_items[col_idx * 5 : (col_idx + 1) * 5]
                        chunk_data = [
                            {
                                "Residue": f"{aa} ({AA_NAMES.get(aa, aa)})",
                                "Count": count,
                                "Freq (%)": f"{(count / total_len * 100):.1f}%",
                            }
                            for aa, count in chunk
                        ]
                        st.dataframe(
                            pd.DataFrame(chunk_data),
                            hide_index=True,
                            width="stretch",
                        )


if __name__ == "__main__":
    st.set_page_config(page_title="Lab 1 · Protein Retrieval", page_icon="🧬", layout="wide")
    render_lab1()
