# SECB3103 Bioinformatics II — Course Streamlit App

Integrated Streamlit application combining all course work from Lab 1 through Assignment 1 (**Seed Protein: PCNA**) and the **Sequence Matching** lab.

## Included Pages
- **Lab 1:** Protein sequence retrieval & physicochemical analysis
- **Lab 2:** NCBI Entrez search & sequence exploration
- **Assignment 1 — Conservation vs. Connectivity (PCNA):**
  - **Task 1 (`assignment1_data.py`):** STRING high-confidence PPI retrieval (`score >= 0.70`), UniProt Swiss-Prot ortholog filtering across 8 reference species, and local offline disk caching in `data/assignment1/`.
  - **Task 2 (`assignment1_msa.py`):** From-scratch Needleman-Wunsch global pairwise alignment, Centre-Star Multiple Sequence Alignment (`build_msa`), Sum-of-Pairs scoring (`sp_score`), Shannon column entropy (`column_entropy`), and family conservation scoring (`conservation_score`).
  - **Task 3 (`assignment1_network.py`):** NetworkX graph construction and five centrality measures (Degree, Betweenness, Closeness, Eigenvector, PageRank).
  - **Task 5 (`assignment1_stats.py` & `lab1-TEYXINYI.py`):** Spearman rank correlation analysis and interactive offline dashboard merged into the main course app.
- **Sequence Matching (`sequence_matching.py`):**
  - **Tab 1 · Genome:** Downloads sample phage genomes (`NC_001416.1` lambda, `NC_001422.1` phiX174) or any custom NCBI Nucleotide accession via `fetch_genome(accession)`, showing description, length, GC content, and base composition stored in `st.session_state`.
  - **Tab 2 · Matching:** Parses uploaded FASTQ reads (or the bundled `data/sequence_matching/lambda_sim_reads.fastq`), matches forward and reverse-complement strands (`revcomp`) using from-scratch `naive(p, t)` and `boyer_moore(p, t)` (bad character + good suffix rules), compares runtimes side by side, and draws any chosen read aligned under the genome.
  - **Tab 3 · Report:** Summarises matched/unmatched and forward vs. reverse-complement counts and percentages, compares algorithm execution times, exports a downloadable per-read CSV (`name`, `strand`, `offsets`), and presents the lab Q&A.

## Running Locally
```bash
pip install -r requirements.txt
streamlit run lab1-TEYXINYI.py
```

All Assignment 1 datasets and precomputed alignments are cached in `data/assignment1/` so the Assignment 1 page runs completely offline, and the sample reads file for the Sequence Matching lab is included at `data/sequence_matching/lambda_sim_reads.fastq`.
