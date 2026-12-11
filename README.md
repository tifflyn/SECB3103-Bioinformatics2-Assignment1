# SECB3103 Bioinformatics II — Course Streamlit App

Integrated Streamlit application combining all course work from Lab 1 through Assignment 1 (**Seed Protein: PCNA**).

## Included Pages
- **Lab 1:** Protein sequence retrieval & physicochemical analysis
- **Lab 2:** NCBI Entrez search & sequence exploration
- **Assignment 1 — Conservation vs. Connectivity (PCNA):**
  - **Task 1 (`assignment1_data.py`):** STRING high-confidence PPI retrieval (`score >= 0.70`), UniProt Swiss-Prot ortholog filtering across 8 reference species, and local offline disk caching in `data/assignment1/`.
  - **Task 2 (`assignment1_msa.py`):** From-scratch Needleman-Wunsch global pairwise alignment, Centre-Star Multiple Sequence Alignment (`build_msa`), Sum-of-Pairs scoring (`sp_score`), Shannon column entropy (`column_entropy`), and family conservation scoring (`conservation_score`).
  - **Task 3 (`assignment1_network.py`):** NetworkX graph construction and five centrality measures (Degree, Betweenness, Closeness, Eigenvector, PageRank).
  - **Task 5 (`assignment1_stats.py` & `lab1-TEYXINYI.py`):** Spearman rank correlation analysis and interactive offline dashboard merged into the main course app.

## Running Locally
```bash
pip install -r requirements.txt
streamlit run lab1-TEYXINYI.py
```

All Assignment 1 datasets and precomputed alignments are cached in `data/assignment1/` so the Assignment 1 page runs completely offline.
