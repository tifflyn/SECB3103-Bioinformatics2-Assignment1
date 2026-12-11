"""Task 3: PPI Network Construction and Centrality Analysis for SECB3103 Assignment 1.

Implements:
1. `generate_network(dataframe)`: Build an undirected NetworkX graph from the
   21-protein STRING subnetwork DataFrame (storing `score` as edge weight).
2. `get_centralities(network_graph)`: Compute all five required NetworkX
   centrality metrics (Degree, Betweenness, Closeness, Eigenvector, PageRank).
3. Offline caching (`run_task3_pipeline` / `load_task3_cache`) of centralities,
   topology statistics, hub/bottleneck summaries, and deterministic graph layout.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import networkx as nx
import pandas as pd

from assignment1_data import CACHE_DIR, load_task1_cache


CENTRALITY_COLUMNS: dict[str, dict[str, str]] = {
    "degree_centrality": {
        "label": "Degree",
        "nx_function": "nx.degree_centrality(G)",
        "interpretation": (
            "Counts direct partners; identifies local hubs often essential for "
            "cell survival or disease pathways."
        ),
    },
    "betweenness_centrality": {
        "label": "Betweenness",
        "nx_function": "nx.betweenness_centrality(G)",
        "interpretation": (
            "Measures frequency on shortest paths; identifies bottleneck "
            "connectors linking functional modules."
        ),
    },
    "closeness_centrality": {
        "label": "Closeness",
        "nx_function": "nx.closeness_centrality(G)",
        "interpretation": (
            "Inverse average distance to all other nodes; reflects rapid "
            "signaling and regulatory reach."
        ),
    },
    "eigenvector_centrality": {
        "label": "Eigenvector",
        "nx_function": "nx.eigenvector_centrality(G)",
        "interpretation": (
            "Scores connections to other highly connected hubs rather than "
            "treating all neighbors equally."
        ),
    },
    "pagerank": {
        "label": "PageRank",
        "nx_function": "nx.pagerank(G)",
        "interpretation": (
            "Ranks influence recursively based on neighbor importance and "
            "link structure."
        ),
    },
}


def generate_network(
    dataframe: pd.DataFrame,
    nodes: Sequence[str] | None = None,
) -> nx.Graph:
    """Construct an undirected NetworkX graph from a STRING interaction DataFrame.

    Adds all proteins as nodes and each interaction pair as an undirected edge,
    storing the STRING combined `score` as the `weight` (and `score`) attribute.
    """
    graph = nx.Graph()

    if nodes is not None:
        for gene in nodes:
            clean_gene = gene.strip()
            if clean_gene:
                graph.add_node(clean_gene)

    for _, row in dataframe.iterrows():
        protein_a = str(row["preferredName_A"]).strip()
        protein_b = str(row["preferredName_B"]).strip()
        if not protein_a or not protein_b or protein_a == protein_b:
            continue

        edge_score = float(row["score"])
        if graph.has_edge(protein_a, protein_b):
            existing_score = float(graph[protein_a][protein_b].get("score", 0.0))
            if edge_score > existing_score:
                graph[protein_a][protein_b]["score"] = edge_score
                graph[protein_a][protein_b]["weight"] = edge_score
        else:
            graph.add_edge(protein_a, protein_b, score=edge_score, weight=edge_score)

    return graph


def get_centralities(network_graph: nx.Graph) -> pd.DataFrame:
    """Compute all five required NetworkX centrality metrics for every node."""
    if network_graph.number_of_nodes() == 0:
        return pd.DataFrame(
            columns=[
                "gene",
                "degree",
                "degree_centrality",
                "betweenness_centrality",
                "closeness_centrality",
                "eigenvector_centrality",
                "pagerank",
            ]
        )

    degree_cent = nx.degree_centrality(network_graph)
    betweenness_cent = nx.betweenness_centrality(network_graph)
    closeness_cent = nx.closeness_centrality(network_graph)
    try:
        eigenvector_cent = nx.eigenvector_centrality(network_graph, max_iter=1000)
    except nx.PowerIterationFailedConvergence:
        eigenvector_cent = nx.eigenvector_centrality_numpy(network_graph)
    pagerank_cent = nx.pagerank(network_graph)

    rows: list[dict[str, Any]] = []
    for node in sorted(network_graph.nodes()):
        rows.append(
            {
                "gene": str(node),
                "degree": network_graph.degree[node],
                "degree_centrality": round(degree_cent[node], 6),
                "betweenness_centrality": round(betweenness_cent[node], 6),
                "closeness_centrality": round(closeness_cent[node], 6),
                "eigenvector_centrality": round(float(eigenvector_cent[node]), 6),
                "pagerank": round(pagerank_cent[node], 6),
            }
        )

    df = pd.DataFrame(rows)
    df = df.sort_values(
        by=["degree_centrality", "betweenness_centrality", "gene"],
        ascending=[False, False, True],
        kind="mergesort",
    ).reset_index(drop=True)
    return df


def _compute_graph_summary(graph: nx.Graph) -> dict[str, Any]:
    """Compute global topological summary metrics for the PPI subnetwork."""
    node_count = graph.number_of_nodes()
    edge_count = graph.number_of_edges()
    degrees = [graph.degree[n] for n in graph.nodes()]
    edge_scores = [float(data.get("score", 0.0)) for _, _, data in graph.edges(data=True)]
    connected = nx.is_connected(graph) if node_count > 0 else False

    return {
        "node_count": node_count,
        "edge_count": edge_count,
        "density": round(float(nx.density(graph)), 4) if node_count > 1 else 0.0,
        "is_connected": connected,
        "connected_components": nx.number_connected_components(graph) if node_count > 0 else 0,
        "average_degree": round(sum(degrees) / node_count, 2) if node_count > 0 else 0.0,
        "min_degree": min(degrees) if degrees else 0,
        "max_degree": max(degrees) if degrees else 0,
        "average_clustering": round(nx.average_clustering(graph), 4) if node_count > 0 else 0.0,
        "diameter": nx.diameter(graph) if connected and node_count > 1 else None,
        "average_shortest_path_length": (
            round(nx.average_shortest_path_length(graph), 4)
            if connected and node_count > 1
            else None
        ),
        "min_edge_score": round(min(edge_scores), 3) if edge_scores else None,
        "max_edge_score": round(max(edge_scores), 3) if edge_scores else None,
        "mean_edge_score": round(sum(edge_scores) / len(edge_scores), 3) if edge_scores else None,
    }


def _compute_layout_coordinates(graph: nx.Graph, seed_protein: str) -> dict[str, dict[str, float]]:
    """Compute deterministic 2D layout positions with the seed protein centered."""
    if graph.number_of_nodes() == 0:
        return {}

    fixed = [seed_protein] if seed_protein in graph else None
    init_pos = {seed_protein: (0.0, 0.0)} if fixed else None
    pos = nx.spring_layout(
        graph,
        pos=init_pos,
        fixed=fixed,
        k=0.95,
        iterations=200,
        seed=42,
    )

    max_extent = max(
        max(abs(float(xy[0])), abs(float(xy[1])))
        for xy in pos.values()
    )
    scale = max_extent if max_extent > 0.0 else 1.0

    coords: dict[str, dict[str, float]] = {}
    for node, xy in pos.items():
        coords[node] = {
            "x": round(float(xy[0]) / scale, 6),
            "y": round(float(xy[1]) / scale, 6),
        }
    return coords


def run_task3_pipeline(cache_dir: Path = CACHE_DIR) -> dict[str, Any]:
    """Build the 21-protein NetworkX graph, compute 5 centralities, and cache to disk."""
    task1_data = load_task1_cache(cache_dir)
    if task1_data is None:
        raise RuntimeError("Task 1 cache not found. Run Task 1 before running Task 3.")

    selected_df = task1_data["selected_proteins_df"]
    subnetwork_df = task1_data["subnetwork_df"]
    seed_protein = str(task1_data["metadata"]["seed_protein"])
    role_by_gene = dict(zip(selected_df["gene"], selected_df["role"]))
    all_21_genes = selected_df["gene"].tolist()

    graph = generate_network(subnetwork_df, nodes=all_21_genes)
    centralities_df = get_centralities(graph)
    centralities_df.insert(1, "role", centralities_df["gene"].map(lambda g: role_by_gene.get(g, "Partner")))

    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    centralities_df.to_csv(cache_path / "centralities.csv", index=False)

    top_rankings: dict[str, list[dict[str, Any]]] = {}
    for col in CENTRALITY_COLUMNS:
        ranked = centralities_df.sort_values(
            by=[col, "degree", "gene"],
            ascending=[False, False, True],
            kind="mergesort",
        ).head(5)
        top_rankings[col] = [
            {
                "gene": str(row["gene"]),
                "role": str(row["role"]),
                "value": float(row[col]),
                "degree": int(row["degree"]),
            }
            for _, row in ranked.iterrows()
        ]

    edges_list = [
        {
            "source": str(u),
            "target": str(v),
            "score": round(float(data.get("score", 0.0)), 4),
        }
        for u, v, data in sorted(graph.edges(data=True), key=lambda item: (-float(item[2].get("score", 0.0)), str(item[0]), str(item[1])))
    ]

    computed_dt = datetime.now(timezone.utc)
    analysis_payload = {
        "assignment": "SECB3103 Assignment 1 — Task 3",
        "seed_protein": seed_protein,
        "computed_date_iso": computed_dt.isoformat(),
        "computed_date_display": computed_dt.strftime("%Y-%m-%d %H:%M:%S UTC"),
        "graph_summary": _compute_graph_summary(graph),
        "centrality_metadata": CENTRALITY_COLUMNS,
        "top_rankings": top_rankings,
        "layout": _compute_layout_coordinates(graph, seed_protein),
        "edges": edges_list,
    }

    with (cache_path / "network_analysis.json").open("w", encoding="utf-8") as fh:
        json.dump(analysis_payload, fh, indent=2)

    loaded = load_task3_cache(cache_dir)
    if loaded is None:
        raise RuntimeError("Task 3 cache verification failed after saving.")
    return loaded


def load_task3_cache(cache_dir: Path = CACHE_DIR) -> dict[str, Any] | None:
    """Load cached Task 3 network centralities and graph metadata offline."""
    cache_path = Path(cache_dir)
    csv_path = cache_path / "centralities.csv"
    json_path = cache_path / "network_analysis.json"
    if not (csv_path.exists() and json_path.exists()):
        return None

    centralities_df = pd.read_csv(csv_path)
    with json_path.open("r", encoding="utf-8") as fh:
        analysis = json.load(fh)

    return {
        "cache_dir": str(cache_path),
        "centralities_df": centralities_df,
        "analysis": analysis,
    }


if __name__ == "__main__":
    result = run_task3_pipeline()
    summary = result["analysis"]["graph_summary"]
    df = result["centralities_df"]
    print("=== Task 3 Complete ===")
    print(f"Nodes              : {summary['node_count']}")
    print(f"Edges              : {summary['edge_count']}")
    print(f"Density            : {summary['density']}")
    print(f"Connected          : {summary['is_connected']} (diameter={summary['diameter']}, avg path={summary['average_shortest_path_length']})")
    print(f"Avg clustering     : {summary['average_clustering']}")
    print("\nCentralities (sorted by Degree):")
    print(df.to_string(index=False))
