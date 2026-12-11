"""Task 1 data-retrieval and offline caching pipeline for SECB3103 Assignment 1.

Implements:
1. retrieve_ppi_string(target_protein): Query STRING interaction_partners API.
2. UniProt Swiss-Prot filtering across 8 reference animal species (exact gene
   name, >= 3 species, human sequence length <= 1,000 aa) to keep 20 partners.
3. Multi-species protein family sequence download for all 21 proteins.
4. STRING 21-protein subnetwork retrieval via the network endpoint (%0d joined).
5. Full local disk caching (CSV, JSON, FASTA, retrieval metadata) for offline use.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any, Callable
from urllib.parse import quote

import pandas as pd
import requests


# Step 0 mapping: last digit of matric number -> human seed gene symbol
SEED_PROTEIN_MAP: dict[str, str] = {
    "0": "CDK2",
    "1": "PCNA",
    "2": "KRAS",
    "3": "MAPK1",
    "4": "CASP3",
    "5": "SOD1",
    "6": "RAC1",
    "7": "RAD51",
    "8": "BCL2",
    "9": "GSK3B",
}

DEFAULT_MATRIC_LAST_DIGIT = "1"
DEFAULT_SEED_PROTEIN = SEED_PROTEIN_MAP[DEFAULT_MATRIC_LAST_DIGIT]

# API endpoints and required Task 1 parameters
STRING_PARTNERS_URL = "https://string-db.org/api/json/interaction_partners"
STRING_NETWORK_URL = "https://string-db.org/api/json/network"
UNIPROT_SEARCH_URL = "https://rest.uniprot.org/uniprotkb/search"

CALLER_IDENTITY = "secb3103_a1_pcna"
HUMAN_TAXON_ID = 9606
REQUIRED_SCORE = 700
DEFAULT_PARTNER_LIMIT = 200
TARGET_PARTNER_COUNT = 20
MIN_SPECIES_COUNT = 3
MAX_HUMAN_LENGTH = 1000
MIN_REQUEST_INTERVAL_SECONDS = 1.05
HTTP_TIMEOUT_SECONDS = 30

# 8 reference animal species specified in Task 1
REFERENCE_SPECIES: dict[int, dict[str, str]] = {
    9606: {"common_name": "Human", "scientific_name": "Homo sapiens"},
    10090: {"common_name": "Mouse", "scientific_name": "Mus musculus"},
    10116: {"common_name": "Rat", "scientific_name": "Rattus norvegicus"},
    9913: {"common_name": "Bovine", "scientific_name": "Bos taurus"},
    9031: {"common_name": "Chicken", "scientific_name": "Gallus gallus"},
    8355: {"common_name": "African clawed frog", "scientific_name": "Xenopus laevis"},
    7955: {"common_name": "Zebrafish", "scientific_name": "Danio rerio"},
    7227: {"common_name": "Fruit fly", "scientific_name": "Drosophila melanogaster"},
}

CACHE_DIR = Path(__file__).resolve().parent / "data" / "assignment1"

_last_request_timestamp: float = 0.0
_http_session: requests.Session | None = None


def _get_session() -> requests.Session:
    """Return a shared requests Session with a descriptive User-Agent."""
    global _http_session
    if _http_session is None:
        _http_session = requests.Session()
        _http_session.headers.update({"User-Agent": "SECB3103-Assignment1/1.0"})
    return _http_session


def _rate_limited_get(
    url: str,
    params: dict[str, Any] | None = None,
    min_interval: float = MIN_REQUEST_INTERVAL_SECONDS,
    max_retries: int = 3,
) -> requests.Response:
    """Perform an HTTP GET while waiting at least 1 second between API calls."""
    global _last_request_timestamp
    session = _get_session()

    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        elapsed = time.monotonic() - _last_request_timestamp
        if _last_request_timestamp > 0 and elapsed < min_interval:
            time.sleep(min_interval - elapsed)

        try:
            response = session.get(url, params=params, timeout=HTTP_TIMEOUT_SECONDS)
            _last_request_timestamp = time.monotonic()
            if response.status_code in {429, 500, 502, 503, 504} and attempt < max_retries:
                time.sleep(min_interval * attempt)
                continue
            response.raise_for_status()
            return response
        except requests.RequestException as exc:
            _last_request_timestamp = time.monotonic()
            last_error = exc
            if attempt < max_retries:
                time.sleep(min_interval * attempt)

    raise RuntimeError(f"API request failed after {max_retries} attempts: {url}") from last_error


def retrieve_ppi_string(
    target_protein: str,
    species: int = HUMAN_TAXON_ID,
    required_score: int = REQUIRED_SCORE,
    limit: int = DEFAULT_PARTNER_LIMIT,
    caller_identity: str = CALLER_IDENTITY,
) -> pd.DataFrame:
    """Query STRING interaction_partners and return a score-sorted DataFrame.

    Uses a stable sort (mergesort) on `score` descending so STRING's original
    tie order is preserved exactly.
    """
    target_protein = target_protein.strip()
    params = {
        "identifiers": target_protein,
        "species": species,
        "required_score": required_score,
        "limit": limit,
        "caller_identity": caller_identity,
    }
    response = _rate_limited_get(STRING_PARTNERS_URL, params=params)
    records = response.json()

    if not records:
        return pd.DataFrame(
            columns=[
                "stringId_A",
                "stringId_B",
                "preferredName_A",
                "preferredName_B",
                "ncbiTaxonId",
                "score",
            ]
        )

    df = pd.DataFrame(records)
    df["score"] = pd.to_numeric(df["score"], errors="coerce")
    df = df.sort_values(by="score", ascending=False, kind="mergesort").reset_index(drop=True)
    return df


def _extract_protein_name(entry: dict[str, Any]) -> str:
    """Safely extract the recommended protein name from a UniProt JSON entry."""
    description = entry.get("proteinDescription", {})
    rec = description.get("recommendedName", {})
    full_name = rec.get("fullName", {}).get("value")
    if full_name:
        return str(full_name)
    submitted = description.get("submissionNames", [])
    if submitted and submitted[0].get("fullName", {}).get("value"):
        return str(submitted[0]["fullName"]["value"])
    return "Unknown protein"


def _classify_gene_match(entry: dict[str, Any], target_gene: str) -> tuple[str | None, str]:
    """Return (match_type, primary_gene_name) for an exact case-insensitive match.

    match_type is 'primary', 'synonym', or None if not an exact gene name match.
    """
    target_lower = target_gene.strip().lower()
    primary_gene = ""
    synonym_matched = False

    for gene_block in entry.get("genes", []):
        primary = gene_block.get("geneName", {}).get("value", "")
        if primary and not primary_gene:
            primary_gene = primary
        if primary.lower() == target_lower:
            return "primary", primary
        for syn in gene_block.get("synonyms", []):
            if syn.get("value", "").lower() == target_lower:
                synonym_matched = True

    if synonym_matched:
        return "synonym", primary_gene or target_gene
    return None, primary_gene


def fetch_uniprot_family(gene_name: str) -> dict[str, Any]:
    """Fetch reviewed (Swiss-Prot) UniProt entries for a gene across the 8 species.

    Returns a dictionary containing the human entry (if any), species count,
    and one canonical reviewed entry per qualifying reference species.
    """
    gene_clean = gene_name.strip()
    organism_clause = " OR ".join(f"organism_id:{taxid}" for taxid in REFERENCE_SPECIES)
    query = f'gene_exact:"{gene_clean}" AND reviewed:true AND ({organism_clause})'
    params = {
        "query": query,
        "format": "json",
        "size": 50,
    }
    response = _rate_limited_get(UNIPROT_SEARCH_URL, params=params)
    payload = response.json()

    candidates_by_taxon: dict[int, list[dict[str, Any]]] = {}
    for entry in payload.get("results", []):
        taxon_id = entry.get("organism", {}).get("taxonId")
        if taxon_id not in REFERENCE_SPECIES:
            continue

        match_type, primary_gene = _classify_gene_match(entry, gene_clean)
        if match_type is None:
            continue

        sequence_block = entry.get("sequence", {})
        seq_str = str(sequence_block.get("value", "")).strip()
        seq_len = int(sequence_block.get("length", len(seq_str)))
        if not seq_str:
            continue

        record = {
            "gene_query": gene_clean,
            "accession": str(entry.get("primaryAccession", "")),
            "uniprot_id": str(entry.get("uniProtkbId", "")),
            "gene_primary": primary_gene,
            "matched_as": match_type,
            "taxon_id": taxon_id,
            "common_name": REFERENCE_SPECIES[taxon_id]["common_name"],
            "scientific_name": REFERENCE_SPECIES[taxon_id]["scientific_name"],
            "protein_name": _extract_protein_name(entry),
            "length": seq_len,
            "sequence": seq_str,
        }
        candidates_by_taxon.setdefault(taxon_id, []).append(record)

    # Keep one canonical reviewed entry per species, preferring primary gene match.
    ordered_entries: list[dict[str, Any]] = []
    human_entry: dict[str, Any] | None = None
    for taxon_id in REFERENCE_SPECIES:
        taxon_candidates = candidates_by_taxon.get(taxon_id, [])
        if not taxon_candidates:
            continue
        taxon_candidates.sort(
            key=lambda item: (0 if item["matched_as"] == "primary" else 1, item["accession"])
        )
        chosen = taxon_candidates[0]
        ordered_entries.append(chosen)
        if taxon_id == HUMAN_TAXON_ID:
            human_entry = chosen

    return {
        "gene": gene_clean,
        "human_entry": human_entry,
        "human_length": human_entry["length"] if human_entry else None,
        "species_count": len(ordered_entries),
        "entries": ordered_entries,
    }


def _extract_partner_gene(row: pd.Series, seed_protein: str) -> str:
    """Return the partner gene symbol from a STRING interaction_partners row."""
    gene_a = str(row.get("preferredName_A", "")).strip()
    gene_b = str(row.get("preferredName_B", "")).strip()
    if gene_a.upper() == seed_protein.upper():
        return gene_b
    return gene_a


def filter_qualifying_partners(
    partners_df: pd.DataFrame,
    seed_protein: str,
    target_count: int = TARGET_PARTNER_COUNT,
    min_species: int = MIN_SPECIES_COUNT,
    max_human_length: int = MAX_HUMAN_LENGTH,
    progress_callback: Callable[[str], None] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    """Filter sorted STRING partners down to the first `target_count` qualifying genes."""
    selected_rows: list[dict[str, Any]] = []
    families: dict[str, list[dict[str, Any]]] = {}
    filter_log: list[dict[str, Any]] = []
    seen_genes: set[str] = {seed_protein.upper()}

    for string_rank, (_, row) in enumerate(partners_df.iterrows(), start=1):
        if len(selected_rows) >= target_count:
            break

        partner_gene = _extract_partner_gene(row, seed_protein)
        if not partner_gene or partner_gene.upper() in seen_genes:
            continue
        seen_genes.add(partner_gene.upper())

        string_score = float(row["score"])
        if progress_callback:
            progress_callback(
                f"Checking partner {partner_gene} (STRING score {string_score:.3f}; "
                f"{len(selected_rows)}/{target_count} selected)..."
            )

        family_info = fetch_uniprot_family(partner_gene)
        human_entry = family_info["human_entry"]
        species_count = family_info["species_count"]
        human_len = family_info["human_length"]

        reasons: list[str] = []
        if human_entry is None:
            reasons.append("No reviewed human Swiss-Prot entry matching exact gene name")
        if species_count < min_species:
            reasons.append(f"Only {species_count}/{len(REFERENCE_SPECIES)} reference species (< {min_species})")
        if human_len is not None and human_len > max_human_length:
            reasons.append(f"Human sequence length {human_len} aa (> {max_human_length} aa)")

        passed = len(reasons) == 0
        species_list = [entry["common_name"] for entry in family_info["entries"]]

        filter_log.append(
            {
                "string_rank": string_rank,
                "gene": partner_gene,
                "string_score": string_score,
                "status": "Kept" if passed else "Rejected",
                "human_accession": human_entry["accession"] if human_entry else None,
                "human_match_type": human_entry["matched_as"] if human_entry else None,
                "human_length": human_len,
                "species_count": species_count,
                "species": ", ".join(species_list),
                "reason": "Passed all 3 rules" if passed else "; ".join(reasons),
            }
        )

        if passed and human_entry is not None:
            selected_rows.append(
                {
                    "role": "Partner",
                    "gene": partner_gene,
                    "string_score_with_seed": string_score,
                    "human_accession": human_entry["accession"],
                    "human_uniprot_id": human_entry["uniprot_id"],
                    "human_protein_name": human_entry["protein_name"],
                    "human_length": human_len,
                    "species_count": species_count,
                    "species_list": ", ".join(species_list),
                }
            )
            families[partner_gene] = family_info["entries"]

    if len(selected_rows) < target_count:
        raise RuntimeError(
            f"Only {len(selected_rows)} qualifying partners found out of {target_count} required. "
            "Try increasing the STRING partner query limit."
        )

    return selected_rows, families, filter_log


def retrieve_subnetwork_string(
    gene_names: list[str],
    species: int = HUMAN_TAXON_ID,
    required_score: int = REQUIRED_SCORE,
    caller_identity: str = CALLER_IDENTITY,
) -> pd.DataFrame:
    """Query STRING's network endpoint for all 21 proteins joined by `%0d`."""
    encoded_identifiers = "%0d".join(quote(gene.strip(), safe="") for gene in gene_names)
    url = (
        f"{STRING_NETWORK_URL}"
        f"?identifiers={encoded_identifiers}"
        f"&species={species}"
        f"&required_score={required_score}"
        f"&caller_identity={quote(caller_identity, safe='')}"
    )
    response = _rate_limited_get(url)
    records = response.json()

    if not records:
        return pd.DataFrame(
            columns=[
                "stringId_A",
                "stringId_B",
                "preferredName_A",
                "preferredName_B",
                "ncbiTaxonId",
                "score",
            ]
        )

    df = pd.DataFrame(records)
    df["score"] = pd.to_numeric(df["score"], errors="coerce")
    df = df.sort_values(by="score", ascending=False, kind="mergesort").reset_index(drop=True)
    return df


def format_family_fasta(entries: list[dict[str, Any]], wrap_width: int = 60) -> str:
    """Format one protein family's UniProt entries as a multi-FASTA string."""
    blocks: list[str] = []
    for entry in entries:
        header = (
            f">sp|{entry['accession']}|{entry['uniprot_id']} "
            f"{entry['gene_primary']} {entry['protein_name']} "
            f"OS={entry['scientific_name']} OX={entry['taxon_id']}"
        )
        seq = entry["sequence"]
        wrapped = "\n".join(seq[i : i + wrap_width] for i in range(0, len(seq), wrap_width))
        blocks.append(f"{header}\n{wrapped}")
    return "\n".join(blocks) + ("\n" if blocks else "")


def save_task1_cache(
    seed_protein: str,
    partners_raw_df: pd.DataFrame,
    selected_proteins_df: pd.DataFrame,
    subnetwork_df: pd.DataFrame,
    families: dict[str, list[dict[str, Any]]],
    filter_log: list[dict[str, Any]],
    retrieval_dt: datetime,
    cache_dir: Path = CACHE_DIR,
) -> dict[str, Any]:
    """Persist all Task 1 API outputs, FASTA files, and metadata to local disk."""
    cache_dir = Path(cache_dir)
    fasta_dir = cache_dir / "fasta"
    fasta_dir.mkdir(parents=True, exist_ok=True)

    partners_raw_df.to_csv(cache_dir / "seed_partners_raw.csv", index=False)
    selected_proteins_df.to_csv(cache_dir / "selected_proteins.csv", index=False)
    subnetwork_df.to_csv(cache_dir / "subnetwork_21.csv", index=False)

    with (cache_dir / "families.json").open("w", encoding="utf-8") as fh:
        json.dump(families, fh, indent=2)

    fasta_files: dict[str, str] = {}
    for gene, entries in families.items():
        fasta_path = fasta_dir / f"{gene}.fasta"
        fasta_path.write_text(format_family_fasta(entries), encoding="utf-8")
        fasta_files[gene] = fasta_path.relative_to(cache_dir).as_posix()

    total_sequences = sum(len(entries) for entries in families.values())
    metadata = {
        "assignment": "SECB3103 Assignment 1 — Task 1",
        "seed_protein": seed_protein,
        "matric_last_digit": next(
            (digit for digit, gene in SEED_PROTEIN_MAP.items() if gene == seed_protein),
            None,
        ),
        "retrieval_date_iso": retrieval_dt.isoformat(),
        "retrieval_date_display": retrieval_dt.strftime("%Y-%m-%d %H:%M:%S UTC"),
        "parameters": {
            "species": HUMAN_TAXON_ID,
            "required_score": REQUIRED_SCORE,
            "partner_limit": DEFAULT_PARTNER_LIMIT,
            "caller_identity": CALLER_IDENTITY,
            "target_partner_count": TARGET_PARTNER_COUNT,
            "min_species_count": MIN_SPECIES_COUNT,
            "max_human_length": MAX_HUMAN_LENGTH,
        },
        "reference_species": {str(k): v for k, v in REFERENCE_SPECIES.items()},
        "summary": {
            "raw_seed_partners_count": len(partners_raw_df),
            "candidates_evaluated": len(filter_log),
            "selected_proteins_count": len(selected_proteins_df),
            "subnetwork_edges_count": len(subnetwork_df),
            "total_family_sequences": total_sequences,
        },
        "files": {
            "metadata": "metadata.json",
            "seed_partners_raw": "seed_partners_raw.csv",
            "selected_proteins": "selected_proteins.csv",
            "subnetwork_21": "subnetwork_21.csv",
            "families_json": "families.json",
            "fasta_files": fasta_files,
        },
        "filter_log": filter_log,
    }

    with (cache_dir / "metadata.json").open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)

    return metadata


def load_task1_cache(cache_dir: Path = CACHE_DIR) -> dict[str, Any] | None:
    """Load cached Task 1 datasets completely offline from local disk."""
    cache_dir = Path(cache_dir)
    required_files = [
        cache_dir / "metadata.json",
        cache_dir / "seed_partners_raw.csv",
        cache_dir / "selected_proteins.csv",
        cache_dir / "subnetwork_21.csv",
        cache_dir / "families.json",
    ]
    if not all(path.exists() for path in required_files):
        return None

    with (cache_dir / "metadata.json").open("r", encoding="utf-8") as fh:
        metadata = json.load(fh)
    with (cache_dir / "families.json").open("r", encoding="utf-8") as fh:
        families = json.load(fh)

    partners_raw_df = pd.read_csv(cache_dir / "seed_partners_raw.csv")
    selected_proteins_df = pd.read_csv(cache_dir / "selected_proteins.csv")
    subnetwork_df = pd.read_csv(cache_dir / "subnetwork_21.csv")

    fasta_texts: dict[str, str] = {}
    for gene in selected_proteins_df["gene"].tolist():
        fasta_path = cache_dir / "fasta" / f"{gene}.fasta"
        if fasta_path.exists():
            fasta_texts[gene] = fasta_path.read_text(encoding="utf-8")
        else:
            fasta_texts[gene] = format_family_fasta(families.get(gene, []))

    return {
        "cache_dir": str(cache_dir),
        "metadata": metadata,
        "partners_raw_df": partners_raw_df,
        "selected_proteins_df": selected_proteins_df,
        "subnetwork_df": subnetwork_df,
        "families": families,
        "fasta_texts": fasta_texts,
    }


def run_task1_pipeline(
    seed_protein: str = DEFAULT_SEED_PROTEIN,
    cache_dir: Path = CACHE_DIR,
    progress_callback: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Execute all 5 steps of Task 1 and cache all results to local disk."""
    seed_protein = seed_protein.strip().upper()
    retrieval_dt = datetime.now(timezone.utc)

    if progress_callback:
        progress_callback(f"Step 1/5: Retrieving STRING interaction partners for {seed_protein}...")
    partners_raw_df = retrieve_ppi_string(seed_protein)

    if progress_callback:
        progress_callback(f"Step 2/5: Downloading UniProt family for seed protein {seed_protein}...")
    seed_family_info = fetch_uniprot_family(seed_protein)
    seed_human = seed_family_info["human_entry"]
    if seed_human is None:
        raise RuntimeError(f"Could not find a reviewed human Swiss-Prot entry for seed {seed_protein}.")

    if progress_callback:
        progress_callback(f"Step 3/5: Filtering partners to 20 qualifying proteins and downloading families...")
    selected_partner_rows, partner_families, filter_log = filter_qualifying_partners(
        partners_raw_df,
        seed_protein=seed_protein,
        progress_callback=progress_callback,
    )

    seed_row = {
        "role": "Seed",
        "gene": seed_protein,
        "string_score_with_seed": 1.0,
        "human_accession": seed_human["accession"],
        "human_uniprot_id": seed_human["uniprot_id"],
        "human_protein_name": seed_human["protein_name"],
        "human_length": seed_family_info["human_length"],
        "species_count": seed_family_info["species_count"],
        "species_list": ", ".join(entry["common_name"] for entry in seed_family_info["entries"]),
    }

    selected_proteins_df = pd.DataFrame([seed_row] + selected_partner_rows)
    all_families: dict[str, list[dict[str, Any]]] = {seed_protein: seed_family_info["entries"]}
    all_families.update(partner_families)

    all_21_genes = selected_proteins_df["gene"].tolist()
    if progress_callback:
        progress_callback("Step 4/5: Retrieving 21-protein subnetwork from STRING...")
    subnetwork_df = retrieve_subnetwork_string(all_21_genes)

    if progress_callback:
        progress_callback("Step 5/5: Saving STRING tables, UniProt families, FASTA files, and metadata to disk...")
    save_task1_cache(
        seed_protein=seed_protein,
        partners_raw_df=partners_raw_df,
        selected_proteins_df=selected_proteins_df,
        subnetwork_df=subnetwork_df,
        families=all_families,
        filter_log=filter_log,
        retrieval_dt=retrieval_dt,
        cache_dir=cache_dir,
    )

    cached = load_task1_cache(cache_dir=cache_dir)
    if cached is None:
        raise RuntimeError("Task 1 cache verification failed after saving.")
    return cached


if __name__ == "__main__":
    result = run_task1_pipeline(
        seed_protein=DEFAULT_SEED_PROTEIN,
        progress_callback=lambda msg: print(msg, flush=True),
    )
    meta = result["metadata"]
    print("\n=== Task 1 Complete ===")
    print(f"Seed protein      : {meta['seed_protein']}")
    print(f"Retrieval date    : {meta['retrieval_date_display']}")
    print(f"Raw partners      : {meta['summary']['raw_seed_partners_count']}")
    print(f"Evaluated         : {meta['summary']['candidates_evaluated']}")
    print(f"Selected proteins : {meta['summary']['selected_proteins_count']}")
    print(f"Subnetwork edges  : {meta['summary']['subnetwork_edges_count']}")
    print(f"Total sequences   : {meta['summary']['total_family_sequences']}")
    print(f"Cache directory   : {result['cache_dir']}")
