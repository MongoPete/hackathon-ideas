"""
VoyageAI Embedding Helper + Atlas Vector Search Index Management
================================================================
Handles:
  - Embedding text using VoyageAI (voyage-3, 1024 dims)
  - Creating the Atlas Vector Search index on graph_nodes
  - Batch embedding with rate-limit safety

Vector search index is on `graph_nodes.embedding` (cosine similarity, 1024 dims).
This collection is MongoDB's document-model materialisation of the triple store —
enabling native $graphLookup traversal AND semantic vector search from one collection.
"""

import os
import time
import logging
from typing import Optional, Tuple

logger = logging.getLogger(__name__)

EMBED_MODEL      = os.environ.get("VOYAGE_EMBED_MODEL", "voyage-3")
EMBED_DIMENSIONS = 1024   # voyage-3 native dimensions
VECTOR_INDEX     = "graph_nodes_vector"
NODES_COLL       = os.environ.get("GRAPH_NODES_COLLECTION", "graph_nodes")

# Voyage batch limit
_BATCH_SIZE = 50


def get_voyage_client():
    """Return a voyageai.Client (lazy import so app starts without the key)."""
    key = os.environ.get("VOYAGE_API_KEY", "").strip()
    if not key:
        raise RuntimeError("VOYAGE_API_KEY is not set")
    import voyageai
    return voyageai.Client(api_key=key)


def embed_texts(
    texts: list[str],
    input_type: str = "document",
    model: Optional[str] = None,
    client=None,
) -> list[list[float]]:
    """
    Embed a list of texts using VoyageAI.
    Batches automatically and retries once on transient errors.

    input_type: "document" for indexing, "query" for search-time embedding
    Returns list of embedding vectors (each 1024 floats for voyage-3).
    """
    if client is None:
        client = get_voyage_client()
    model = model or EMBED_MODEL

    all_embeddings: list[list[float]] = []
    for i in range(0, len(texts), _BATCH_SIZE):
        batch = texts[i: i + _BATCH_SIZE]
        for attempt in range(2):
            try:
                result = client.embed(batch, model=model, input_type=input_type)
                all_embeddings.extend(result.embeddings)
                break
            except Exception as e:
                if attempt == 0:
                    logger.warning("VoyageAI embed retry after error: %s", e)
                    time.sleep(1)
                else:
                    raise
    return all_embeddings


def node_to_text(node: dict) -> str:
    """
    Build a rich text representation of a graph node for embedding.
    Combines label, type, and all literal properties into one string.
    """
    parts: list[str] = []

    if node.get("label"):
        parts.append(node["label"])

    # Human-readable type names
    for t in (node.get("types") or []):
        local = t.split("/")[-1].split("#")[-1]
        if local not in ("Class", "NamedIndividual"):
            parts.append(f"Type: {local}")

    # Literal properties
    for k, v in (node.get("properties") or {}).items():
        pred = k.split("/")[-1].split("#")[-1]
        parts.append(f"{pred}: {v}")

    # Connection summaries (predicate names only — objects embedded elsewhere)
    for conn in (node.get("connections") or []):
        pred = conn["predicate"].split("/")[-1].split("#")[-1]
        obj  = conn["object"].split("/")[-1].split("#")[-1]
        parts.append(f"{pred} {obj}")

    if not parts:
        # Fallback for sparse nodes (OWL classes with no label/properties)
        parts.append(_shorten(node.get("uri", "unknown")))
    return ". ".join(parts)


def _shorten(uri: str) -> str:
    return uri.split("/")[-1].split("#")[-1]


def create_vector_index(db, force: bool = False) -> dict:
    """
    Create the Atlas Vector Search index on graph_nodes.embedding.
    Uses the MongoDB 7.0+ createSearchIndexes command.

    Returns {"status": "created" | "exists" | "error", "message": str}
    """
    coll = db[NODES_COLL]

    # Check if index already exists
    try:
        existing = list(coll.list_search_indexes())
        names    = [idx.get("name") for idx in existing]
        if VECTOR_INDEX in names and not force:
            return {"status": "exists", "message": f"Index '{VECTOR_INDEX}' already exists."}
    except Exception:
        pass  # list_search_indexes may not be available on older drivers

    index_def = {
        "name": VECTOR_INDEX,
        "type": "vectorSearch",
        "definition": {
            "fields": [
                {
                    "type":          "vector",
                    "path":          "embedding",
                    "numDimensions": EMBED_DIMENSIONS,
                    "similarity":    "cosine",
                },
                # Filter fields — allow filtering by graphId or tenant
                {"type": "filter", "path": "graphId"},
                {"type": "filter", "path": "tenant_id"},
            ]
        },
    }

    try:
        coll.create_search_index(index_def)
        return {
            "status":  "created",
            "message": f"Index '{VECTOR_INDEX}' creation requested. "
                       f"Atlas builds it asynchronously — allow 1–3 minutes.",
        }
    except Exception as e:
        return {
            "status":  "error",
            "message": f"Could not create index programmatically: {e}. "
                       f"Create it manually in Atlas UI:\n"
                       f"  Collection: {NODES_COLL}\n"
                       f"  Type: vectorSearch\n"
                       f"  Field: embedding  dims: {EMBED_DIMENSIONS}  similarity: cosine",
        }


def embed_query(question: str, client=None) -> list[float]:
    """Embed a single query string for search-time use."""
    results = embed_texts([question], input_type="query", client=client)
    return results[0]


# ── Query embedding cache ─────────────────────────────────────────────────── #
# Keyed by normalised query string → {"vector": [...], "original": str}
_EMBED_CACHE: dict[str, dict] = {}

# Jaccard similarity threshold for fuzzy cache hits (0–1)
FUZZY_THRESHOLD = 0.55


def _normalize(text: str) -> str:
    """Lowercase, collapse whitespace, strip punctuation noise."""
    import re
    return re.sub(r"\s+", " ", text.strip().lower())


def _jaccard(a: str, b: str) -> float:
    """Token-level Jaccard similarity between two normalised strings."""
    sa, sb = set(a.split()), set(b.split())
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / len(sa | sb)


def _find_fuzzy_match(norm_query: str) -> Tuple[Optional[str], float]:
    """
    Scan the cache for a token-similar query.
    Returns (cached_key, similarity) or (None, 0.0).
    """
    best_key, best_sim = None, 0.0
    for key in _EMBED_CACHE:
        sim = _jaccard(norm_query, key)
        if sim > best_sim:
            best_key, best_sim = key, sim
    if best_sim >= FUZZY_THRESHOLD:
        return best_key, best_sim
    return None, 0.0


def embed_query_cached(
    question: str,
    client=None,
) -> Tuple[list, dict]:
    """
    Embed a query with two-level caching:
      1. Exact match on normalised text  → instant, no API call
      2. Jaccard fuzzy match (≥ 0.65)   → instant, no API call, flags similarity
      3. Miss                            → calls VoyageAI, stores result

    Returns:
        (vector, cache_info)

    cache_info keys:
        hit        bool   — True if served from cache
        type       str    — 'exact' | 'fuzzy' | 'miss'
        matched_query str — the original cached query that matched (fuzzy only)
        similarity float  — Jaccard similarity (fuzzy only)
    """
    norm = _normalize(question)

    # ── 1. Exact match ────────────────────────────────────────────────────── #
    if norm in _EMBED_CACHE:
        return _EMBED_CACHE[norm]["vector"], {
            "hit": True,
            "type": "exact",
            "matched_query": _EMBED_CACHE[norm]["original"],
            "similarity": 1.0,
        }

    # ── 2. Fuzzy match ────────────────────────────────────────────────────── #
    fuzzy_key, sim = _find_fuzzy_match(norm)
    if fuzzy_key:
        return _EMBED_CACHE[fuzzy_key]["vector"], {
            "hit": True,
            "type": "fuzzy",
            "matched_query": _EMBED_CACHE[fuzzy_key]["original"],
            "similarity": round(sim, 3),
        }

    # ── 3. Cache miss — call VoyageAI ─────────────────────────────────────── #
    vector = embed_texts([question], input_type="query", client=client)[0]
    _EMBED_CACHE[norm] = {"vector": vector, "original": question}
    return vector, {"hit": False, "type": "miss", "matched_query": None, "similarity": 0.0}
