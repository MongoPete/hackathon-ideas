"""
GraphRAG Engine — Graph-Augmented Retrieval for Manufacturing Knowledge
=======================================================================
Combines two MongoDB capabilities to give an LLM graph-aware context:

  Step 1  $vectorSearch   — semantic anchor: find relevant nodes by meaning
  Step 2  $graphLookup    — structural expansion: traverse connected subgraph
  Step 3  LLM             — synthesise grounded answer from graph context

The `graph_nodes` collection is MongoDB's document-model materialisation of the
RDF triple store.  Each document represents one node (part, assembly, NC, plant,
operation) with:
  - label, types, properties     (structured metadata)
  - connections[]                (outgoing edges → other node URIs)
  - embedding                    (VoyageAI 1024-dim vector for semantic search)

This dual-representation means one MongoDB collection serves as BOTH the graph
store for $graphLookup traversal AND the vector store for semantic retrieval —
the foundation of GraphRAG without a separate graph or vector database.
"""

import os
import time
import logging
from typing import Optional

logger = logging.getLogger(__name__)

NODES_COLL   = os.environ.get("GRAPH_NODES_COLLECTION", "graph_nodes")
VECTOR_INDEX = "graph_nodes_vector"
MFG_NS       = os.environ.get("MFG_NAMESPACE", "http://meridian.com/mfg/")

_GRAPHLOOKUP_SKIP_PREDICATES = {
    "http://www.w3.org/1999/02/22-rdf-syntax-ns#type",
    "http://www.w3.org/2000/01/rdf-schema#subClassOf",
    "http://www.w3.org/2000/01/rdf-schema#label",
    "http://www.w3.org/2002/07/owl#Class",
}

SYSTEM_PROMPT = """You are a manufacturing knowledge assistant embedded in the \
the industrial manufacturing knowledge platform.

You answer questions about parts, assemblies, operations, plants, and \
non-conformances using the graph context below. The context was retrieved by:
  1. Semantic vector search (VoyageAI embeddings) — finding relevant nodes
  2. MongoDB $graphLookup traversal — expanding connected neighbours

Rules:
- Ground every statement in the provided context. Do not invent part numbers.
- Highlight safety risks, quality gate statuses, and regulatory flags.
- Be concise but complete. Use bullet points for lists of issues or findings.
- If the context is insufficient, say so explicitly."""


# ── Graph traversal via $graphLookup ─────────────────────────────────── #

def traverse_from(db, anchor_uri: str, max_depth: int = 2) -> list[dict]:
    """
    Traverse graph_nodes from anchor_uri using $graphLookup.

    connectFromField = "connections.object"  (array of URIs this node links to)
    connectToField   = "uri"                 (the URI field on each node doc)

    Returns the anchor node + all reachable nodes within max_depth hops,
    each decorated with a "hop" field indicating distance from anchor.
    """
    pipeline = [
        {"$match": {"uri": anchor_uri}},
        {"$graphLookup": {
            "from":             NODES_COLL,
            "startWith":        "$connections.object",
            "connectFromField": "connections.object",
            "connectToField":   "uri",
            "as":               "connected",
            "maxDepth":         max_depth,
            "depthField":       "hop",
        }},
        {"$project": {
            "_id": 0, "embedding": 0,
            "connected.embedding": 0,
        }},
    ]
    results = list(db[NODES_COLL].aggregate(pipeline))
    if not results:
        return []

    root = results[0]
    root["hop"] = 0
    all_nodes = [root] + root.pop("connected", [])
    return all_nodes


# ── Semantic search via $vectorSearch ────────────────────────────────── #

def semantic_search(db, query_embedding: list[float], k: int = 5,
                    graph_id: Optional[str] = None) -> list[dict]:
    """
    Find the k most semantically relevant nodes using Atlas Vector Search.
    Returns nodes with an added "score" field (cosine similarity).
    """
    vs_stage: dict = {
        "$vectorSearch": {
            "index":         VECTOR_INDEX,
            "path":          "embedding",
            "queryVector":   query_embedding,
            "numCandidates": k * 10,
            "limit":         k,
        }
    }
    if graph_id:
        vs_stage["$vectorSearch"]["filter"] = {"graphId": graph_id}

    pipeline = [
        vs_stage,
        {"$project": {
            "_id": 0, "embedding": 0,
            "score": {"$meta": "vectorSearchScore"},
        }},
    ]
    return list(db[NODES_COLL].aggregate(pipeline))


# ── Context builder ───────────────────────────────────────────────────── #

def _shorten(uri: str) -> str:
    """Convert full URI to a readable short form."""
    return uri.replace(MFG_NS, "mfg:").split("/")[-1].split("#")[-1]


def _format_node(node: dict, prefix: str = "") -> str:
    lines: list[str] = []
    label    = node.get("label") or _shorten(node.get("uri", ""))
    uri_short = _shorten(node.get("uri", ""))
    hop      = node.get("hop")
    hop_tag  = f"  [hop {hop}]" if hop is not None and hop > 0 else ""
    score    = node.get("score")
    score_tag = f"  [similarity {score:.3f}]" if score is not None else ""

    lines.append(f"{prefix}Node: {uri_short} — {label}{hop_tag}{score_tag}")

    types = [_shorten(t) for t in (node.get("types") or [])
             if t not in _GRAPHLOOKUP_SKIP_PREDICATES]
    if types:
        lines.append(f"{prefix}  Type: {', '.join(types)}")

    for k, v in (node.get("properties") or {}).items():
        pred = _shorten(k)
        lines.append(f"{prefix}  {pred}: {v}")

    for conn in (node.get("connections") or []):
        pred   = _shorten(conn["predicate"])
        target = _shorten(conn["object"])
        lines.append(f"{prefix}  → {pred}: {target}")

    return "\n".join(lines)


def build_context_string(graph_nodes: list[dict], semantic_nodes: list[dict],
                         question: str) -> str:
    """Assemble the full context string to pass to the LLM."""
    sections: list[str] = []

    if graph_nodes:
        sections.append("=== GRAPH TRAVERSAL CONTEXT ($graphLookup) ===")
        sections.append(f"Traversal root: {_shorten(graph_nodes[0].get('uri', ''))}")
        sections.append(f"Nodes reachable: {len(graph_nodes)}")
        sections.append("")
        for node in sorted(graph_nodes, key=lambda n: (n.get("hop") or 0)):
            sections.append(_format_node(node))
            sections.append("")

    if semantic_nodes:
        sections.append("=== SEMANTIC MATCHES ($vectorSearch on VoyageAI embeddings) ===")
        for node in semantic_nodes:
            sections.append(_format_node(node))
            sections.append("")

    sections.append(f"=== QUESTION ===\n{question}")
    return "\n".join(sections)


RERANK_MODEL = os.environ.get("VOYAGE_RERANK_MODEL", "rerank-2")
RERANK_CANDIDATES = 10   # candidates pulled from $vectorSearch before reranking
RERANK_TOP_K = 5         # kept after reranking


def rerank_nodes(
    query: str,
    nodes: list[dict],
    voyage_client,
    top_k: int = RERANK_TOP_K,
) -> "tuple[list[dict], int]":
    """
    Re-score a candidate list using Voyage AI's cross-encoder reranker.
    Returns (reranked_nodes, rerank_ms).
    Each node gets a 'rerank_score' field added.
    Falls back gracefully to the original list if reranking fails.
    """
    if not nodes or voyage_client is None:
        return nodes, 0

    docs = []
    for n in nodes:
        label = n.get("label") or n.get("uri", "")
        types = ", ".join(
            t.split("/")[-1].split("#")[-1]
            for t in (n.get("types") or [])
            if t not in _GRAPHLOOKUP_SKIP_PREDICATES
        )
        props = "; ".join(
            f"{k.split('/')[-1]}: {v}"
            for k, v in list((n.get("properties") or {}).items())[:4]
        )
        docs.append(f"{label}. Type: {types}. {props}".strip(". "))

    t0 = time.perf_counter()
    try:
        result = voyage_client.rerank(
            query=query,
            documents=docs,
            model=RERANK_MODEL,
            top_k=top_k,
        )
        elapsed = round((time.perf_counter() - t0) * 1000)
        reranked = []
        for item in result.results:
            node = dict(nodes[item.index])
            node["rerank_score"] = round(item.relevance_score, 4)
            reranked.append(node)
        return reranked, elapsed
    except Exception as e:
        logger.warning("VoyageAI rerank failed, using original order: %s", e)
        return nodes[:top_k], 0


# ── Main GraphRAG entry point ─────────────────────────────────────────── #

def run_graphrag(
    db,
    question: str,
    voyage_client,
    anthropic_client,
    start_uri: Optional[str] = None,
    max_depth: int = 2,
    semantic_k: int = RERANK_CANDIDATES,
    graph_id: Optional[str] = None,
    llm_model: str = os.environ.get("ANTHROPIC_MODEL", "claude-3-5-sonnet-20241022"),
) -> dict:
    """
    Full GraphRAG pipeline:
      1. Embed question with VoyageAI (two-level cache: exact + Jaccard fuzzy)
      2. $vectorSearch -> top-N semantic candidates
      3. Voyage AI rerank -> top-K by cross-encoder relevance score
      4. $graphLookup from anchor -> connected subgraph
      5. Build context string
      6. Claude API -> grounded answer

    Returns a dict with answer, graph_nodes, semantic_nodes, timings, cache_info.
    """
    timings: dict = {}
    cache_info: dict = {"hit": False, "type": "miss"}
    from embed import embed_query_cached

    # Step 1: embed (cached)
    t0 = time.perf_counter()
    try:
        q_embedding, cache_info = embed_query_cached(question, client=voyage_client)
        timings["embed_ms"] = 0 if cache_info["hit"] else round((time.perf_counter() - t0) * 1000)
        embed_ok = True
    except Exception as e:
        logger.warning("VoyageAI embed failed: %s", e)
        q_embedding = None
        embed_ok = False
        timings["embed_ms"] = 0

    # Step 2: $vectorSearch -- pull candidates
    candidate_nodes: list[dict] = []
    if embed_ok and q_embedding:
        t0 = time.perf_counter()
        try:
            candidate_nodes = semantic_search(db, q_embedding, k=RERANK_CANDIDATES,
                                              graph_id=graph_id)
            timings["vector_search_ms"] = round((time.perf_counter() - t0) * 1000)
        except Exception as e:
            logger.warning("$vectorSearch failed (index may still be building): %s", e)
            timings["vector_search_ms"] = 0
            timings["vector_search_note"] = str(e)

    # Step 3: Voyage AI rerank
    semantic_nodes: list[dict] = candidate_nodes
    reranked = False
    if candidate_nodes and voyage_client is not None:
        reranked_nodes, rerank_ms = rerank_nodes(
            query=question,
            nodes=candidate_nodes,
            voyage_client=voyage_client,
            top_k=RERANK_TOP_K,
        )
        if rerank_ms > 0:
            semantic_nodes = reranked_nodes
            timings["rerank_ms"] = rerank_ms
            reranked = True

    # Determine anchor URI for graph traversal
    anchor_uri = start_uri
    if not anchor_uri and semantic_nodes:
        anchor_uri = semantic_nodes[0].get("uri")

    # Step 4: $graphLookup -- structural expansion
    graph_nodes: list[dict] = []
    if anchor_uri:
        t0 = time.perf_counter()
        graph_nodes = traverse_from(db, anchor_uri, max_depth=max_depth)
        timings["graph_lookup_ms"] = round((time.perf_counter() - t0) * 1000)

    # Step 5: Build context string
    context = build_context_string(graph_nodes, semantic_nodes, question)

    # Step 6: LLM call
    answer = ""
    if anthropic_client:
        t0 = time.perf_counter()
        try:
            msg = anthropic_client.messages.create(
                model=llm_model,
                max_tokens=1024,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": context}],
            )
            answer = msg.content[0].text
            timings["llm_ms"] = round((time.perf_counter() - t0) * 1000)
        except Exception as e:
            answer = f"[LLM error: {e}]"
            timings["llm_ms"] = 0
    else:
        answer = "[ANTHROPIC_API_KEY not configured -- set it in .env to enable AI answers]"

    return {
        "answer":         answer,
        "graph_nodes":    graph_nodes,
        "semantic_nodes": semantic_nodes,
        "anchor_uri":     anchor_uri,
        "context":        context,
        "timings":        timings,
        "embed_ok":       embed_ok,
        "cache_info":     cache_info,
        "reranked":       reranked,
    }


# ── Streaming GraphRAG entry point ────────────────────────────────────── #

def run_graphrag_stream(
    db,
    question: str,
    voyage_client,
    anthropic_client,
    start_uri: Optional[str] = None,
    max_depth: int = 2,
    semantic_k: int = 5,
    graph_id: Optional[str] = None,
    llm_model: str = os.environ.get("ANTHROPIC_MODEL", "claude-3-5-sonnet-20241022"),
):
    """
    Streaming variant of run_graphrag.
    Yields newline-delimited JSON strings (SSE data payloads).

    Event types:
      {"type": "progress", "step": "embed"|"vector"|"graph"|"llm", "detail": "..."}
      {"type": "meta",     "anchor_uri": ..., "graph_node_count": ..., "semantic_node_count": ...,
                           "cytoscape": ..., "semantic_nodes": ..., "timings": ..., "embed_ok": ...}
      {"type": "token",    "text": "..."}   — one per streamed token
      {"type": "done",     "answer": "..."}
      {"type": "error",    "message": "..."}
    """
    import json as _json
    from embed import embed_query_cached

    def ev(obj):
        return _json.dumps(obj, default=str)

    timings: dict = {}
    cache_info: dict = {"hit": False, "type": "miss"}
    embed_ok = False

    # Step 1: embed (cached)
    t0 = time.perf_counter()
    try:
        q_embedding, cache_info = embed_query_cached(question, client=voyage_client)
        timings["embed_ms"] = 0 if cache_info["hit"] else round((time.perf_counter() - t0) * 1000)
        embed_ok = True
        if cache_info["hit"]:
            detail = f"Cache hit ({cache_info['type']})"
            if cache_info.get("matched_query"):
                detail += f" — matched \"{cache_info['matched_query']}\""
            yield ev({"type": "progress", "step": "embed", "detail": detail, "cache_info": cache_info})
        else:
            yield ev({"type": "progress", "step": "embed",
                      "detail": f"Embedded in {timings['embed_ms']}ms (voyage-3)"})
    except Exception as e:
        q_embedding = None
        timings["embed_ms"] = 0
        yield ev({"type": "progress", "step": "embed", "detail": f"Embed failed: {e}"})

    # Step 2: $vectorSearch
    candidate_nodes: list[dict] = []
    yield ev({"type": "progress", "step": "vector", "detail": "Running $vectorSearch..."})
    if embed_ok and q_embedding:
        t0 = time.perf_counter()
        try:
            candidate_nodes = semantic_search(db, q_embedding, k=RERANK_CANDIDATES, graph_id=graph_id)
            timings["vector_search_ms"] = round((time.perf_counter() - t0) * 1000)
            yield ev({"type": "progress", "step": "vector",
                      "detail": f"{len(candidate_nodes)} candidates in {timings['vector_search_ms']}ms"})
        except Exception as e:
            timings["vector_search_ms"] = 0
            yield ev({"type": "progress", "step": "vector", "detail": f"$vectorSearch failed: {e}"})

    # Step 3: Voyage AI rerank
    semantic_nodes: list[dict] = candidate_nodes
    reranked = False
    if candidate_nodes and voyage_client is not None:
        yield ev({"type": "progress", "step": "rerank", "detail": "Reranking with Voyage AI rerank-2..."})
        reranked_nodes, rerank_ms = rerank_nodes(
            query=question,
            nodes=candidate_nodes,
            voyage_client=voyage_client,
            top_k=RERANK_TOP_K,
        )
        if rerank_ms > 0:
            semantic_nodes = reranked_nodes
            timings["rerank_ms"] = rerank_ms
            reranked = True
            yield ev({"type": "progress", "step": "rerank",
                      "detail": f"Reranked to top {len(semantic_nodes)} in {rerank_ms}ms"})

    anchor_uri = start_uri or (semantic_nodes[0].get("uri") if semantic_nodes else None)

    # Step 4: $graphLookup
    graph_nodes: list[dict] = []
    yield ev({"type": "progress", "step": "graph", "detail": "Running $graphLookup traversal..."})
    if anchor_uri:
        t0 = time.perf_counter()
        graph_nodes = traverse_from(db, anchor_uri, max_depth=max_depth)
        timings["graph_lookup_ms"] = round((time.perf_counter() - t0) * 1000)
        yield ev({"type": "progress", "step": "graph",
                  "detail": f"{len(graph_nodes)} nodes in {timings['graph_lookup_ms']}ms"})

    # Step 5: build context
    context = build_context_string(graph_nodes, semantic_nodes, question)

    # Emit graph metadata so the UI can render the Cytoscape graph before LLM finishes
    all_nodes = graph_nodes + [
        n for n in semantic_nodes if n.get("uri") not in {x.get("uri") for x in graph_nodes}
    ]
    yield ev({
        "type": "meta",
        "anchor_uri":          anchor_uri,
        "graph_node_count":    len(graph_nodes),
        "semantic_node_count": len(semantic_nodes),
        "cytoscape":           to_cytoscape(all_nodes),
        "semantic_nodes":      semantic_nodes,
        "timings":             timings,
        "embed_ok":            embed_ok,
        "cache_info":          cache_info,
        "reranked":            reranked,
        "context_preview":     context[:1500],
    })

    # Step 6: stream LLM tokens
    if not anthropic_client:
        yield ev({"type": "done", "answer": "[ANTHROPIC_API_KEY not configured]", "timings": timings})
        return

    yield ev({"type": "progress", "step": "llm", "detail": "Claude is reasoning..."})
    t0 = time.perf_counter()
    answer_parts = []
    try:
        with anthropic_client.messages.stream(
            model=llm_model,
            max_tokens=1024,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": context}],
        ) as stream:
            for text in stream.text_stream:
                answer_parts.append(text)
                yield ev({"type": "token", "text": text})
        timings["llm_ms"] = round((time.perf_counter() - t0) * 1000)
    except Exception as e:
        yield ev({"type": "error", "message": str(e)})
        return

    answer = "".join(answer_parts)
    timings["llm_ms"] = round((time.perf_counter() - t0) * 1000)
    yield ev({"type": "done", "answer": answer, "timings": timings})


# ── Cytoscape.js graph data builder ──────────────────────────────────── #

def to_cytoscape(graph_nodes: list[dict]) -> dict:
    """
    Convert graph_nodes (from traverse_from) into Cytoscape.js elements format.
    """
    nodes: list[dict] = []
    edges: list[dict] = []
    seen_nodes: set[str] = set()
    seen_edges: set[tuple] = set()

    type_colors = {
        "StructuralPart":      "#4a90d9",
        "Assembly":            "#28a745",
        "NonConformance":      "#dc3545",
        "Operation":           "#fd7e14",
        "Plant":               "#6c757d",
        "FlightCriticalPart":  "#ff0055",
        "SafetyCriticalAssembly": "#ff0055",
        "SHACLViolation":      "#9b59b6",
    }

    def node_color(n: dict) -> str:
        for t in (n.get("types") or []):
            local = t.split("/")[-1].split("#")[-1]
            if local in type_colors:
                return type_colors[local]
        return "#aaa"

    # Pass 1: collect all node URIs that are present in this traversal result
    for node in graph_nodes:
        uri = node.get("uri", "")
        if uri:
            seen_nodes.add(uri)

    # Pass 2: build Cytoscape elements — only emit edges whose target is present
    for node in graph_nodes:
        uri = node.get("uri", "")
        if not uri:
            continue

        label = node.get("label") or _shorten(uri)
        hop   = node.get("hop", 0)
        score = node.get("score")

        nodes.append({"data": {
            "id":       uri,
            "label":    label[:55],
            "uri":      uri,
            "short":    _shorten(uri),
            "hop":      hop,
            "score":    round(score, 3) if score else None,
            "color":    node_color(node),
            "types":    [_shorten(t) for t in (node.get("types") or [])],
            "properties": node.get("properties") or {},
        }})

        for conn in (node.get("connections") or []):
            src  = uri
            tgt  = conn["object"]
            # Skip edges whose target node is not in this traversal result
            if tgt not in seen_nodes:
                continue
            pred = _shorten(conn["predicate"])
            key  = (src, tgt, pred)
            if key in seen_edges:
                continue
            seen_edges.add(key)
            edges.append({"data": {
                "id":     f"{_shorten(src)}__{pred}__{_shorten(tgt)}",
                "source": src,
                "target": tgt,
                "label":  pred,
            }})

    return {"nodes": nodes, "edges": edges}
