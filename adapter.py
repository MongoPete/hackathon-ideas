"""
KGS ↔ MongoDB Adapter
======================
Core triple-store operations mapping KGStudio ↔ MongoDB Atlas.

Three operations:
  export_graph()   — MongoDB → RDF  (load subgraph into KGS on startup)
  import_rdf()     — RDF → MongoDB  (persist KGS write-back durably)
  watch_changes()  — Change stream  (real-time delta sync to KGS)

Triple document schema in `graph_triples`:
  {
    graphId      : str,    # workspace / graph identifier
    tenant_id    : str,    # aerocorp | gm | autoforce
    s            : str,    # subject   (full URI)
    p            : str,    # predicate (full URI)
    o            : str,    # object    (full URI or literal)
    o_type       : str,    # "uri" | "literal"
    o_datatype   : str,    # XSD datatype (optional)
    o_lang       : str,    # language tag (optional)
    source       : str,    # TeamCenter | OpCenter | kgs_inference | manual
    kgs_inferred : bool,   # True when written back by KGS reasoning engine
    confidence   : float,  # 0.0–1.0
    created_at   : datetime,
    updated_at   : datetime,
  }

Compound unique index on (graphId, s, p, o) ensures idempotent upserts.
"""

import os
import time
from datetime import datetime, timezone
from typing import Optional, Callable

from pymongo import UpdateOne
from pymongo.database import Database
from rdflib import Graph, URIRef, Literal, Namespace, BNode
from rdflib.namespace import RDF, RDFS, OWL, XSD

# ── Namespace ─────────────────────────────────────────────────────────── #

MFG_NS   = os.environ.get("MFG_NAMESPACE", "http://meridian.com/mfg/")
MFG      = Namespace(MFG_NS)

TRIPLES_COLL = os.environ.get("GRAPH_TRIPLES_COLLECTION", "graph_triples")
NODES_COLL   = os.environ.get("GRAPH_NODES_COLLECTION",   "graph_nodes")

PREFIX_MAP = {
    "mfg":  MFG_NS,
    "rdf":  str(RDF),
    "rdfs": str(RDFS),
    "owl":  str(OWL),
    "xsd":  str(XSD),
}


# ── Helpers ───────────────────────────────────────────────────────────── #

def _make_rdf_graph() -> Graph:
    g = Graph()
    for prefix, uri in PREFIX_MAP.items():
        g.bind(prefix, uri)
    return g


def _doc_to_triple(doc: dict):
    s = URIRef(doc["s"])
    p = URIRef(doc["p"])
    o_type = doc.get("o_type", "uri")
    if o_type == "uri":
        o = URIRef(doc["o"])
    elif o_type == "literal":
        dt   = doc.get("o_datatype")
        lang = doc.get("o_lang")
        if lang:
            o = Literal(doc["o"], lang=lang)
        elif dt:
            o = Literal(doc["o"], datatype=URIRef(dt))
        else:
            o = Literal(doc["o"])
    else:
        o = Literal(doc["o"])
    return s, p, o


def _triple_to_doc(s, p, o, graph_id: str, tenant_id: str,
                   source: str = "kgs_inference", kgs_inferred: bool = True) -> dict:
    now = datetime.now(timezone.utc)
    doc = {
        "graphId":      graph_id,
        "tenant_id":    tenant_id,
        "s":            str(s),
        "p":            str(p),
        "source":       source,
        "kgs_inferred": kgs_inferred,
        "confidence":   1.0,
        "created_at":   now,
        "updated_at":   now,
    }
    if isinstance(o, URIRef):
        doc["o"]      = str(o)
        doc["o_type"] = "uri"
    elif isinstance(o, Literal):
        doc["o"]      = str(o)
        doc["o_type"] = "literal"
        if o.datatype:
            doc["o_datatype"] = str(o.datatype)
        if o.language:
            doc["o_lang"] = o.language
    else:
        doc["o"]      = str(o)
        doc["o_type"] = "literal"
    return doc


def ensure_indexes(db: Database):
    """Create indexes on graph_triples and the Atlas Vector Search index on graph_nodes. Safe to call repeatedly."""
    coll = db[TRIPLES_COLL]
    coll.create_index(
        [("graphId", 1), ("s", 1), ("p", 1), ("o", 1)],
        unique=True, name="triple_unique", background=True,
    )
    coll.create_index([("graphId", 1), ("tenant_id", 1)], name="graph_tenant",    background=True)
    coll.create_index([("s", 1)],                          name="subject_idx",     background=True)
    coll.create_index([("o", 1), ("o_type", 1)],           name="object_idx",      background=True)
    coll.create_index([("kgs_inferred", 1)],               name="kgs_inferred_idx",background=True)

    # Atlas Vector Search index on graph_nodes.embedding
    # Required for $vectorSearch in GraphRAG and Agent tabs.
    # create_search_index is idempotent — safe to call on every startup.
    nodes_coll = db[NODES_COLL]
    INDEX_NAME = "graph_nodes_vector"
    try:
        existing = {idx["name"] for idx in nodes_coll.list_search_indexes()}
    except Exception:
        existing = set()

    if INDEX_NAME not in existing:
        try:
            nodes_coll.create_search_index({
                "name": INDEX_NAME,
                "type": "vectorSearch",
                "definition": {
                    "fields": [{
                        "type":          "vector",
                        "path":          "embedding",
                        "numDimensions": 1024,
                        "similarity":    "cosine",
                    }]
                },
            })
            print(f"[adapter] Vector search index '{INDEX_NAME}' creation requested — "
                  "Atlas will build it in the background (usually <60s).")
        except Exception as e:
            print(f"[adapter] Warning: could not create vector search index: {e}")


# ── 1. export_graph  MongoDB → RDF ────────────────────────────────────── #

def export_graph(
    db: Database,
    graph_id: str,
    tenant_id: Optional[str] = None,
    fmt: str = "turtle",
    kgs_inferred_only: bool = False,
) -> tuple[str, dict]:
    """
    Export a subgraph from MongoDB as RDF.
    Returns (rdf_string, stats_dict).
    rdf_string is ready to POST to the KGS import endpoint.
    """
    t0 = time.perf_counter()

    query: dict = {"graphId": graph_id}
    if tenant_id:
        query["tenant_id"] = tenant_id
    if kgs_inferred_only:
        query["kgs_inferred"] = True

    g = _make_rdf_graph()
    count = 0
    projection = {"_id": 0, "s": 1, "p": 1, "o": 1, "o_type": 1, "o_datatype": 1, "o_lang": 1}
    for doc in db[TRIPLES_COLL].find(query, projection):
        try:
            g.add(_doc_to_triple(doc))
            count += 1
        except Exception:
            continue

    rdf_str = g.serialize(format=fmt)
    elapsed = round((time.perf_counter() - t0) * 1000, 1)
    return rdf_str, {
        "triple_count":  count,
        "elapsed_ms":    elapsed,
        "graph_id":      graph_id,
        "format":        fmt,
        "rate_per_sec":  round(count / max(elapsed / 1000, 0.001)),
    }


# ── 2. import_rdf  RDF → MongoDB ──────────────────────────────────────── #

def import_rdf(
    db: Database,
    rdf_content: str,
    graph_id: str,
    tenant_id: str,
    fmt: str = "turtle",
    source: str = "kgs_inference",
    kgs_inferred: bool = True,
    batch_size: int = 500,
) -> dict:
    """
    Parse RDF from KGS and persist triples into MongoDB.
    Upserts are idempotent — re-importing the same graph is safe.
    """
    t0 = time.perf_counter()

    g = _make_rdf_graph()
    g.parse(data=rdf_content, format=fmt)

    parsed = len(g)
    upserted = modified = 0
    ops = []

    for s, p, o in g:
        if isinstance(s, BNode) or isinstance(p, BNode):
            continue
        doc = _triple_to_doc(s, p, o, graph_id, tenant_id, source, kgs_inferred)
        ops.append(UpdateOne(
            {"graphId": doc["graphId"], "s": doc["s"], "p": doc["p"], "o": doc["o"]},
            {"$set":         {k: v for k, v in doc.items() if k != "created_at"},
             "$setOnInsert": {"created_at": doc["created_at"]}},
            upsert=True,
        ))
        if len(ops) >= batch_size:
            r = db[TRIPLES_COLL].bulk_write(ops, ordered=False)
            upserted += r.upserted_count
            modified += r.modified_count
            ops = []

    if ops:
        r = db[TRIPLES_COLL].bulk_write(ops, ordered=False)
        upserted += r.upserted_count
        modified += r.modified_count

    elapsed = round((time.perf_counter() - t0) * 1000, 1)
    return {
        "parsed":       parsed,
        "upserted":     upserted,
        "modified":     modified,
        "elapsed_ms":   elapsed,
        "rate_per_sec": round(parsed / max(elapsed / 1000, 0.001)),
        "graph_id":     graph_id,
        "source":       source,
    }


# ── 3. watch_changes  Change stream ───────────────────────────────────── #

def watch_changes(
    db: Database,
    graph_id: Optional[str],
    callback: Callable[[dict], None],
    resume_token: Optional[dict] = None,
):
    """
    Watch graph_triples for inserts/updates, invoke callback for each event.
    Run in a background thread. Persist resume_token between restarts.

    callback receives:
      {
        operation_type : "insert" | "update" | "replace",
        graph_id       : str,
        triple         : {s, p, o, o_type, kgs_inferred, source},
        resume_token   : dict,
      }
    """
    pipeline = [{"$match": {"operationType": {"$in": ["insert", "update", "replace"]}}}]
    if graph_id:
        pipeline.append({"$match": {"fullDocument.graphId": graph_id}})

    opts = {"full_document": "updateLookup"}
    if resume_token:
        opts["resume_after"] = resume_token

    with db[TRIPLES_COLL].watch(pipeline, **opts) as stream:
        for change in stream:
            doc = change.get("fullDocument") or {}
            callback({
                "operation_type": change["operationType"],
                "graph_id":       doc.get("graphId", ""),
                "triple": {
                    "s":            doc.get("s", ""),
                    "p":            doc.get("p", ""),
                    "o":            doc.get("o", ""),
                    "o_type":       doc.get("o_type", "uri"),
                    "kgs_inferred": doc.get("kgs_inferred", False),
                    "source":       doc.get("source", ""),
                },
                "resume_token": stream.resume_token,
            })


# ── Synthetic data generator ───────────────────────────────────────────── #

def generate_synthetic_triples(n: int, graph_id: str = "benchmark-graph",
                                tenant_id: str = "benchmark") -> list[dict]:
    """Generate n realistic BOM triples for benchmarking."""
    now  = datetime.now(timezone.utc)
    docs = []
    part_ids = []
    n_parts  = max(1, n // 5)

    for i in range(n_parts):
        uri = f"{MFG_NS}BENCH-PART-{i:06d}"
        part_ids.append(uri)

        for p, o, ot, extra in [
            (str(RDF.type),           f"{MFG_NS}Part",          "uri",     {}),
            (str(RDFS.label),         f"Benchmark Part {i}",    "literal", {"o_datatype": str(XSD.string)}),
            (f"{MFG_NS}hasStatus",    "released",               "literal", {}),
            (f"{MFG_NS}inferredRiskScore", str(round(0.1 + (i % 9) * 0.1, 1)), "literal",
             {"o_datatype": str(XSD.float), "kgs_inferred": True}),
        ]:
            doc = {"graphId": graph_id, "tenant_id": tenant_id, "s": uri, "p": p,
                   "o": o, "o_type": ot, "source": "benchmark",
                   "kgs_inferred": extra.pop("kgs_inferred", False),
                   "confidence": 1.0, "created_at": now, "updated_at": now}
            doc.update(extra)
            docs.append(doc)

        if i > 0:
            parent = part_ids[max(0, i - (i % 4 + 1))]
            docs.append({"graphId": graph_id, "tenant_id": tenant_id,
                         "s": uri, "p": f"{MFG_NS}hasParentAssembly", "o": parent,
                         "o_type": "uri", "source": "benchmark",
                         "kgs_inferred": False, "confidence": 1.0,
                         "created_at": now, "updated_at": now})

        if len(docs) >= n:
            break

    return docs[:n]
