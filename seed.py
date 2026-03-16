#!/usr/bin/env python
"""
KGStudio × MongoDB POC — Data Seeder
====================================
Seeds two MongoDB collections:

  graph_triples   — RDF triple store (KGStudio interop layer)
  graph_nodes     — Document-graph materialisation (MongoDB native + GraphRAG)

Seeding flow:
  1. Insert manufacturing knowledge graph triples (AeroCorp, MotoGroup, AutoForce)
  2. Materialise graph_nodes from graph_triples via aggregation pipeline
  3. Generate VoyageAI embeddings for each node (for Atlas Vector Search)
  4. Update graph_nodes with embeddings
  5. Create Atlas Vector Search index on graph_nodes.embedding
  6. Write sample KGS write-back fixture file

Usage:
    python seed.py
    python seed.py --drop        # drop collections before re-seeding
    python seed.py --no-embed    # skip VoyageAI (triple store only)
    python seed.py --if-empty    # only seed when DB has no graphs (used by start.sh)
"""

import os
import sys
import argparse
from datetime import datetime, timezone
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

import pymongo
from pymongo import UpdateOne
from rdflib.namespace import RDF, RDFS, OWL, XSD

from adapter import TRIPLES_COLL, NODES_COLL, MFG_NS, ensure_indexes

ROOT          = Path(__file__).parent
SAMPLE_GRAPHS = ROOT / "sample_graphs"


# ── DB helper ─────────────────────────────────────────────────────────── #

def get_db():
    uri     = os.environ.get("MONGODB_URI", "").strip()
    db_name = os.environ.get("MONGODB_DATABASE", "meridian_poc").strip()
    if not uri:
        print("ERROR: MONGODB_URI not set. Configure .env or export MONGODB_URI=...")
        sys.exit(1)
    client = pymongo.MongoClient(uri, socketTimeoutMS=30000)
    return client[db_name]


# ── Triple factory ────────────────────────────────────────────────────── #

def _now():
    return datetime.now(timezone.utc)

def _uri(local: str) -> str:
    return f"{MFG_NS}{local}" if not local.startswith("http") else local

def _t(gid, tid, s, p, o, o_type="uri", o_datatype=None, o_lang=None,
       source="TeamCenter", kgs_inferred=False, confidence=1.0):
    now = _now()
    doc = {
        "graphId": gid, "tenant_id": tid,
        "s": _uri(s), "p": _uri(p) if not p.startswith("http") else p,
        "o": _uri(o) if o_type == "uri" and not o.startswith("http") else o,
        "o_type": o_type, "source": source,
        "kgs_inferred": kgs_inferred, "confidence": confidence,
        "created_at": now, "updated_at": now,
    }
    if o_datatype:
        doc["o_datatype"] = o_datatype
    if o_lang:
        doc["o_lang"] = o_lang
    return doc

def _type(gid, tid, s, cls, **kw):
    return _t(gid, tid, s, str(RDF.type), cls, **kw)

def _label(gid, tid, s, text, **kw):
    return _t(gid, tid, s, str(RDFS.label), text,
              o_type="literal", o_datatype=str(XSD.string), **kw)

def _str(gid, tid, s, p, v, **kw):
    return _t(gid, tid, s, p, v, o_type="literal", o_datatype=str(XSD.string), **kw)

def _float(gid, tid, s, p, v, **kw):
    return _t(gid, tid, s, p, str(v), o_type="literal", o_datatype=str(XSD.float), **kw)

def _int(gid, tid, s, p, v, **kw):
    return _t(gid, tid, s, p, str(v), o_type="literal", o_datatype=str(XSD.integer), **kw)

def _bool(gid, tid, s, p, v, **kw):
    return _t(gid, tid, s, p, str(v).lower(), o_type="literal", o_datatype=str(XSD.boolean), **kw)


# ── Graph 1: AeroCorp A900X Wing Spar BOM ───────────────────────────────── #

def aerocorp_triples():
    G, T = "aerocorp-a900x-bom", "aerocorp"
    a = []

    # Ontology
    for cls in ["StructuralPart", "Assembly", "NonConformance", "Operation",
                "Plant", "FlightCriticalPart", "SafetyCriticalAssembly"]:
        a.append(_type(G, T, cls, str(OWL.Class)))
    a.append(_t(G, T, "FlightCriticalPart", str(RDFS.subClassOf), "StructuralPart"))
    a.append(_t(G, T, "SafetyCriticalAssembly", str(RDFS.subClassOf), "Assembly"))

    # Parts
    for part, desc, mat in [
        ("NC-DEMO-001", "Wing Spar Station 8 Panel – A900X Forward Wing Box", "Aluminum 7075-T651"),
        ("NC-DEMO-002", "CFRP Composite Skin Panel – 787 Fuselage Section 41", "Carbon Fiber T800"),
        ("NC-DEMO-003", "Forward Wing Box Assembly – A900X Primary Structure", "Mixed"),
    ]:
        a += [
            _type(G, T, part, "StructuralPart"),
            _label(G, T, part, desc),
            _str(G, T, part, "hasMaterial", mat),
            _str(G, T, part, "hasStatus", "released"),
            _str(G, T, part, "hasRevision", "C"),
            _str(G, T, part, "hasFacility", "Northfield"),
        ]

    # BOM hierarchy
    a += [
        _t(G, T, "NC-DEMO-001", "hasParentAssembly", "NC-DEMO-003"),
        _t(G, T, "NC-DEMO-002", "hasParentAssembly", "NC-DEMO-003"),
        _t(G, T, "NC-DEMO-003", "hasBOMChild",       "NC-DEMO-001"),
        _t(G, T, "NC-DEMO-003", "hasBOMChild",       "NC-DEMO-002"),
    ]

    # Operations
    a += [
        _type(G, T, "OP-EVR-001", "Operation"),
        _label(G, T, "OP-EVR-001", "Wing Spar Fastener Hole Drilling"),
        _str(G, T, "OP-EVR-001", "hasStandard", "AeroCorp QMS-5000"),
        _str(G, T, "OP-EVR-001", "hasType", "machining"),
        _t(G, T, "OP-EVR-001", "locatedAt", "PLT-AEROCORP-NF"),
        _t(G, T, "NC-DEMO-001", "producedByOperation", "OP-EVR-001"),

        _type(G, T, "OP-EVR-002", "Operation"),
        _label(G, T, "OP-EVR-002", "Carbon Fiber Composite Layup Cure"),
        _str(G, T, "OP-EVR-002", "hasStandard", "AeroCorp BMS-276"),
        _t(G, T, "NC-DEMO-002", "producedByOperation", "OP-EVR-002"),
    ]

    # Plant
    a += [
        _type(G, T, "PLT-AEROCORP-NF", "Plant"),
        _label(G, T, "PLT-AEROCORP-NF", "AeroCorp Northfield Fabrication"),
        _str(G, T, "PLT-AEROCORP-NF", "hasLocation", "Northfield, WA"),
        _str(G, T, "PLT-AEROCORP-NF", "hasQualityStandard", "AS9100D"),
    ]

    # Non-Conformances
    for nc, title, severity, part, status in [
        ("NC-AEROCORP-2024-001", "Fastener hole diameter exceeds upper tolerance",       "critical", "NC-DEMO-001", "open"),
        ("NC-AEROCORP-2024-002", "Progressive hole oversize from worn carbide drill",    "major",    "NC-DEMO-001", "resolved"),
        ("NC-AEROCORP-2024-003", "CFRP delamination detected by ultrasonic NDT",        "critical", "NC-DEMO-002", "open"),
    ]:
        a += [
            _type(G, T, nc, "NonConformance"),
            _label(G, T, nc, title),
            _str(G, T, nc, "hasSeverity",  severity),
            _str(G, T, nc, "hasStatus",    status),
            _str(G, T, nc, "hasTenant",    "aerocorp"),
            _t(G, T, nc, "affects",        part),
            _t(G, T, nc, "detectedAt",     "PLT-AEROCORP-NF"),
        ]

    # KGS-inferred write-back annotations (simulating what KGStudio would persist)
    source_kw = dict(source="kgs_inference", kgs_inferred=True)
    a += [
        _type(G, T, "NC-DEMO-001", "FlightCriticalPart", **source_kw),
        _float(G, T, "NC-DEMO-001", "inferredRiskScore",  0.87, **source_kw),
        _str(G, T, "NC-DEMO-001", "owlClassification",    "FlightCritical/Structure/Spar", **source_kw),
        _str(G, T, "NC-DEMO-001", "regulatoryScope",      "AERO-REG-25", **source_kw),

        _type(G, T, "NC-DEMO-002", "FlightCriticalPart", **source_kw),
        _float(G, T, "NC-DEMO-002", "inferredRiskScore",  0.91, **source_kw),
        _str(G, T, "NC-DEMO-002", "regulatoryScope",      "AERO-REG-25", **source_kw),

        _type(G, T, "NC-DEMO-003", "SafetyCriticalAssembly", **source_kw),
        _float(G, T, "NC-DEMO-003", "transitiveRiskScore", 0.94, **source_kw),
        _str(G, T, "NC-DEMO-003", "qualityGateStatus",    "HOLD", **source_kw),
        _bool(G, T, "PLT-AEROCORP-NF", "inferredLineStopRequired", True, **source_kw),
        _str(G, T, "PLT-AEROCORP-NF", "qualityGateStatus", "HOLD", **source_kw),
    ]
    return a


# ── Graph 2: MotoGroup Ranger Body-in-White ──────────────────────────────── #

def gm_triples():
    G, T = "motogroup-ranger-bom", "motogroup"
    a = []

    for part, desc, mat in [
        ("NC-DEMO-004", "Ranger B-Pillar Inner Reinforcement – AHSS 980", "AHSS 980 Grade"),
        ("NC-DEMO-005", "Ranger Body Side Outer Panel Assembly",           "BH210 Bake-Hardened Steel"),
    ]:
        a += [
            _type(G, T, part, "StructuralPart"),
            _label(G, T, part, desc),
            _str(G, T, part, "hasMaterial", mat),
            _str(G, T, part, "hasStatus", "released"),
            _str(G, T, part, "hasFacility", "Flint"),
        ]

    a += [
        _t(G, T, "NC-DEMO-004", "hasParentAssembly", "NC-DEMO-005"),
        _t(G, T, "NC-DEMO-005", "hasBOMChild",       "NC-DEMO-004"),
        _type(G, T, "OP-FLT-001", "Operation"),
        _label(G, T, "OP-FLT-001", "B-Pillar Spot Weld"),
        _str(G, T, "OP-FLT-001", "hasStandard", "MotoGroup WPS-023"),
        _t(G, T, "NC-DEMO-004", "producedByOperation", "OP-FLT-001"),
        _type(G, T, "PLT-MOTOGROUP-LW", "Plant"),
        _label(G, T, "PLT-MOTOGROUP-LW", "MotoGroup Lakewood Assembly Complex"),
        _str(G, T, "PLT-MOTOGROUP-LW", "hasLocation", "Flint, MI"),
        _str(G, T, "PLT-MOTOGROUP-LW", "hasQualityStandard", "IATF 16949"),
        _t(G, T, "OP-FLT-001", "locatedAt", "PLT-MOTOGROUP-LW"),
    ]

    for nc, title, severity, part in [
        ("NC-MOTOGROUP-2024-001", "Spot weld nugget diameter below spec – electrode wear",  "critical", "NC-DEMO-004"),
        ("NC-MOTOGROUP-2024-002", "E-coat adhesion failure – phosphating bath contamination","major",    "NC-DEMO-004"),
        ("NC-MOTOGROUP-2024-003", "Door hem flange gap exceeds tolerance",                  "major",    "NC-DEMO-005"),
    ]:
        a += [
            _type(G, T, nc, "NonConformance"),
            _label(G, T, nc, title),
            _str(G, T, nc, "hasSeverity", severity),
            _str(G, T, nc, "hasStatus",   "resolved"),
            _t(G, T, nc, "affects",       part),
            _t(G, T, nc, "detectedAt",    "PLT-MOTOGROUP-LW"),
        ]
    return a


# ── Graph 3: AutoForce T-150 Powertrain ───────────────────────────────────── #

def autoforce_triples():
    G, T = "autoforce-t150-powertrain", "autoforce"
    a = []

    for part, desc, mat in [
        ("NC-DEMO-006", "5.0L Falcon V8 Cylinder Block – T-150 PowerBoost", "Compacted Graphite Iron"),
        ("NC-DEMO-007", "5.0L Falcon V8 Short Block Assembly",               "Mixed"),
    ]:
        a += [
            _type(G, T, part, "StructuralPart"),
            _label(G, T, part, desc),
            _str(G, T, part, "hasMaterial", mat),
            _str(G, T, part, "hasStatus", "released"),
            _str(G, T, part, "hasFacility", "Lakewood"),
        ]

    a += [
        _t(G, T, "NC-DEMO-006", "hasParentAssembly", "NC-DEMO-007"),
        _t(G, T, "NC-DEMO-007", "hasBOMChild",       "NC-DEMO-006"),
        _type(G, T, "OP-DBN-001", "Operation"),
        _label(G, T, "OP-DBN-001", "5.0L Block Cylinder Bore & Hone"),
        _str(G, T, "OP-DBN-001", "hasStandard", "AutoForce ESMC5-FD100-A"),
        _t(G, T, "NC-DEMO-006", "producedByOperation", "OP-DBN-001"),
        _type(G, T, "PLT-AUTOFORCE-LW", "Plant"),
        _label(G, T, "PLT-AUTOFORCE-LW", "AutoForce Lakewood Powertrain"),
        _str(G, T, "PLT-AUTOFORCE-LW", "hasLocation", "Lakewood, MI"),
        _str(G, T, "PLT-AUTOFORCE-LW", "hasQualityStandard", "IATF 16949"),
        _t(G, T, "OP-DBN-001", "locatedAt", "PLT-AUTOFORCE-LW"),
    ]

    for nc, title, severity, part in [
        ("NC-FORD-2024-001", "Cylinder bore out-of-round exceeds ESMC limit",    "critical", "NC-DEMO-006"),
        ("NC-FORD-2024-002", "Main bearing clearance exceeds upper specification","critical", "NC-DEMO-006"),
        ("NC-FORD-2024-003", "M12 crankshaft thread gauge No-Go failure",        "major",    "NC-DEMO-007"),
    ]:
        a += [
            _type(G, T, nc, "NonConformance"),
            _label(G, T, nc, title),
            _str(G, T, nc, "hasSeverity", severity),
            _str(G, T, nc, "hasStatus",   "resolved"),
            _t(G, T, nc, "affects",       part),
            _t(G, T, nc, "detectedAt",    "PLT-AUTOFORCE-LW"),
        ]
    return a


# ── Upsert helper ─────────────────────────────────────────────────────── #

def upsert_triples(db, triples: list) -> tuple[int, int]:
    ops = [
        UpdateOne(
            {"graphId": t["graphId"], "s": t["s"], "p": t["p"], "o": t["o"]},
            {"$set":         {k: v for k, v in t.items() if k != "created_at"},
             "$setOnInsert": {"created_at": t["created_at"]}},
            upsert=True,
        )
        for t in triples
    ]
    if not ops:
        return 0, 0
    r = db[TRIPLES_COLL].bulk_write(ops, ordered=False)
    return r.upserted_count, r.modified_count


# ── Materialise graph_nodes from graph_triples ───────────────────────── #

def materialise_nodes(db) -> int:
    """
    Aggregate graph_triples → one document per subject URI in graph_nodes.

    Each node document contains:
      uri, graphId, tenant_id, label, types[], properties{}, connections[]

    This is the document-graph representation enabling $graphLookup traversal
    and Atlas Vector Search alongside the RDF triple store.
    """
    RDFS_LABEL     = str(RDFS.label)
    RDF_TYPE       = str(RDF.type)
    RDFS_SUBCLASS  = str(RDFS.subClassOf)

    pipeline = [
        # Only include triples where the subject is a real entity (not a class declaration)
        {"$match": {"s": {"$regex": MFG_NS}}},
        {"$group": {
            "_id":      "$s",
            "graphId":  {"$first": "$graphId"},
            "tenant_id":{"$first": "$tenant_id"},
            "labels": {"$addToSet": {
                "$cond": [{"$eq": ["$p", RDFS_LABEL]}, "$o", "$$REMOVE"]
            }},
            "types": {"$addToSet": {
                "$cond": [{"$eq": ["$p", RDF_TYPE]}, "$o", "$$REMOVE"]
            }},
            "props_raw": {"$push": {
                "$cond": [
                    {"$and": [
                        {"$eq":  ["$o_type", "literal"]},
                        {"$ne":  ["$p", RDFS_LABEL]},
                    ]},
                    {"k": "$p", "v": "$o"},
                    "$$REMOVE",
                ]
            }},
            "connections": {"$push": {
                "$cond": [
                    {"$and": [
                        {"$eq": ["$o_type", "uri"]},
                        {"$ne": ["$p", RDF_TYPE]},
                        {"$ne": ["$p", RDFS_SUBCLASS]},
                    ]},
                    {"predicate": "$p", "object": "$o"},
                    "$$REMOVE",
                ]
            }},
        }},
        {"$project": {
            "_id":        "$_id",   # URI as _id — satisfies $merge unique requirement
            "uri":        "$_id",
            "graphId":    1,
            "tenant_id":  1,
            "label":      {"$arrayElemAt": ["$labels", 0]},
            "types":      1,
            "properties": {"$arrayToObject": "$props_raw"},
            "connections":1,
        }},
        {"$merge": {
            "into":           NODES_COLL,
            "on":             "_id",
            "whenMatched":    "replace",
            "whenNotMatched": "insert",
        }},
    ]

    db[TRIPLES_COLL].aggregate(pipeline)

    # Return count of materialised nodes
    return db[NODES_COLL].count_documents({})


# ── VoyageAI embedding pass ───────────────────────────────────────────── #

def embed_nodes(db) -> int:
    """Embed all graph_nodes that don't yet have an embedding."""
    from embed import get_voyage_client, embed_texts, node_to_text, EMBED_DIMENSIONS

    voyage = get_voyage_client()

    # Fetch nodes without embeddings
    nodes = list(db[NODES_COLL].find(
        {"embedding": {"$exists": False}},
        {"_id": 1, "uri": 1, "label": 1, "types": 1, "properties": 1, "connections": 1}
    ))
    if not nodes:
        return 0

    texts = [node_to_text(n) for n in nodes]
    # Drop nodes that still produce empty text (shouldn't happen after fallback, but be safe)
    pairs = [(n, t) for n, t in zip(nodes, texts) if t.strip()]
    if not pairs:
        return 0
    nodes, texts = zip(*pairs)
    nodes, texts = list(nodes), list(texts)
    embeddings = embed_texts(texts, input_type="document", client=voyage)

    ops = [
        UpdateOne(
            {"_id": node["_id"]},
            {"$set": {"embedding": emb, "embedding_model": "voyage-3",
                      "embedded_at": datetime.now(timezone.utc)}},
        )
        for node, emb in zip(nodes, embeddings)
    ]
    if ops:
        db[NODES_COLL].bulk_write(ops, ordered=False)

    return len(ops)


# ── KGS write-back fixture ────────────────────────────────────────────── #

AEROCORP_WRITEBACK_TTL = """\
# ============================================================
# KGS Write-back: Inferred annotations after OWL reasoning
# Source: KGStudio — AeroCorp A900X BOM workspace
# Generated: 2026-03-11T09:00:00Z
# ============================================================

@prefix mfg:  <http://meridian.com/mfg/> .
@prefix rdf:  <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
@prefix owl:  <http://www.w3.org/2002/07/owl#> .
@prefix xsd:  <http://www.w3.org/2001/XMLSchema#> .

# ---- Inferred OWL class memberships ----------------------------------
mfg:NC-DEMO-001
    rdf:type  mfg:FlightCriticalPart ;
    mfg:inferredRiskScore         "0.87"^^xsd:float ;
    mfg:owlClassification         "FlightCritical/Structure/Spar" ;
    mfg:shaclValidationStatus     "PASS" ;
    mfg:regulatoryScope           "AERO-REG-25" .

mfg:NC-DEMO-002
    rdf:type  mfg:FlightCriticalPart ;
    mfg:inferredRiskScore         "0.91"^^xsd:float ;
    mfg:owlClassification         "FlightCritical/Composite/FuselageSkin" ;
    mfg:shaclValidationStatus     "PASS" ;
    mfg:regulatoryScope           "AERO-REG-25" .

# ---- Transitive risk propagation upward through BOM ------------------
mfg:NC-DEMO-003
    rdf:type  mfg:SafetyCriticalAssembly ;
    mfg:inferredMaxNCThreshold    "2"^^xsd:integer ;
    mfg:transitiveRiskScore       "0.94"^^xsd:float ;
    mfg:regulatoryScope           "AERO-REG-25" ;
    mfg:qualityGateStatus         "HOLD" .

# ---- NC cascade propagation ------------------------------------------
mfg:NC-AEROCORP-2024-001
    mfg:transitivelyAffects       mfg:NC-DEMO-003 ;
    mfg:cascadeRisk               "HIGH" ;
    mfg:regulatoryFlag            mfg:FAA_REPORTABLE ;
    mfg:inferredEscalationClass   "S1-Critical" .

mfg:NC-AEROCORP-2024-003
    mfg:transitivelyAffects       mfg:NC-DEMO-003 ;
    mfg:cascadeRisk               "HIGH" ;
    mfg:regulatoryFlag            mfg:FAA_REPORTABLE .

# ---- Plant quality gate ----------------------------------------------
mfg:PLT-AEROCORP-NF
    mfg:shaclValidationStatus     "PASS" ;
    mfg:openCriticalNCCount       "2"^^xsd:integer ;
    mfg:qualityGateStatus         "HOLD" ;
    mfg:inferredLineStopRequired  "true"^^xsd:boolean .
"""


# ── Main ──────────────────────────────────────────────────────────────── #

def main():
    parser = argparse.ArgumentParser(description="KGStudio × MongoDB POC seeder")
    parser.add_argument("--drop",     action="store_true", help="Drop collections first")
    parser.add_argument("--no-embed", action="store_true", help="Skip VoyageAI embedding step")
    parser.add_argument("--if-empty", action="store_true", help="Only seed when DB has no graphs (for one-command startup)")
    args = parser.parse_args()

    db = get_db()
    print(f"[seed] Connected → {db.name}")

    if args.if_empty:
        existing = db[TRIPLES_COLL].count_documents({"graphId": {"$not": {"$regex": "^bench"}}})
        if existing > 0:
            print(f"[seed] Already seeded ({existing} triples). Skipping.")
            return

    if args.drop:
        db[TRIPLES_COLL].drop()
        db[NODES_COLL].drop()
        print(f"[seed] Dropped '{TRIPLES_COLL}' and '{NODES_COLL}'")

    # ── Step 1: graph_triples ──────────────────────────────────────────── #
    ensure_indexes(db)
    print(f"\n[seed] ── Step 1: Seeding graph_triples ──")

    graphs = [
        ("aerocorp-a900x-bom",     "aerocorp", aerocorp_triples()),
        ("motogroup-ranger-bom",    "motogroup",     gm_triples()),
        ("autoforce-t150-powertrain","autoforce",   autoforce_triples()),
    ]
    total_triples = 0
    for graph_id, tenant, triples in graphs:
        ups, mod = upsert_triples(db, triples)
        total_triples += len(triples)
        print(f"  {graph_id:<30} {len(triples):>4} triples  (+{ups} upserted, ~{mod} modified)")
    print(f"  Total: {total_triples} triples")

    # ── Step 2: graph_nodes materialisation ───────────────────────────── #
    print(f"\n[seed] ── Step 2: Materialising graph_nodes ──")
    n_nodes = materialise_nodes(db)
    print(f"  graph_nodes: {n_nodes} documents created/updated")

    # ── Step 3: VoyageAI embeddings ───────────────────────────────────── #
    if not args.no_embed:
        voyage_key = os.environ.get("VOYAGE_API_KEY", "").strip()
        if not voyage_key:
            print(f"\n[seed] ── Step 3: Skipped (VOYAGE_API_KEY not set) ──")
            print("  Set VOYAGE_API_KEY in .env and re-run to enable GraphRAG")
        else:
            print(f"\n[seed] ── Step 3: Generating VoyageAI embeddings ──")
            try:
                n_embedded = embed_nodes(db)
                print(f"  Embedded {n_embedded} nodes via VoyageAI ({os.environ.get('VOYAGE_EMBED_MODEL','voyage-3')})")
            except Exception as e:
                print(f"  ERROR during embedding: {e}")
                print("  Re-run without --no-embed once the key is correct")

        # ── Step 4: Vector Search index ───────────────────────────────── #
        print(f"\n[seed] ── Step 4: Atlas Vector Search index ──")
        from embed import create_vector_index
        result = create_vector_index(db)
        print(f"  Status: {result['status']}")
        print(f"  {result['message']}")
    else:
        print(f"\n[seed] Steps 3+4 skipped (--no-embed)")

    # ── Step 5: Sample RDF fixture ────────────────────────────────────── #
    print(f"\n[seed] ── Step 5: Writing sample KGS write-back fixture ──")
    SAMPLE_GRAPHS.mkdir(exist_ok=True)
    ttl_path = SAMPLE_GRAPHS / "aerocorp_ags_writeback.ttl"
    ttl_path.write_text(AEROCORP_WRITEBACK_TTL)
    print(f"  Wrote {ttl_path}")

    print(f"\n[seed] Done.")
    print(f"  Start the demo:   python demo.py")
    print(f"  Open browser:     http://localhost:5090")


if __name__ == "__main__":
    main()
