#!/usr/bin/env python
"""
KGStudio × MongoDB — Unified Demo  (port 5090)
==========================================================
Six-tab UI demonstrating MongoDB Atlas as the enterprise data layer
alongside KGStudio:

  Tab 1 · OVERVIEW    Architecture & positioning
  Tab 2 · PERSISTENCE MongoDB ↔ KGS (export/import/change stream)
  Tab 3 · GRAPH       $graphLookup BOM traversal + Cytoscape.js
  Tab 4 · GRAPHRAG    $vectorSearch + $graphLookup + Claude (the centrepiece)
  Tab 5 · AGENT       Multi-step agent with Anthropic tool use + MongoDB tools
  Tab 6 · SCALE       Parallel load benchmark (for Ben Szekely's data fabric)

Usage:
    python seed.py          # seed data + embeddings first
    python demo.py
    open http://localhost:5090
"""

import os, sys, json, queue, threading, time, concurrent.futures
from datetime import datetime, timezone
from pathlib import Path

try:
    from dotenv import load_dotenv; load_dotenv()
except ImportError:
    pass

import pymongo
from flask import Flask, Response, request, jsonify, render_template_string
from pymongo import InsertOne

from adapter import (
    TRIPLES_COLL, NODES_COLL, MFG_NS, ensure_indexes,
    export_graph, import_rdf, watch_changes,
    generate_synthetic_triples,
)
from graphrag import run_graphrag, run_graphrag_stream, traverse_from, to_cytoscape
from agent import run_agent, run_agent_stream, TOOLS

app   = Flask(__name__)
ROOT  = Path(__file__).parent
SAMPLE_GRAPHS = ROOT / "sample_graphs"

# ── Singletons ─────────────────────────────────────────────────────────── #

_DB = _VOYAGE = _ANTHROPIC = None

def get_db():
    global _DB
    if _DB is not None:
        return _DB
    uri     = os.environ.get("MONGODB_URI", "").strip()
    db_name = os.environ.get("MONGODB_DATABASE", "meridian_poc").strip()
    if not uri:
        return None
    client = pymongo.MongoClient(
        uri,
        socketTimeoutMS=20000,
        connectTimeoutMS=8000,
        serverSelectionTimeoutMS=10000,
        retryReads=True,
        retryWrites=True,
    )
    _DB = client[db_name]
    return _DB


def reset_db():
    """Reset the cached DB singleton so the next call to get_db() reconnects."""
    global _DB
    _DB = None

def get_voyage():
    global _VOYAGE
    if _VOYAGE is not None:
        return _VOYAGE
    key = os.environ.get("VOYAGE_API_KEY", "").strip()
    if not key:
        return None
    try:
        import voyageai
        _VOYAGE = voyageai.Client(api_key=key)
    except Exception:
        pass
    return _VOYAGE

def get_anthropic():
    global _ANTHROPIC
    if _ANTHROPIC is not None:
        return _ANTHROPIC
    key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not key:
        return None
    try:
        import anthropic
        base_url = os.environ.get("ANTHROPIC_BASE_URL", "").strip() or None
        if base_url and "services.ai.azure.com" in base_url:
            # Azure AI Foundry requires AnthropicFoundry client
            _ANTHROPIC = anthropic.AnthropicFoundry(
                api_key=key,
                base_url=base_url,
            )
        else:
            _ANTHROPIC = anthropic.Anthropic(api_key=key, base_url=base_url)
    except Exception:
        pass
    return _ANTHROPIC


# ── Memory layer — silent traversal logging ────────────────────────────── #
# Logs every query + traversal to MongoDB so we can surface "hot paths" later.
# Non-blocking: errors are swallowed so they never affect the demo.

MEMORY_QUERIES_COLL   = "memory_queries"
MEMORY_TRAVERSAL_COLL = "memory_traversal"

def _log_query(db, question: str, anchor_uri: str, graph_node_count: int,
               semantic_node_count: int, elapsed_ms: int):
    """Fire-and-forget: log a query event to MongoDB."""
    try:
        db[MEMORY_QUERIES_COLL].insert_one({
            "question":           question,
            "anchor_uri":         anchor_uri,
            "graph_node_count":   graph_node_count,
            "semantic_node_count": semantic_node_count,
            "elapsed_ms":         elapsed_ms,
            "ts":                 datetime.now(timezone.utc),
        })
    except Exception:
        pass

def _log_traversal(db, graph_nodes: list):
    """Log each edge traversed so we can aggregate 'hot paths'."""
    try:
        ops = []
        for node in graph_nodes:
            src = node.get("uri", "")
            for conn in (node.get("connections") or []):
                tgt  = conn.get("object", "")
                pred = conn.get("predicate", "")
                if not src or not tgt:
                    continue
                ops.append(pymongo.UpdateOne(
                    {"from": src, "to": tgt, "predicate": pred},
                    {"$inc": {"count": 1},
                     "$set": {"last_seen": datetime.now(timezone.utc)}},
                    upsert=True,
                ))
        if ops:
            db[MEMORY_TRAVERSAL_COLL].bulk_write(ops, ordered=False)
    except Exception:
        pass

def _memory_log_async(db, question, anchor_uri, graph_nodes,
                      graph_node_count, semantic_node_count, elapsed_ms):
    """Run both log calls in a daemon thread — never blocks a request."""
    def _run():
        _log_query(db, question, anchor_uri, graph_node_count,
                   semantic_node_count, elapsed_ms)
        _log_traversal(db, graph_nodes)
    threading.Thread(target=_run, daemon=True).start()


@app.route("/api/memory")
def api_memory():
    """
    Returns aggregated memory: hot paths, recent queries, top anchor nodes.
    This is the 'MongoDB remembers' easter egg endpoint.
    """
    db = get_db()
    if db is None:
        return jsonify({"error": "DB not connected"}), 503

    try:
        # Top 10 most traversed edges
        hot_paths = list(db[MEMORY_TRAVERSAL_COLL].find(
            {}, {"_id": 0, "from": 1, "to": 1, "predicate": 1, "count": 1, "last_seen": 1}
        ).sort("count", -1).limit(10))

        # Top anchor nodes (most queried starting points)
        anchor_pipeline = [
            {"$match": {"anchor_uri": {"$ne": None}}},
            {"$group": {"_id": "$anchor_uri", "queries": {"$sum": 1}}},
            {"$sort": {"queries": -1}},
            {"$limit": 8},
        ]
        hot_anchors = list(db[MEMORY_QUERIES_COLL].aggregate(anchor_pipeline))

        # Recent 10 queries
        recent = list(db[MEMORY_QUERIES_COLL].find(
            {}, {"_id": 0, "question": 1, "anchor_uri": 1,
                 "graph_node_count": 1, "elapsed_ms": 1, "ts": 1}
        ).sort("ts", -1).limit(10))

        # Total stats
        total_queries     = db[MEMORY_QUERIES_COLL].count_documents({})
        total_edge_events = db[MEMORY_TRAVERSAL_COLL].count_documents({})

        # Shorten URIs for display
        def short(uri):
            return uri.split("/")[-1] if uri else ""

        for p in hot_paths:
            p["from_short"]  = short(p.get("from", ""))
            p["to_short"]    = short(p.get("to", ""))
            p["pred_short"]  = short(p.get("predicate", ""))
            p["last_seen"]   = p.get("last_seen", "").isoformat() if p.get("last_seen") else ""
        for a in hot_anchors:
            a["label"] = short(a.get("_id", ""))
        for r in recent:
            r["anchor_short"] = short(r.get("anchor_uri", ""))
            r["ts"] = r["ts"].isoformat() if r.get("ts") else ""

        return jsonify({
            "total_queries":     total_queries,
            "total_edge_events": total_edge_events,
            "hot_paths":         hot_paths,
            "hot_anchors":       hot_anchors,
            "recent_queries":    recent,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/memory/reset", methods=["POST"])
def api_memory_reset():
    """Clear memory collections — useful between demo sessions."""
    db = get_db()
    if db is None:
        return jsonify({"error": "DB not connected"}), 503
    try:
        db[MEMORY_QUERIES_COLL].drop()
        db[MEMORY_TRAVERSAL_COLL].drop()
        return jsonify({"ok": True})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

_cs_queue: queue.Queue = queue.Queue(maxsize=300)
_cs_thread = None

def _cs_worker():
    db = get_db()
    if db is None:
        return
    resume_token = None
    while True:
        try:
            def on_event(ev):
                t = ev["triple"]
                payload = {
                    "op":       ev["operation_type"],
                    "graph_id": ev["graph_id"],
                    "s":        t["s"].replace(MFG_NS, "mfg:"),
                    "p":        t["p"].replace(MFG_NS, "mfg:"),
                    "o":        t["o"].replace(MFG_NS, "mfg:") if t["o_type"] == "uri" else t["o"],
                    "ags":      t["kgs_inferred"],
                    "source":   t["source"],
                    "ts":       datetime.now(timezone.utc).isoformat(),
                }
                try:
                    _cs_queue.put_nowait(json.dumps(payload))
                except queue.Full:
                    pass
            watch_changes(db, graph_id=None, callback=on_event, resume_token=resume_token)
        except Exception:
            time.sleep(3)

def start_cs():
    global _cs_thread
    if _cs_thread is None or not _cs_thread.is_alive():
        _cs_thread = threading.Thread(target=_cs_worker, daemon=True)
        _cs_thread.start()


# ── API: Persistence tab ───────────────────────────────────────────────── #

@app.route("/api/graphs")
def api_graphs():
    db = get_db()
    if db is None:
        return jsonify([])
    graphs = db[TRIPLES_COLL].distinct("graphId")
    result = []
    for g in sorted(graphs):
        if str(g).startswith("bench"):
            continue
        count  = db[TRIPLES_COLL].count_documents({"graphId": g})
        tenant = (db[TRIPLES_COLL].find_one({"graphId": g}, {"tenant_id": 1}) or {})
        result.append({"graphId": g, "count": count,
                        "tenant_id": tenant.get("tenant_id", "")})
    return jsonify(result)

@app.route("/api/stats")
def api_stats():
    db = get_db()
    if db is None:
        return jsonify({})
    pipeline = [
        {"$match":  {"graphId": {"$not": {"$regex": "^bench"}}}},
        {"$group":  {"_id": "$graphId",
                     "total":       {"$sum": 1},
                     "ags_count":   {"$sum": {"$cond": ["$kgs_inferred", 1, 0]}}}},
        {"$sort":   {"_id": 1}},
    ]
    try:
        rows = list(db[TRIPLES_COLL].aggregate(pipeline))
        n_nodes = db[NODES_COLL].count_documents({}) if NODES_COLL in db.list_collection_names() else 0
    except pymongo.errors.ServerSelectionTimeoutError:
        reset_db()
        return jsonify({"error": "Atlas connection timeout"}), 503
    return jsonify({
        "graphs": [{"graphId": r["_id"], "total": r["total"],
                    "kgs_inferred": r["ags_count"]} for r in rows],
        "n_nodes":   n_nodes,
        "voyage_ok": get_voyage() is not None,
        "llm_ok":    get_anthropic() is not None,
    })

@app.route("/api/export", methods=["POST"])
def api_export():
    db = get_db()
    if db is None:
        return jsonify({"error": "DB not connected"}), 503
    body     = request.get_json(force=True) or {}
    graph_id = body.get("graph_id", "aerocorp-a900x-bom")
    fmt      = body.get("format", "turtle")
    if fmt not in ("turtle", "nt", "json-ld", "xml"):
        return jsonify({"error": f"Unsupported format: {fmt}"}), 400
    rdf_str, stats = export_graph(db, graph_id, fmt=fmt)
    return jsonify({"rdf": rdf_str, "stats": stats})

@app.route("/api/import", methods=["POST"])
def api_import():
    db = get_db()
    if db is None:
        return jsonify({"error": "DB not connected"}), 503
    body        = request.get_json(force=True) or {}
    rdf_content = body.get("rdf", "").strip()
    if not rdf_content:
        return jsonify({"error": "rdf field required"}), 400
    try:
        result = import_rdf(db, rdf_content,
                            body.get("graph_id", "aerocorp-a900x-bom"),
                            body.get("tenant_id", "aerocorp"),
                            fmt=body.get("format", "turtle"),
                            source=body.get("source", "kgs_inference"),
                            kgs_inferred=True)
    except Exception as e:
        return jsonify({"error": str(e)}), 400
    return jsonify(result)

@app.route("/api/simulate-writeback", methods=["POST"])
def api_simulate_writeback():
    db = get_db()
    if db is None:
        return jsonify({"error": "DB not connected"}), 503
    body      = request.get_json(force=True) or {}
    graph_id  = body.get("graph_id", "aerocorp-a900x-bom")
    tenant_id = body.get("tenant_id", "aerocorp")
    ts        = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    part      = f"{MFG_NS}NC-DEMO-00{(int(ts[-1]) % 3) + 1}"
    ttl = f"""@prefix mfg: <{MFG_NS}> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
<{part}>
    mfg:inferredRiskScore  "{round(0.5 + int(ts[-2]) * 0.05, 2)}"^^xsd:float ;
    mfg:qualityGateStatus  "HOLD" ;
    mfg:agsTimestamp       "{ts}" ."""
    try:
        result = import_rdf(db, ttl, graph_id, tenant_id,
                            fmt="turtle", source="kgs_inference", kgs_inferred=True)
    except Exception as e:
        return jsonify({"error": str(e)}), 400
    return jsonify({**result, "simulated_part": part.replace(MFG_NS, "mfg:")})

@app.route("/api/stream")
def api_stream():
    start_cs()
    def generate():
        while True:
            try:
                msg = _cs_queue.get(timeout=15)
                yield f"data: {msg}\n\n"
            except queue.Empty:
                yield ": heartbeat\n\n"
    return Response(generate(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

@app.route("/api/sample-writeback")
def api_sample_writeback():
    path = SAMPLE_GRAPHS / "aerocorp_ags_writeback.ttl"
    return jsonify({"rdf": path.read_text() if path.exists() else "",
                    "filename": path.name})


# ── API: Graph Explorer tab ────────────────────────────────────────────── #

@app.route("/api/graph/nodes")
def api_graph_nodes():
    """List available nodes for the explorer dropdown."""
    db = get_db()
    if db is None:
        return jsonify([])
    try:
        nodes = list(db[NODES_COLL].find(
            {"label": {"$exists": True, "$ne": None}},
            {"_id": 0, "uri": 1, "label": 1, "graphId": 1, "types": 1},
            limit=100,
        ).sort("graphId", 1))
    except pymongo.errors.ServerSelectionTimeoutError:
        reset_db()
        return jsonify([])
    return jsonify(nodes)

@app.route("/api/graph/traverse", methods=["POST"])
def api_graph_traverse():
    """$graphLookup traversal from a given node URI."""
    db = get_db()
    if db is None:
        return jsonify({"error": "DB not connected"}), 503
    body      = request.get_json(force=True) or {}
    start_uri = body.get("uri", "")
    max_depth = min(int(body.get("max_depth", 2)), 4)
    if not start_uri:
        return jsonify({"error": "uri required"}), 400

    t0    = time.perf_counter()
    nodes = traverse_from(db, start_uri, max_depth=max_depth)
    elapsed = round((time.perf_counter() - t0) * 1000)

    # Silent memory logging — record every traversal for hot-paths analysis
    _memory_log_async(db=db, question="[graph-explorer]", anchor_uri=start_uri,
                      graph_nodes=nodes, graph_node_count=len(nodes),
                      semantic_node_count=0, elapsed_ms=elapsed)

    cyto = to_cytoscape(nodes)
    return jsonify({
        "cytoscape":  cyto,
        "node_count": len(cyto["nodes"]),
        "edge_count": len(cyto["edges"]),
        "elapsed_ms": elapsed,
        "root":       start_uri,
    })


# ── API: GraphRAG tab ──────────────────────────────────────────────────── #

EXAMPLE_QUESTIONS = [
    "What are the safety risks in the AeroCorp A900X wing assembly and which in-house components are affected?",
    "Which parts have open critical non-conformances that could affect flight certification?",
    "What quality gate issues exist in the Northfield plant and what is the downstream BOM impact?",
    "Compare the NC defect profiles across the AeroCorp, MotoGroup, and AutoForce manufacturing graphs.",
    "Which assemblies are at risk of regulatory escalation due to inferred risk scores above 0.7?",
    "Identify all FlightCritical parts connected to an open NC and explain the risk cascade.",
    "What in-house structural components are within 2 hops of a HOLD quality gate?",
]

@app.route("/api/graphrag/examples")
def api_graphrag_examples():
    return jsonify(EXAMPLE_QUESTIONS)

@app.route("/api/graphrag/query", methods=["POST"])
def api_graphrag_query():
    db = get_db()
    if db is None:
        return jsonify({"error": "DB not connected"}), 503
    body      = request.get_json(force=True) or {}
    question  = body.get("question", "").strip()
    start_uri = body.get("start_uri") or None
    max_depth = min(int(body.get("max_depth", 2)), 3)
    if not question:
        return jsonify({"error": "question required"}), 400

    try:
        result = run_graphrag(
            db          = db,
            question    = question,
            voyage_client    = get_voyage(),
            anthropic_client = get_anthropic(),
            start_uri   = start_uri,
            max_depth   = max_depth,
            semantic_k  = 5,
        )
    except pymongo.errors.ServerSelectionTimeoutError:
        reset_db()
        return jsonify({"error": "MongoDB Atlas connection timed out. Please check your network and Atlas cluster status."}), 503
    except Exception as e:
        err_msg = str(e)
        if "credit balance" in err_msg.lower() or "billing" in err_msg.lower() or "too low" in err_msg.lower():
            return jsonify({"error": "Anthropic API credits exhausted. Add credits at console.anthropic.com to enable AI answers. Graph traversal and vector search still work."}), 402
        return jsonify({"error": f"GraphRAG query failed: {err_msg}"}), 500

    # Serialise — convert graph_nodes + semantic_nodes to Cytoscape format
    all_nodes = result["graph_nodes"] + [
        n for n in result["semantic_nodes"]
        if n.get("uri") not in {x.get("uri") for x in result["graph_nodes"]}
    ]
    cyto = to_cytoscape(all_nodes)

    # Silent memory logging
    _memory_log_async(
        db=db, question=question,
        anchor_uri=result.get("anchor_uri", ""),
        graph_nodes=result["graph_nodes"],
        graph_node_count=len(result["graph_nodes"]),
        semantic_node_count=len(result["semantic_nodes"]),
        elapsed_ms=result.get("timings", {}).get("llm_ms", 0),
    )

    return jsonify({
        "answer":         result["answer"],
        "anchor_uri":     result["anchor_uri"],
        "graph_node_count":    len(result["graph_nodes"]),
        "semantic_node_count": len(result["semantic_nodes"]),
        "cytoscape":      cyto,
        "semantic_nodes": result["semantic_nodes"],
        "timings":        result["timings"],
        "embed_ok":       result["embed_ok"],
        "cache_info":     result.get("cache_info", {}),
        "reranked":       result.get("reranked", False),
        "context_preview": result["context"][:1500],
    })


@app.route("/api/graphrag/stream", methods=["POST"])
def api_graphrag_stream():
    """Streaming GraphRAG — emits SSE newline-JSON events as pipeline progresses."""
    db = get_db()
    if db is None:
        return jsonify({"error": "DB not connected"}), 503
    body      = request.get_json(force=True) or {}
    question  = body.get("question", "").strip()
    start_uri = body.get("start_uri") or None
    max_depth = min(int(body.get("max_depth", 2)), 3)
    if not question:
        return jsonify({"error": "question required"}), 400

    def generate():
        try:
            graph_nodes_captured = []
            meta_captured = {}
            t0_route = time.perf_counter()
            for line in run_graphrag_stream(
                db=db, question=question,
                voyage_client=get_voyage(), anthropic_client=get_anthropic(),
                start_uri=start_uri, max_depth=max_depth, semantic_k=5,
            ):
                # Intercept 'done' event to trigger memory logging
                try:
                    ev = json.loads(line)
                    if ev.get("type") == "meta":
                        meta_captured = ev
                    elif ev.get("type") == "done":
                        elapsed = round((time.perf_counter() - t0_route) * 1000)
                        _memory_log_async(
                            db=db,
                            question=question,
                            anchor_uri=meta_captured.get("anchor_uri", ""),
                            graph_nodes=[],  # traversal logged separately via _log_traversal
                            graph_node_count=meta_captured.get("graph_node_count", 0),
                            semantic_node_count=meta_captured.get("semantic_node_count", 0),
                            elapsed_ms=elapsed,
                        )
                except Exception:
                    pass
                yield f"data: {line}\n\n"
        except pymongo.errors.ServerSelectionTimeoutError:
            reset_db()
            yield f'data: {{"type":"error","message":"MongoDB Atlas connection timed out"}}\n\n'
        except Exception as e:
            yield f'data: {{"type":"error","message":{json.dumps(str(e))}}}\n\n'

    return Response(generate(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ── API: Agent tab ────────────────────────────────────────────────────── #

AGENT_EXAMPLES = [
    "What are all open critical non-conformances and which top-level assemblies do they put at risk?",
    "Trace the quality risk from the AeroCorp A900X wing spar NC up through the BOM to the top-level assembly.",
    "Which manufacturing plants have quality gates on HOLD and what PartVault objects caused it?",
    "Compare the NC severity and inferred risk score profiles across the AeroCorp, MotoGroup, and AutoForce manufacturing graphs.",
    "Is the Forward Wing Box safe to release? Traverse all connected NCs, check risk scores, and give a go/no-go recommendation.",
    "Find all structural parts with material Ti-6Al-4V and check if any have quality issues.",
    "Which assemblies would be affected if we had to quarantine the Wing Spar Assembly? Traverse the full impact tree.",
]

@app.route("/api/agent/examples")
def api_agent_examples():
    return jsonify(AGENT_EXAMPLES)

@app.route("/api/agent/tools")
def api_agent_tools():
    """Return tool definitions so the UI can show what the agent has available."""
    return jsonify(TOOLS)

@app.route("/api/agent/query", methods=["POST"])
def api_agent_query():
    db = get_db()
    if db is None:
        return jsonify({"error": "DB not connected"}), 503
    body    = request.get_json(force=True) or {}
    message = body.get("message", "").strip()
    if not message:
        return jsonify({"error": "message required"}), 400

    try:
        result = run_agent(
            db               = db,
            user_message     = message,
            voyage_client    = get_voyage(),
            anthropic_client = get_anthropic(),
        )
    except pymongo.errors.ServerSelectionTimeoutError:
        reset_db()
        return jsonify({"error": "MongoDB Atlas connection timed out. Please check your network and Atlas cluster status."}), 503
    except Exception as e:
        err_msg = str(e)
        if "credit balance" in err_msg.lower() or "billing" in err_msg.lower() or "too low" in err_msg.lower():
            return jsonify({"error": "Anthropic API credits exhausted. Add credits at console.anthropic.com to enable the Agent tab. MongoDB tools (graph traversal, vector search) are fully functional."}), 402
        return jsonify({"error": f"Agent query failed: {err_msg}"}), 500

    # Serialise steps cleanly (trim large result payloads for the UI)
    steps_out = []
    for step in result.get("steps", []):
        r = step.get("result", {})
        # Summarise large node lists
        if "nodes" in r and isinstance(r["nodes"], list) and len(r["nodes"]) > 5:
            r = {**r, "nodes": r["nodes"][:5],
                 "_truncated": f"showing 5 of {len(r['nodes'])}"}
        steps_out.append({
            "tool":   step["tool"],
            "input":  step["input"],
            "result": r,
        })

    return jsonify({
        "answer":     result["answer"],
        "steps":      steps_out,
        "iterations": result["iterations"],
    })


@app.route("/api/agent/stream", methods=["POST"])
def api_agent_stream():
    """Streaming Agent — emits SSE events per tool call and streams final answer tokens."""
    db = get_db()
    if db is None:
        return jsonify({"error": "DB not connected"}), 503
    body    = request.get_json(force=True) or {}
    message = body.get("message", "").strip()
    if not message:
        return jsonify({"error": "message required"}), 400

    def generate():
        try:
            for line in run_agent_stream(
                db=db, user_message=message,
                voyage_client=get_voyage(), anthropic_client=get_anthropic(),
                max_iterations=10,
            ):
                yield f"data: {line}\n\n"
        except pymongo.errors.ServerSelectionTimeoutError:
            reset_db()
            yield f'data: {{"type":"error","message":"MongoDB Atlas connection timed out"}}\n\n'
        except Exception as e:
            yield f'data: {{"type":"error","message":{json.dumps(str(e))}}}\n\n'

    return Response(generate(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.route("/api/warmup", methods=["POST"])
def api_warmup():
    """Fire a minimal LLM call to eliminate cold-start latency before the demo."""
    anthropic_client = get_anthropic()
    if not anthropic_client:
        return jsonify({"ok": False, "reason": "no anthropic client"})
    model = os.environ.get("ANTHROPIC_MODEL", "claude-3-5-sonnet-20241022")
    t0 = time.perf_counter()
    try:
        anthropic_client.messages.create(
            model=model, max_tokens=5,
            messages=[{"role": "user", "content": "hi"}]
        )
        ms = round((time.perf_counter() - t0) * 1000)
        return jsonify({"ok": True, "warm_ms": ms})
    except Exception as e:
        return jsonify({"ok": False, "reason": str(e)})


# ── API: Benchmark tab ─────────────────────────────────────────────────── #

@app.route("/api/benchmark/sequential", methods=["POST"])
def api_bench_sequential():
    db = get_db()
    if db is None:
        return jsonify({"error": "DB not connected"}), 503
    n        = min(int((request.get_json(force=True) or {}).get("n", 5000)), 100_000)
    graph_id = f"bench-seq-{n}"

    triples = generate_synthetic_triples(n, graph_id=graph_id)
    db[TRIPLES_COLL].delete_many({"graphId": graph_id})

    ops = [InsertOne(t) for t in triples]
    t0  = time.perf_counter()
    db[TRIPLES_COLL].bulk_write(ops, ordered=False)
    ins_ms = round((time.perf_counter() - t0) * 1000)

    t0 = time.perf_counter()
    turtle_str, _ = export_graph(db, graph_id, fmt="turtle")
    exp_ms = round((time.perf_counter() - t0) * 1000)

    t0 = time.perf_counter()
    import_rdf(db, turtle_str, graph_id + "-rt", "benchmark",
               fmt="turtle", batch_size=1000)
    imp_ms = round((time.perf_counter() - t0) * 1000)

    db[TRIPLES_COLL].delete_many({"graphId": {"$in": [graph_id, graph_id + "-rt"]}})

    return jsonify({"n": n, "mode": "sequential", "results": {
        "insert": {"ms": ins_ms, "tps": round(n / max(ins_ms / 1000, 0.001))},
        "export": {"ms": exp_ms, "tps": round(n / max(exp_ms / 1000, 0.001))},
        "import": {"ms": imp_ms, "tps": round(n / max(imp_ms / 1000, 0.001))},
    }})

@app.route("/api/benchmark/parallel", methods=["POST"])
def api_bench_parallel():
    """
    Parallel insert across N workers — directly addresses Ben Szekely's
    data fabric parallel loading requirement.
    """
    db      = get_db()
    if db is None:
        return jsonify({"error": "DB not connected"}), 503
    body    = request.get_json(force=True) or {}
    n       = min(int(body.get("n", 10_000)), 200_000)
    workers = min(int(body.get("workers", 4)), 8)

    chunk   = max(n // workers, 1)
    results_per_worker: list[dict] = []

    def insert_chunk(worker_id: int, count: int) -> dict:
        gid     = f"bench-par-w{worker_id}"
        triples = generate_synthetic_triples(count, graph_id=gid, tenant_id="bench")
        db[TRIPLES_COLL].delete_many({"graphId": gid})
        ops = [InsertOne(t) for t in triples]
        t0  = time.perf_counter()
        db[TRIPLES_COLL].bulk_write(ops, ordered=False)
        ms  = round((time.perf_counter() - t0) * 1000)
        db[TRIPLES_COLL].delete_many({"graphId": gid})
        return {"worker": worker_id, "n": count, "ms": ms,
                "tps": round(count / max(ms / 1000, 0.001))}

    t_total = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(insert_chunk, i, chunk) for i in range(workers)]
        results_per_worker = [f.result() for f in concurrent.futures.as_completed(futs)]
    total_ms  = round((time.perf_counter() - t_total) * 1000)
    total_n   = sum(r["n"] for r in results_per_worker)
    agg_tps   = round(total_n / max(total_ms / 1000, 0.001))

    return jsonify({
        "n": total_n, "workers": workers, "mode": "parallel",
        "total_ms": total_ms, "aggregate_tps": agg_tps,
        "per_worker": sorted(results_per_worker, key=lambda x: x["worker"]),
    })


# ── HTML Template ──────────────────────────────────────────────────────── #

HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Manufacturing Knowledge Graph × MongoDB Atlas</title>
<script>try{if(localStorage.getItem('main_theme')==='dark')document.documentElement.setAttribute('data-theme','dark')}catch(e){}</script>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/bootstrap@4.6.2/dist/css/bootstrap.min.css">
<script src="https://cdn.jsdelivr.net/npm/cytoscape@3.28.1/dist/cytoscape.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/dagre@0.8.5/dist/dagre.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/cytoscape-dagre@2.5.0/cytoscape-dagre.js"></script>
<script src="https://cdn.jsdelivr.net/npm/marked@12.0.0/marked.min.js"></script>
<style>
:root{--bg:#f0f3f6;--bg2:#ffffff;--border:#d1d9e0;--text:#1f2933;--text2:#52606d;--text3:#7b8794;--blue:#0969da;--green:#0d7d4d;--yellow:#9c6a00;--purple:#8250df;--orange:#b86c00;--red:#cf222e;--cyan:#0560ae;--pink:#bf3989}
[data-theme="dark"]{--bg:#0d1117;--bg2:#161b22;--border:#30363d;--text:#e6edf3;--text2:#8b949e;--text3:#484f58;--blue:#58a6ff;--green:#3fb950;--yellow:#d29922;--purple:#bc8cff;--orange:#f0883e;--red:#f85149;--cyan:#39c5cf;--pink:#f778ba}
*{box-sizing:border-box}
body{background:var(--bg);color:var(--text);font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Oxygen,Ubuntu,sans-serif;font-size:13px;margin:0;transition:background .2s,color .2s}
.navbar{background:var(--bg2)!important;border-bottom:1px solid var(--border);padding:8px 20px;display:flex;align-items:center}
.nb{color:var(--blue)!important;font-weight:700;letter-spacing:0.3px;font-size:15px}
.nav-tabs{border-bottom:1px solid var(--border)}
.nav-tabs .nav-link{background:none;border:none;color:var(--text2);border-bottom:2px solid transparent;font-size:12px;font-weight:600;padding:10px 16px;text-transform:uppercase;letter-spacing:0.5px;transition:all .15s}
.nav-tabs .nav-link:hover{color:var(--text);background:rgba(9,105,218,0.06)}
.nav-tabs .nav-link.active{color:var(--blue)!important;border-bottom-color:var(--blue)}
.card{background:var(--bg2);border:1px solid var(--border);border-radius:8px}
.card-header{background:rgba(9,105,218,0.06);border-bottom:1px solid var(--border);padding:10px 16px;font-size:11px;color:var(--blue);letter-spacing:0.5px;text-transform:uppercase;font-weight:700}
.output{background:var(--bg);border:1px solid var(--border);border-radius:6px;padding:12px;font-size:11px;overflow-y:auto}
pre{color:var(--text);font-size:11px;margin:0;white-space:pre-wrap;word-break:break-all;font-family:'SF Mono','Fira Code',monospace}
textarea,select,input[type=text],input[type=number]{background:var(--bg)!important;color:var(--text)!important;border:1px solid var(--border)!important;font-size:13px;border-radius:6px;transition:border .15s}
textarea:focus,select:focus,input:focus{border-color:var(--blue)!important;outline:none}
.btn-go{background:var(--blue);color:#fff;font-weight:700;border:none;padding:8px 22px;border-radius:6px;cursor:pointer;font-size:12px;transition:background .15s}
.btn-go:hover{background:#0550ae}
.btn-go:disabled{background:var(--border);color:var(--text3);cursor:default}
.btn-sec{background:transparent;color:var(--text2);border:1px solid var(--border);padding:6px 14px;border-radius:6px;cursor:pointer;font-size:11px;font-weight:600;transition:all .15s}
.btn-sec:hover{border-color:var(--blue);color:var(--blue)}
.stat-box{background:var(--bg);border:1px solid var(--border);border-radius:6px;padding:10px 14px;text-align:center}
.stat-num{font-size:24px;color:var(--green);font-weight:800}
.stat-lbl{font-size:10px;color:var(--text3);text-transform:uppercase;letter-spacing:0.5px}
.spin{display:inline-block;width:13px;height:13px;border:2px solid var(--border);border-top-color:var(--blue);border-radius:50%;animation:spin .8s linear infinite}
@keyframes spin{to{transform:rotate(360deg)}}
.dot{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:4px}
.dot-ok{background:var(--green)}.dot-warn{background:var(--orange)}.dot-err{background:var(--red)}
.badge-nc{background:rgba(207,34,46,.1);color:var(--red);border:1px solid rgba(207,34,46,.3);border-radius:4px;padding:1px 8px;font-size:10px;font-weight:600}
.badge-ags{background:rgba(13,125,77,.1);color:var(--green);border:1px solid rgba(13,125,77,.3);border-radius:4px;padding:1px 8px;font-size:10px;font-weight:600}
.feed-item{padding:6px 12px;border-bottom:1px solid var(--border);font-size:11px}
.feed-ags{background:rgba(13,125,77,.06)}
.tab-content{padding-top:16px}
.field-label{font-size:11px;color:var(--text2);text-transform:uppercase;letter-spacing:0.5px;font-weight:600;margin-bottom:4px}

/* Tour bar — draggable OS-style window */
#tour-bar{display:none;position:fixed;top:70px;right:20px;z-index:9999;width:500px;max-width:calc(100vw - 32px);background:var(--bg2);border:1.5px solid var(--border);border-radius:10px;box-shadow:0 12px 40px rgba(0,0,0,.22);overflow:hidden;min-height:120px;resize:both}
#tour-bar.active{display:block}
/* macOS-style title bar */
#tour-titlebar{background:linear-gradient(180deg,#f3f4f5 0%,#e8eaec 100%);border-bottom:1px solid var(--border);padding:8px 12px;display:flex;align-items:center;gap:8px;cursor:grab;user-select:none}
#tour-titlebar:active{cursor:grabbing}
.tour-tb-dots{display:flex;gap:5px}
.tour-tb-dot{width:12px;height:12px;border-radius:50%;cursor:pointer;flex-shrink:0;transition:opacity .15s}
.tour-tb-dot.red{background:#ff5f57;border:1px solid #e0443e}.tour-tb-dot.red:hover{opacity:.8}
.tour-tb-dot.yellow{background:#febc2e;border:1px solid #d4a012}.tour-tb-dot.yellow:hover{opacity:.8}
.tour-tb-dot.green{background:#28c840;border:1px solid #1caa2d}.tour-tb-dot.green:hover{opacity:.8}
#tour-titlebar .tour-title-text{flex:1;text-align:center;font-size:11px;font-weight:600;color:var(--text2);font-family:-apple-system,sans-serif;margin-right:52px}
/* Body */
#tour-body{padding:14px 16px;overflow-y:auto;max-height:calc(100vh - 140px)}
#tour-bar .tour-top{display:flex;flex-direction:column;gap:8px;margin-bottom:10px}
#tour-bar .tour-header-row{display:flex;align-items:center;justify-content:space-between;gap:8px}
#tour-bar .step-ind{background:var(--blue);color:#fff;font-size:10px;font-weight:700;padding:4px 10px;border-radius:10px;white-space:nowrap;text-transform:uppercase;letter-spacing:.5px}
#tour-bar .tour-narrative{color:var(--text);font-size:13px;line-height:1.6}
#tour-step-nav{display:flex;gap:4px;flex-wrap:wrap;padding:6px 0 2px}
#tour-step-nav .sn{width:24px;height:24px;border-radius:50%;display:flex;align-items:center;justify-content:center;font-size:10px;font-weight:700;cursor:pointer;border:2px solid var(--border);background:transparent;color:var(--text2);transition:all .15s;flex-shrink:0}
#tour-step-nav .sn:hover{border-color:var(--blue);color:var(--text);background:rgba(9,105,218,.08)}
#tour-step-nav .sn.active{background:var(--blue);border-color:var(--blue);color:#fff}
#tour-bar .tour-btns{display:flex;gap:6px;flex-shrink:0}
#tour-bar .tour-btns button{padding:6px 12px;border-radius:6px;font-size:11px;font-weight:600;cursor:pointer;border:1px solid var(--border);transition:all .15s}
.tbtn-prev{background:transparent;color:var(--text2)}.tbtn-prev:hover{border-color:var(--blue);color:var(--text)}
.tbtn-next{background:var(--blue);color:#fff;border-color:var(--blue)!important}.tbtn-next:hover{background:#0550ae}
.tbtn-exit{background:transparent;color:var(--red);border-color:rgba(207,34,46,.3)!important;font-size:10px!important}.tbtn-exit:hover{border-color:var(--red)!important}
#tour-bar .tour-why{margin-top:10px}
#tour-bar .why-toggle{font-size:11px;color:var(--blue);cursor:pointer;text-decoration:underline}
#tour-bar .why-toggle:hover{color:#0550ae}
#tour-bar .why-body{display:none;margin-top:6px;padding:10px 12px;background:rgba(9,105,218,.08);border:1px solid rgba(9,105,218,.25);border-radius:6px;font-size:12px;color:var(--text2);line-height:1.5}
#tour-bar .why-body.open{display:block}
#tour-extra{display:none;margin-top:10px;overflow-x:auto}
#tour-extra.active{display:block}

/* Draggable floating panel (shared by pipeline viewers, hint modals) */
.float-panel{position:fixed;z-index:8888;background:var(--bg2);border:1.5px solid var(--border);border-radius:10px;box-shadow:0 8px 32px rgba(0,0,0,.22);overflow:hidden;min-width:320px;resize:both;display:none}
.float-panel.visible{display:block}
.float-panel-titlebar{background:linear-gradient(180deg,#f3f4f5 0%,#e8eaec 100%);border-bottom:1px solid var(--border);padding:7px 12px;display:flex;align-items:center;gap:8px;cursor:grab;user-select:none}
.float-panel-titlebar:active{cursor:grabbing}
.float-panel-body{padding:12px;overflow:auto;max-height:60vh}
.float-panel-title{flex:1;text-align:center;font-size:11px;font-weight:600;color:var(--text2);font-family:-apple-system,sans-serif}
.fp-dot{width:12px;height:12px;border-radius:50%;cursor:pointer;flex-shrink:0;transition:opacity .15s}
.fp-dot.red{background:#ff5f57;border:1px solid #e0443e}.fp-dot.yellow{background:#febc2e;border:1px solid #d4a012}.fp-dot.green{background:#28c840;border:1px solid #1caa2d}

/* Node hover tooltip */
#nodeTooltip{position:fixed;z-index:9990;background:var(--bg2);border:1.5px solid var(--blue);border-radius:8px;padding:10px 12px;box-shadow:0 4px 20px rgba(0,0,0,.22);font-size:11px;max-width:280px;pointer-events:none;display:none;line-height:1.5;color:var(--text)}

/* Architecture */
.arch-box{background:var(--bg2);border:1px solid var(--border);border-radius:10px;padding:18px;text-align:center}
.arch-title{color:var(--blue);font-weight:700;font-size:14px;margin-bottom:4px}
.arch-sub{color:var(--text3);font-size:11px;margin-bottom:10px}
.arch-tag{display:inline-block;background:rgba(9,105,218,.08);border:1px solid rgba(9,105,218,.25);border-radius:4px;padding:3px 10px;font-size:10px;color:var(--blue);margin:2px;font-weight:600}
.arch-arrow{color:var(--text3);font-size:20px;display:flex;align-items:center;justify-content:center}
.arch-mongo{background:rgba(13,125,77,.06);border-color:rgba(13,125,77,.3)}
.arch-ai{background:rgba(130,80,223,.06);border-color:rgba(130,80,223,.3)}

/* Pipeline viewer (horizontal flow) */
.pipeline-flow{display:flex;align-items:stretch;gap:0;overflow-x:auto;padding:12px 0}
.pipeline-stage{flex-shrink:0;border:1px solid var(--border);border-radius:10px;background:var(--bg);padding:14px 16px;min-width:180px;max-width:300px}
.pipeline-stage.s-match{border-color:rgba(9,105,218,.4)}
.pipeline-stage.s-vector{border-color:rgba(130,80,223,.4)}
.pipeline-stage.s-graph{border-color:rgba(13,125,77,.4)}
.pipeline-stage.s-llm{border-color:rgba(184,108,0,.4)}
.pipeline-stage.s-result{border-color:rgba(13,125,77,.4);background:rgba(13,125,77,.06)}
.ps-header{display:flex;align-items:center;gap:8px;margin-bottom:8px}
.ps-icon{width:28px;height:28px;border-radius:6px;display:flex;align-items:center;justify-content:center;font-size:12px;font-weight:700}
.ps-icon.i-match{background:rgba(9,105,218,.12);color:var(--blue)}
.ps-icon.i-vector{background:rgba(130,80,223,.12);color:var(--purple)}
.ps-icon.i-graph{background:rgba(13,125,77,.12);color:var(--green)}
.ps-icon.i-llm{background:rgba(184,108,0,.12);color:var(--orange)}
.ps-name{font-family:'SF Mono','Fira Code',monospace;font-size:13px;font-weight:700;color:var(--text)}
.ps-desc{font-size:11px;color:var(--text2);line-height:1.5;margin-bottom:8px;padding-bottom:6px;border-bottom:1px solid var(--border)}
.ps-params{font-family:'SF Mono','Fira Code',monospace;font-size:11px;line-height:1.8}
.ps-key{color:var(--purple);white-space:nowrap}
.ps-val{color:var(--green);word-break:break-all}
.ps-annotation{color:var(--text3);font-size:10px;font-style:italic;font-family:-apple-system,sans-serif;margin-left:4px}
.pipeline-arrow{display:flex;align-items:center;justify-content:center;width:36px;flex-shrink:0;color:var(--text3);font-size:18px}
.pipeline-stat-row{display:flex;gap:20px;margin-top:12px;align-items:flex-end}
.pipeline-stat-row .ps-big{font-size:28px;font-weight:800;color:var(--green);line-height:1}
.pipeline-stat-row .ps-biglabel{font-size:10px;color:var(--text3);text-transform:uppercase;letter-spacing:.5px}

/* Document model display */
.doc-shape{border:1px solid var(--border);border-radius:6px;overflow:hidden;font-size:11px;margin-bottom:8px}
.doc-shape-collection{background:rgba(9,105,218,.08);padding:6px 10px;font-weight:700;color:var(--blue);border-bottom:1px solid var(--border);font-family:'SF Mono','Fira Code',monospace;font-size:11px}
.doc-shape-fields{padding:8px 10px}
.doc-shape-field{padding:2px 0;font-family:'SF Mono','Fira Code',monospace;color:var(--text);display:flex;align-items:baseline;gap:8px;font-size:11px}
.doc-shape-field .fname{color:var(--purple);flex-shrink:0}
.doc-shape-field .fval{color:var(--text2);font-size:10px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.doc-shape-nested{margin-left:12px;border-left:2px solid var(--border);padding-left:8px;margin-top:2px}
.doc-key{color:var(--blue)}.doc-str{color:#0560ae}.doc-num{color:var(--green)}.doc-brace{color:var(--text2);font-weight:700}

/* Graph/Cytoscape — larger canvas and clearer contrast for learners */
#cyContainer{width:100%;height:520px;background:var(--bg);border:2px solid var(--border);border-radius:8px}
#grContainer{width:100%;height:420px;background:var(--bg);border:2px solid var(--border);border-radius:8px}
.node-detail{background:var(--bg);border:1px solid var(--border);border-radius:6px;padding:12px;font-size:11px;max-height:280px;overflow-y:auto}
.node-key{color:var(--blue);font-size:10px;text-transform:uppercase;letter-spacing:.3px;font-weight:600}

/* GraphRAG / answer */
.answer-box{background:rgba(13,125,77,.06);border:1px solid rgba(13,125,77,.3);border-radius:8px;padding:16px;font-size:12px;line-height:1.75;color:var(--text);height:480px;overflow-y:auto;scroll-behavior:smooth}
.answer-box h1,.answer-box h2{font-size:14px;font-weight:700;color:var(--text);margin:14px 0 6px;padding-bottom:4px;border-bottom:1px solid var(--border)}
.answer-box h3{font-size:13px;font-weight:700;color:var(--text);margin:10px 0 4px}
.answer-box h4{font-size:12px;font-weight:700;color:var(--blue);margin:8px 0 4px}
.answer-box p{margin:0 0 8px}
.answer-box strong{color:var(--text);font-weight:700}
.answer-box em{color:var(--text2)}
.answer-box ul,.answer-box ol{padding-left:18px;margin:4px 0 8px}
.answer-box li{margin-bottom:3px}
.answer-box table{width:100%;border-collapse:collapse;margin:8px 0;font-size:11px}
.answer-box th{background:rgba(9,105,218,.08);padding:5px 8px;border:1px solid var(--border);font-weight:700;text-align:left;color:var(--blue)}
.answer-box td{padding:4px 8px;border:1px solid var(--border);vertical-align:top}
.answer-box tr:nth-child(even) td{background:rgba(0,0,0,.02)}
.answer-box code{background:rgba(9,105,218,.08);border-radius:3px;padding:1px 5px;font-family:'SF Mono','Fira Code',monospace;font-size:10px;color:var(--blue)}
.answer-box pre{background:var(--bg);border:1px solid var(--border);border-radius:6px;padding:10px 12px;overflow-x:auto;margin:8px 0}
.answer-box pre code{background:none;padding:0;color:var(--text);font-size:11px}
.answer-box hr{border:none;border-top:1px solid var(--border);margin:10px 0}
.answer-box blockquote{border-left:3px solid var(--green);padding:6px 12px;margin:8px 0;background:rgba(13,125,77,.04);color:var(--text2);border-radius:0 4px 4px 0}
/* Typewriter cursor */
.answer-box .tw-cursor{display:inline-block;width:2px;height:1em;background:var(--green);animation:tw-blink .5s step-end infinite;vertical-align:text-bottom;margin-left:1px;border-radius:1px}
@keyframes tw-blink{0%,100%{opacity:1}50%{opacity:0}}
.semantic-card{background:var(--bg);border:1px solid var(--border);border-radius:6px;padding:10px;margin-bottom:6px;font-size:11px;transition:border-color .15s}
.semantic-card:hover{border-color:var(--purple)}
.score-bar{height:4px;background:var(--purple);border-radius:2px;margin-top:4px}

/* Query strip (collapsible pipeline) */
.query-strip{margin-bottom:12px;border:1px solid var(--border);border-radius:6px;overflow:hidden;background:var(--bg2)}
.query-strip-header{font-size:11px;font-weight:600;color:var(--text2);padding:8px 12px;cursor:pointer;display:flex;align-items:center;gap:6px;text-transform:uppercase;letter-spacing:.5px}
.query-strip-header:hover{background:rgba(9,105,218,.06);color:var(--text)}
.query-strip-header .arrow{transition:transform .15s}
.query-strip.open .query-strip-header .arrow{transform:rotate(90deg)}
.query-strip-body{display:none;padding:10px 12px;border-top:1px solid var(--border);font-family:'SF Mono','Fira Code',monospace;font-size:11px;white-space:pre-wrap;color:var(--text2);line-height:1.5;max-height:220px;overflow-y:auto}
.query-strip.open .query-strip-body{display:block}

/* Vector preview */
.vector-preview{margin:12px 0;padding:14px;border-radius:8px;background:rgba(130,80,223,.06);border:1px solid rgba(130,80,223,.25)}
.vp-badge{background:var(--purple);color:#fff;padding:2px 10px;border-radius:4px;font-size:11px;font-weight:700}
.vp-transform{display:flex;align-items:stretch;gap:10px;margin-top:10px}
.vp-input,.vp-output{flex:1;padding:10px 12px;border-radius:6px;background:var(--bg);border:1px solid var(--border)}
.vp-label{display:block;font-size:9px;font-weight:700;text-transform:uppercase;letter-spacing:.8px;color:var(--text3);margin-bottom:6px}
.vp-text{font-size:13px;color:var(--text);font-weight:600;word-break:break-word}
.vp-nums{font-family:monospace;font-size:10px;color:var(--purple);word-break:break-all;line-height:1.5}
.vp-arrow{display:flex;align-items:center;font-size:22px;color:var(--purple);flex-shrink:0;font-weight:700}

/* Semantic flow */
.sf-steps{display:flex;align-items:center;gap:6px;flex-wrap:wrap;margin-top:10px}
.sf-step{flex:1;min-width:80px;text-align:center;padding:8px 4px;border-radius:6px;background:var(--bg);border:1px solid var(--border);transition:border-color .2s,background .2s}
.sf-step.active{border-color:var(--purple);background:rgba(130,80,223,.07);
  animation:sf-box-pulse 1.4s ease-in-out infinite}
.sf-step.done{border-color:var(--green);background:rgba(63,185,80,.04)}
@keyframes sf-box-pulse{
  0%,100%{box-shadow:0 0 0 2px rgba(130,80,223,.12),0 0 12px rgba(130,80,223,.18)}
  50%{box-shadow:0 0 0 3px rgba(130,80,223,.3),0 0 20px rgba(130,80,223,.38)}}
.sf-icon{font-size:18px;margin-bottom:2px}
.sf-label{font-size:10px;font-weight:700;color:var(--text)}
.sf-step.active .sf-label{color:var(--purple);font-weight:800}
.sf-step.done .sf-label{color:var(--green)}
.sf-detail{font-size:9px;color:var(--text3);margin-top:2px;min-height:12px}
.sf-arrow{color:var(--text3);font-size:16px;flex-shrink:0}
.sf-timer{font-size:10px;color:var(--purple);text-align:center;margin:3px 0 6px;
  height:14px;font-family:'SF Mono','Fira Code',monospace;letter-spacing:.02em}

/* Graph Explorer tree view (shared with Story Mode tree) */
.gx-tree-wrap .tree-ul{list-style:none;padding:0;margin:0}
.gx-tree-wrap .tree-ul .tree-ul{padding-left:0;margin-left:22px;border-left:1.5px solid var(--border);position:relative}
.gx-tree-wrap .tree-li{position:relative;padding:0}
.gx-tree-wrap .tree-ul .tree-li::before{content:'';position:absolute;left:-22px;top:16px;width:18px;height:1.5px;background:var(--border)}
.gx-tree-wrap .tree-node{display:flex;align-items:flex-start;gap:8px;padding:5px 8px 5px 0;cursor:pointer;border-radius:6px;transition:background .1s;user-select:none}
.gx-tree-wrap .tree-node:hover{background:var(--bg3)}
.gx-tree-wrap .tree-toggle{width:16px;height:16px;border-radius:3px;border:1px solid var(--border);background:var(--bg3);display:flex;align-items:center;justify-content:center;font-size:9px;flex-shrink:0;margin-top:1px;color:var(--text2)}
.gx-tree-wrap .tree-toggle.open{background:var(--accent2,#0d7d4d);border-color:var(--accent2,#0d7d4d);color:#fff}
.gx-tree-wrap .tree-dot{width:10px;height:10px;border-radius:50%;flex-shrink:0;margin-top:3px;border:1.5px solid rgba(255,255,255,.25)}
.gx-tree-wrap .tree-label{font-size:12px;font-weight:600;color:var(--text);line-height:1.4}
.gx-tree-wrap .tree-types{font-size:10px;color:var(--text3);font-weight:400;margin-left:4px}
.gx-tree-wrap .tree-props{padding:4px 0 4px 26px;display:none}
.gx-tree-wrap .tree-props.open{display:block}
.gx-tree-wrap .tree-prop-row{font-size:11px;font-family:'SF Mono','Fira Code',monospace;padding:1px 0;line-height:1.6}
.gx-tree-wrap .tree-prop-key{color:var(--purple)}
.gx-tree-wrap .tree-prop-val{color:var(--green)}
.gx-tree-wrap .tree-edge-label{display:block;font-size:9px;color:var(--text3);font-family:'SF Mono','Fira Code',monospace;padding:0 0 0 4px;margin-top:2px;opacity:.7}

/* Document comparison */
.tour-doc-compare{display:grid;grid-template-columns:1fr 50px 1fr;gap:12px;align-items:start;padding:12px;background:var(--bg2);border:1px solid var(--border);border-radius:8px;font-size:11px}
.tour-doc-side{padding:12px 14px;border-radius:8px}
.tour-doc-side.relational{background:linear-gradient(135deg,#fef9e6 0%,#f5f0e0 100%);border:1px solid rgba(156,106,0,.35)}
.tour-doc-side.mongodb{background:linear-gradient(135deg,#e8f5ef 0%,#e0f0e8 100%);border:1px solid rgba(13,125,77,.35)}
.tour-doc-side h4{font-size:11px;text-transform:uppercase;margin-bottom:10px;letter-spacing:.5px;font-weight:700}
.tour-doc-side.relational h4{color:var(--yellow)}.tour-doc-side.mongodb h4{color:var(--green)}
.tour-doc-side pre{font-size:11px;line-height:1.6;color:var(--text);white-space:pre-wrap;font-family:'SF Mono','Fira Code',monospace}
.tour-doc-arrow{display:flex;flex-direction:column;align-items:center;justify-content:center;gap:4px;padding:10px 0}
.tour-doc-arrow .arrow-icon{font-size:24px;color:var(--blue)}
.tour-doc-arrow .arrow-label{font-size:10px;color:var(--blue);text-align:center;line-height:1.4;font-style:italic}
.rel-table-label{font-size:10px;font-weight:700;color:var(--yellow);text-transform:uppercase;letter-spacing:.5px;margin:8px 0 4px}
.rel-table-label:first-child{margin-top:0}
.rel-mini-table{width:100%;border-collapse:collapse;margin-bottom:4px}
.rel-mini-table th{padding:4px 8px;font-size:10px;color:var(--text2);text-transform:uppercase;letter-spacing:.3px;border-bottom:1px solid rgba(156,106,0,.3);text-align:left;background:rgba(156,106,0,.08)}
.rel-mini-table td{padding:4px 8px;font-size:11px;color:var(--text);border-bottom:1px solid var(--border);font-family:monospace}
.rel-mini-table .rel-id{color:var(--yellow);font-weight:600}
.rel-join-callout{margin-top:10px;padding:6px 10px;border-radius:4px;background:rgba(156,106,0,.1);border-left:3px solid var(--yellow);font-size:11px;color:var(--yellow);font-weight:600}
.doc-one-read-callout{margin-top:10px;padding:6px 10px;border-radius:4px;background:rgba(13,125,77,.1);border-left:3px solid var(--green);font-size:11px;color:var(--green);font-weight:600}

/* Bench */
.bench-row{display:flex;gap:10px;margin-bottom:8px}
.bench-cell{flex:1;text-align:center;background:var(--bg);border:1px solid var(--border);border-radius:6px;padding:12px}
.bench-val{font-size:22px;color:var(--green);font-weight:800}
.bench-lbl{font-size:10px;color:var(--text3);text-transform:uppercase;letter-spacing:.3px}
.worker-row{display:flex;gap:6px;margin-bottom:4px;font-size:11px}
.worker-cell{background:var(--bg);border:1px solid var(--border);border-radius:4px;padding:5px 8px;flex:1;text-align:center}

/* Info callout boxes */
.info-box{padding:12px 14px;border-radius:8px;font-size:12px;line-height:1.6;margin-bottom:12px}
.info-box.blue{background:rgba(9,105,218,.06);border:1px solid rgba(9,105,218,.25);color:var(--text)}
.info-box.green{background:rgba(13,125,77,.06);border:1px solid rgba(13,125,77,.25);color:var(--text)}
.info-box.purple{background:rgba(130,80,223,.06);border:1px solid rgba(130,80,223,.25);color:var(--text)}
.info-box strong{color:var(--text)}
.info-box .ib-title{font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.5px;margin-bottom:6px}
.info-box.blue .ib-title{color:var(--blue)}.info-box.green .ib-title{color:var(--green)}.info-box.purple .ib-title{color:var(--purple)}

/* Positioning cards */
.pos-card{background:var(--bg);border:1px solid var(--border);border-radius:8px;padding:14px;height:100%}
.pos-card-title{color:var(--blue);font-weight:700;font-size:12px;margin-bottom:6px}
.pos-card p{color:var(--text2);font-size:12px;line-height:1.6;margin:0}

/* Tool cards */
.tool-card{border:1px solid var(--border);border-radius:8px;padding:10px 12px;margin-bottom:6px;background:var(--bg);transition:border-color .15s}
.tool-card:hover{border-color:var(--blue)}
.tool-card .tc-name{font-family:'SF Mono','Fira Code',monospace;font-weight:700;font-size:12px;margin-bottom:3px}
.tool-card .tc-desc{font-size:11px;color:var(--text2);line-height:1.4}
.tool-card .tc-params{font-size:10px;color:var(--text3);margin-top:3px;font-family:'SF Mono','Fira Code',monospace}
</style>
</head>
<body>

<!-- Tour bar — draggable OS window -->
<div id="tour-bar">
  <div id="tour-titlebar">
    <div class="tour-tb-dots">
      <div class="tour-tb-dot red" onclick="tourExit()" title="Close"></div>
      <div class="tour-tb-dot yellow" title="Minimise"></div>
      <div class="tour-tb-dot green" title="Full screen"></div>
    </div>
    <span class="tour-title-text" id="tour-window-title">Guided Tour</span>
  </div>
  <div id="tour-body">
    <div class="tour-top">
      <div class="tour-header-row">
        <span class="step-ind" id="tour-step-ind"></span>
        <div class="tour-btns">
          <button class="tbtn-prev" id="tour-prev" onclick="tourPrev()">&#8592; Prev</button>
          <button class="tbtn-next" id="tour-next" onclick="tourNext()">Next &#8594;</button>
          <button class="tbtn-exit" onclick="tourExit()">&times;</button>
        </div>
      </div>
      <div id="tour-step-nav"></div>
      <div class="tour-narrative" id="tour-narrative"></div>
    </div>
    <div class="tour-why">
      <span class="why-toggle" onclick="this.nextElementSibling.classList.toggle('open')">Why This Matters</span>
      <div class="why-body" id="tour-why-body"></div>
    </div>
    <div id="tour-extra"></div>
  </div>
</div>

<!-- Node hover tooltip -->
<div id="nodeTooltip"></div>

<!-- Floating pipeline panel: Graph Explorer -->
<div class="float-panel" id="gxFloatPanel" style="top:120px;left:60px;width:680px">
  <div class="float-panel-titlebar">
    <div style="display:flex;gap:5px">
      <div class="fp-dot red" onclick="document.getElementById('gxFloatPanel').classList.remove('visible')"></div>
      <div class="fp-dot yellow"></div>
      <div class="fp-dot green"></div>
    </div>
    <span class="float-panel-title">MongoDB Aggregation Pipeline &mdash; $graphLookup Traversal</span>
  </div>
  <div class="float-panel-body">
    <div id="gxFloatExplainer" class="info-box green mb-2" style="font-size:12px">
      <div class="ib-title">How $graphLookup Works (Plain English)</div>
      Think of it like a breadth-first search through your documents. MongoDB starts at your chosen node, looks at every URI in its <code>connections.object</code> array, then finds the documents with matching <code>uri</code> fields. It repeats that for every document it finds, up to <code>maxDepth</code> hops. No recursive stored procedure, no graph engine — just one aggregation stage.<br><br>
      <strong>The pipeline has 3 stages:</strong><br>
      <strong>1. $match</strong> — grab the starting node by URI.<br>
      <strong>2. $graphLookup</strong> — walk the edges. Each hop follows the <code>connections.object</code> → <code>uri</code> link. MongoDB collects all reachable nodes and adds a <code>hop</code> field so you know how far each node is from the root.<br>
      <strong>3. Return</strong> — the root node + its entire reachable subgraph, in one query, in milliseconds.
    </div>
    <div class="pipeline-flow" id="gxFloatPipelineFlow">
      <div class="pipeline-stage s-match">
        <div class="ps-header"><div class="ps-icon i-match">$</div><div class="ps-name">$match</div></div>
        <div class="ps-desc">Find the starting node by URI</div>
        <div class="ps-params">
          <div class="ps-line"><span class="ps-key">uri:</span> <span class="ps-val" id="gxPipeUri2">"&lt;selected node&gt;"</span></div>
        </div>
      </div>
      <div class="pipeline-arrow">&#8594;</div>
      <div class="pipeline-stage s-graph">
        <div class="ps-header"><div class="ps-icon i-graph">G</div><div class="ps-name">$graphLookup</div></div>
        <div class="ps-desc">Recursively traverse connected documents</div>
        <div class="ps-params">
          <div class="ps-line"><span class="ps-key">from:</span> <span class="ps-val">"graph_nodes"</span></div>
          <div class="ps-line"><span class="ps-key">startWith:</span> <span class="ps-val">"$connections.object"</span></div>
          <div class="ps-line"><span class="ps-key">connectFromField:</span> <span class="ps-val">"connections.object"</span></div>
          <div class="ps-line"><span class="ps-key">connectToField:</span> <span class="ps-val">"uri"</span></div>
          <div class="ps-line"><span class="ps-key">maxDepth:</span> <span class="ps-val" id="gxPipeDepth2">2</span></div>
          <div class="ps-line"><span class="ps-key">depthField:</span> <span class="ps-val">"hop"</span></div>
        </div>
      </div>
      <div class="pipeline-arrow">&#8594;</div>
      <div class="pipeline-stage s-result">
        <div class="ps-header"><div class="ps-icon i-graph">R</div><div class="ps-name">Result</div></div>
        <div class="ps-desc">Root + all reachable nodes</div>
        <div class="pipeline-stat-row">
          <div><div class="ps-big" id="gxPipeNodes2">-</div><div class="ps-biglabel">Nodes</div></div>
          <div><div class="ps-big" id="gxPipeEdges2">-</div><div class="ps-biglabel">Edges</div></div>
          <div><div class="ps-big" id="gxPipeMs2">-</div><div class="ps-biglabel">ms</div></div>
        </div>
      </div>
    </div>
  </div>
</div>

<!-- Floating pipeline panel: GraphRAG -->
<div class="float-panel" id="grFloatPanel" style="top:120px;left:80px;width:700px">
  <div class="float-panel-titlebar">
    <div style="display:flex;gap:5px">
      <div class="fp-dot red" onclick="document.getElementById('grFloatPanel').classList.remove('visible')"></div>
      <div class="fp-dot yellow"></div>
      <div class="fp-dot green"></div>
    </div>
    <span class="float-panel-title">MongoDB Aggregation Pipelines &mdash; $vectorSearch + $graphLookup</span>
  </div>
  <div class="float-panel-body">
    <div class="pipeline-flow">
      <div class="pipeline-stage s-vector">
        <div class="ps-header"><div class="ps-icon i-vector">V</div><div class="ps-name">$vectorSearch</div></div>
        <div class="ps-desc">Find semantically similar nodes using VoyageAI embeddings</div>
        <div class="ps-params">
          <div class="ps-line"><span class="ps-key">index:</span> <span class="ps-val">"graph_nodes_vector"</span></div>
          <div class="ps-line"><span class="ps-key">path:</span> <span class="ps-val">"embedding"</span></div>
          <div class="ps-line"><span class="ps-key">queryVector:</span> <span class="ps-val">[embed(question)]</span> <span class="ps-annotation">1024 floats</span></div>
          <div class="ps-line"><span class="ps-key">numCandidates:</span> <span class="ps-val">50</span></div>
          <div class="ps-line"><span class="ps-key">limit:</span> <span class="ps-val">5</span></div>
        </div>
      </div>
      <div class="pipeline-arrow">&#8594;</div>
      <div class="pipeline-stage s-graph">
        <div class="ps-header"><div class="ps-icon i-graph">G</div><div class="ps-name">$graphLookup</div></div>
        <div class="ps-desc">Expand context from the semantic anchor</div>
        <div class="ps-params">
          <div class="ps-line"><span class="ps-key">from:</span> <span class="ps-val">"graph_nodes"</span></div>
          <div class="ps-line"><span class="ps-key">startWith:</span> <span class="ps-val">"$connections.object"</span></div>
          <div class="ps-line"><span class="ps-key">connectToField:</span> <span class="ps-val">"uri"</span></div>
          <div class="ps-line"><span class="ps-key">maxDepth:</span> <span class="ps-val">2</span></div>
        </div>
      </div>
      <div class="pipeline-arrow">&#8594;</div>
      <div class="pipeline-stage s-llm" style="border-color:rgba(240,136,62,.3)">
        <div class="ps-header"><div class="ps-icon i-llm">AI</div><div class="ps-name">Claude Sonnet</div></div>
        <div class="ps-desc">Synthesise grounded answer from graph context</div>
        <div class="ps-params">
          <div class="ps-line"><span class="ps-key">context:</span> <span class="ps-val">graph_nodes + semantic_nodes</span></div>
          <div class="ps-line"><span class="ps-key">system:</span> <span class="ps-val">"manufacturing knowledge assistant"</span></div>
        </div>
      </div>
    </div>
  </div>
</div>

<nav class="navbar">
  <span class="nb" id="eggTrigger" title="..." style="cursor:default">Manufacturing Knowledge Graph &times; MongoDB Atlas</span>
  <div style="font-size:11px;color:var(--text3);margin-left:12px">Hackathon Demo &bull; Persistent Knowledge Graph &bull; $graphLookup &bull; GraphRAG &bull; Multi-Agent</div>
  <div class="ml-auto d-flex align-items-center" style="gap:16px">
    <button class="btn-sec" onclick="tourStart()" style="padding:4px 12px;font-size:10px">Guided Tour</button>
    <a href="/?autoplay=tour" class="btn-sec" style="padding:4px 12px;font-size:10px;text-decoration:none;color:#4fc08d;border-color:rgba(79,192,141,.4)">▶ Autoplay Tour</a>
    <a href="/story" class="btn-sec" style="padding:4px 12px;font-size:10px;text-decoration:none">Story Mode</a>
    <button id="mainThemeToggle" onclick="toggleMainTheme()" title="Toggle dark mode" style="background:transparent;border:1px solid var(--border);border-radius:6px;padding:4px 8px;cursor:pointer;font-size:13px;line-height:1;color:var(--text2);transition:all .15s">🌙</button>
    <span id="dbStatus" style="font-size:11px;color:var(--text2)"><span class="dot dot-warn"></span>connecting</span>
    <span id="voyageStatus" style="font-size:11px;color:var(--text2)"><span class="dot dot-warn"></span>VoyageAI</span>
    <span id="llmStatus" style="font-size:11px;color:var(--text2)"><span class="dot dot-warn"></span>Claude</span>
    <span id="graphStats" style="font-size:11px;color:var(--text3)"></span>
  </div>
</nav>

<!-- ── Easter egg: MongoDB Remembers panel ────────────────────────────── -->
<div id="eggPanel" style="display:none;position:fixed;top:56px;right:18px;width:560px;max-height:78vh;overflow-y:auto;z-index:9999;
  background:#1a1f2e;color:#e2e8f0;border:1.5px solid #0d7d4d;border-radius:12px;
  box-shadow:0 16px 60px rgba(0,0,0,.75),0 0 0 1px rgba(13,125,77,.3);font-size:12px;">
  <div style="display:flex;align-items:center;justify-content:space-between;
    padding:11px 16px 9px;border-bottom:1px solid rgba(13,125,77,.35);
    background:linear-gradient(90deg,rgba(13,125,77,.18),rgba(13,125,77,.04));">
    <div>
      <span style="font-size:13px;font-weight:700;color:#4fc08d">&#129504; MongoDB Remembers</span>
      <span style="margin-left:10px;font-size:10px;color:#8899aa">
        session memory &bull; traversal analytics &bull; query cache stats
      </span>
    </div>
    <div style="display:flex;gap:8px;align-items:center">
      <button onclick="loadEgg()" style="background:rgba(13,125,77,.2);border:1px solid #0d7d4d;border-radius:5px;padding:2px 8px;font-size:10px;color:#4fc08d;cursor:pointer">&#8635; refresh</button>
      <button onclick="resetEggMemory()" style="background:rgba(200,50,50,.15);border:1px solid rgba(200,50,50,.5);border-radius:5px;padding:2px 8px;font-size:10px;color:#f07070;cursor:pointer">&#x1f5d1; reset</button>
      <button onclick="closeEgg()" style="background:transparent;border:none;font-size:17px;color:#8899aa;cursor:pointer;line-height:1;padding:0 2px">&times;</button>
    </div>
  </div>
  <div id="eggBody" style="padding:14px 16px">
    <div style="color:#8899aa;text-align:center;padding:24px 0">Loading memory…</div>
  </div>
</div>

<div class="container-fluid pt-2 pb-5 px-3">
  <ul class="nav nav-tabs" id="mainTabs">
    <li class="nav-item"><a class="nav-link active" data-toggle="tab" href="#tabOverview">Overview</a></li>
    <li class="nav-item"><a class="nav-link" data-toggle="tab" href="#tabPersist">Persistence</a></li>
    <li class="nav-item"><a class="nav-link" data-toggle="tab" href="#tabGraph">Graph Explorer</a></li>
    <li class="nav-item"><a class="nav-link" data-toggle="tab" href="#tabGRAG">GraphRAG</a></li>
    <li class="nav-item"><a class="nav-link" data-toggle="tab" href="#tabAgent">Agent</a></li>
    <li class="nav-item"><a class="nav-link" data-toggle="tab" href="#tabBench">Scale</a></li>
  </ul>

  <div class="tab-content">

  <!-- ====== TAB 1: OVERVIEW ====== -->
  <div class="tab-pane fade show active" id="tabOverview">
    <div class="row mt-3">
      <div class="col-12">
        <div class="info-box blue">
          <strong>Manufacturing Intelligence Platform</strong> runs one of the world&rsquo;s most complex manufacturing ecosystems — from PartVault PLM and OpCore MES to DesignHub and the Industrial Metaverse. <strong>KGStudio</strong> integrates data from structured and unstructured sources into a unified knowledge graph, with in-memory OWL reasoning, SHACL validation, and dashboard generation.<br><br>
          This POC demonstrates <strong>MongoDB Atlas as the enterprise data layer that enables and extends KGStudio</strong> inside the industrial ecosystem. One Atlas cluster replaces three separate databases: a triple store for RDF/ontology interop, a document graph for native $graphLookup BOM traversal, and a vector store for semantic AI retrieval. The result is a scalable, operationally mature knowledge graph foundation — deployable on-prem, in enterprise cloud, or as a hybrid — with no additional infrastructure to manage.
        </div>
      </div>
    </div>

    <!-- Architecture diagram -->
    <div class="row align-items-center" style="gap:0">
      <div class="col-md-3">
        <div class="arch-box" style="border-color:rgba(88,166,255,.3)">
          <div class="arch-title" style="color:var(--blue)">KGStudio</div>
          <div class="arch-sub">In-memory OWL + SHACL Engine</div>
          <span class="arch-tag">OWL Reasoning</span>
          <span class="arch-tag">SHACL Validation</span>
          <span class="arch-tag">RDF/Turtle I/O</span>
          <span class="arch-tag">BOM Traversal</span>
          <div style="margin-top:10px;font-size:10px;color:var(--text3)">
            knowledge graph engine.<br>Exports RDF / ingests write-backs via MongoDB.
          </div>
        </div>
      </div>
      <div class="col-md-1 arch-arrow" style="flex-direction:column;gap:8px">
        <div style="font-size:10px;color:var(--text3)">export RDF</div>
        <div style="font-size:18px;color:var(--blue)">&#8644;</div>
        <div style="font-size:10px;color:var(--text3)">write-back</div>
        <div style="font-size:10px;color:var(--green);margin-top:6px">change stream</div>
      </div>
      <div class="col-md-4">
        <div class="arch-box arch-mongo">
          <div class="arch-title" style="color:var(--green)">MongoDB Atlas</div>
          <div class="arch-sub">Persistent Graph + Vector + Document Store</div>
          <div class="row mt-2">
            <div class="col-6">
              <div style="font-size:10px;color:var(--text2);margin-bottom:4px;font-weight:700">graph_triples</div>
              <span class="arch-tag" style="color:var(--green);border-color:rgba(63,185,80,.3)">RDF Triple Store</span><br>
              <span class="arch-tag" style="color:var(--green);border-color:rgba(63,185,80,.3)">Idempotent Upserts</span><br>
              <span class="arch-tag" style="color:var(--green);border-color:rgba(63,185,80,.3)">KGS Interop Layer</span>
            </div>
            <div class="col-6">
              <div style="font-size:10px;color:var(--text2);margin-bottom:4px;font-weight:700">graph_nodes</div>
              <span class="arch-tag" style="color:var(--green);border-color:rgba(63,185,80,.3)">Document Graph</span><br>
              <span class="arch-tag" style="color:var(--green);border-color:rgba(63,185,80,.3)">$graphLookup</span><br>
              <span class="arch-tag" style="color:var(--green);border-color:rgba(63,185,80,.3)">Vector Embeddings</span>
            </div>
          </div>
          <div style="margin-top:8px;font-size:10px;color:var(--text3)">
            One store: triple store + document graph + vector search.
          </div>
        </div>
      </div>
      <div class="col-md-1 arch-arrow" style="flex-direction:column;gap:4px">
        <div style="font-size:10px;color:var(--purple)">$vectorSearch</div>
        <div style="font-size:18px;color:var(--purple)">&#8594;</div>
        <div style="font-size:10px;color:var(--green)">$graphLookup</div>
        <div style="font-size:18px;color:var(--orange)">&#8594;</div>
        <div style="font-size:10px;color:var(--orange)">LLM context</div>
      </div>
      <div class="col-md-3">
        <div class="arch-box arch-ai">
          <div class="arch-title" style="color:var(--purple)">AI Layer &mdash; GraphRAG</div>
          <div class="arch-sub">Graph-Augmented Retrieval</div>
          <span class="arch-tag" style="color:var(--purple);border-color:rgba(210,168,255,.3)">VoyageAI voyage-3</span>
          <span class="arch-tag" style="color:var(--purple);border-color:rgba(210,168,255,.3)">1024-dim vectors</span>
          <span class="arch-tag" style="color:var(--purple);border-color:rgba(210,168,255,.3)">Claude Sonnet</span>
          <span class="arch-tag" style="color:var(--purple);border-color:rgba(210,168,255,.3)">Multi-Agent</span>
          <div style="margin-top:10px;font-size:10px;color:var(--text3)">
            Semantic search finds relevant nodes.<br>
            $graphLookup expands graph context.<br>
            LLM reasons with structured evidence.
          </div>
        </div>
      </div>
    </div>

    <!-- Key Positioning -->
    <div class="row mt-3">
      <div class="col-md-4 mb-3"><div class="pos-card">
        <div class="pos-card-title">MongoDB as the platform Ecosystem Partner</div>
        <p>MongoDB Atlas is a certified AWS, Azure, and Google Cloud partner — matching enterprise cloud-agnostic and hybrid deployment strategy. One Atlas cluster backs Graph Studio&rsquo;s working sets, graph explorer, and multi-source integrations at enterprise scale.</p>
      </div></div>
      <div class="col-md-4 mb-3"><div class="pos-card">
        <div class="pos-card-title">One store for three concerns</div>
        <p>Triple store (RDF/KGS interop) + document graph ($graphLookup) + vector store (VoyageAI embeddings) — no separate Elasticsearch, Neo4j, or Pinecone. Fewer infrastructure components means lower operational risk for enterprise IT.</p>
      </div></div>
      <div class="col-md-4 mb-3"><div class="pos-card">
        <div class="pos-card-title">GraphRAG for Industrial AI</div>
        <p>Combine BOM traversal with semantic retrieval to ground AI answers in part hierarchies, NC cascades, and regulatory scope. Enables AI-assisted quality management across PartVault, OpCore, and NX data.</p>
      </div></div>
    </div>

    <!-- Document model comparison -->
    <div class="row mt-2">
      <div class="col-12">
        <div class="card">
          <div class="card-header">Document Model &mdash; Each Node Is a Graph Datapoint</div>
          <div class="card-body p-3">
            <p style="font-size:12px;color:var(--text2);margin-bottom:12px">
              In MongoDB, every part in the BOM is stored as a <strong>document</strong>. Each document <em>is</em> a graph node — it contains the part's properties, its edges to other nodes (via <code>connections</code>), and a 1024-dimension vector embedding for semantic search. All three capabilities live in one document. One read, zero JOINs.
            </p>
            <!-- Simple graph node visual -->
            <div style="display:flex;align-items:flex-start;gap:20px;margin-bottom:16px;flex-wrap:wrap">
              <div style="flex:0 0 auto">
                <div style="font-size:11px;font-weight:700;color:var(--text3);text-transform:uppercase;letter-spacing:.5px;margin-bottom:8px">Graph view</div>
                <svg width="220" height="140" viewBox="0 0 220 140" style="overflow:visible">
                  <!-- edges -->
                  <line x1="110" y1="60" x2="40" y2="120" stroke="#52606d" stroke-width="1.5" marker-end="url(#arr)"/>
                  <line x1="110" y1="60" x2="180" y2="120" stroke="#52606d" stroke-width="1.5" marker-end="url(#arr)"/>
                  <defs>
                    <marker id="arr" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto">
                      <path d="M0,0 L0,6 L8,3 z" fill="#52606d"/>
                    </marker>
                  </defs>
                  <!-- edge labels -->
                  <text x="62" y="88" font-size="9" fill="#52606d" text-anchor="middle">hasChild</text>
                  <text x="160" y="88" font-size="9" fill="#52606d" text-anchor="middle">hasChild</text>
                  <!-- root node -->
                  <circle cx="110" cy="50" r="32" fill="#e8f5ef" stroke="#0d7d4d" stroke-width="2"/>
                  <text x="110" y="47" font-size="10" font-weight="700" fill="#0d7d4d" text-anchor="middle">Wing Spar</text>
                  <text x="110" y="60" font-size="9" fill="#52606d" text-anchor="middle">StructuralPart</text>
                  <!-- child nodes -->
                  <circle cx="40" cy="120" r="22" fill="#f0f3f6" stroke="#52606d" stroke-width="1.5"/>
                  <text x="40" y="118" font-size="9" font-weight="600" fill="#1f2933" text-anchor="middle">Fastener</text>
                  <text x="40" y="129" font-size="8" fill="#7b8794" text-anchor="middle">Part</text>
                  <circle cx="180" cy="120" r="22" fill="#fef0e6" stroke="#b86c00" stroke-width="1.5"/>
                  <text x="180" y="118" font-size="9" font-weight="600" fill="#b86c00" text-anchor="middle">NC-001</text>
                  <text x="180" y="129" font-size="8" fill="#7b8794" text-anchor="middle">NonConformance</text>
                </svg>
              </div>
              <div style="flex:0 0 auto">
                <div style="font-size:11px;font-weight:700;color:var(--text3);text-transform:uppercase;letter-spacing:.5px;margin-bottom:8px">MongoDB document (Wing Spar node)</div>
                <div style="background:var(--bg);border:1px solid var(--border);border-radius:6px;padding:10px 12px;font-family:'SF Mono','Fira Code',monospace;font-size:11px;line-height:1.8">
                  <span style="color:#7b8794">// One document = one graph node</span><br>
                  <span class="doc-brace">{</span><br>
                  &nbsp;&nbsp;<span class="doc-key">"_id"</span>: <span class="doc-str">"http://meridian.com/mfg/WING-SPAR-001"</span>,<br>
                  &nbsp;&nbsp;<span class="doc-key">"label"</span>: <span class="doc-str">"Wing Spar Assembly"</span>,<br>
                  &nbsp;&nbsp;<span class="doc-key">"types"</span>: [<span class="doc-str">"StructuralPart"</span>, <span class="doc-str">"FlightCritical"</span>],<br>
                  &nbsp;&nbsp;<span class="doc-key">"properties"</span>: { <span class="doc-key">"material"</span>: <span class="doc-str">"Ti-6Al-4V"</span> },<br>
                  &nbsp;&nbsp;<span class="doc-key">"connections"</span>: [<br>
                  &nbsp;&nbsp;&nbsp;&nbsp;{ <span class="doc-key">"predicate"</span>: <span class="doc-str">"hasChild"</span>, <span class="doc-key">"object"</span>: <span class="doc-str">"mfg:FASTENER-009"</span> },<br>
                  &nbsp;&nbsp;&nbsp;&nbsp;{ <span class="doc-key">"predicate"</span>: <span class="doc-str">"hasChild"</span>, <span class="doc-key">"object"</span>: <span class="doc-str">"mfg:NC-001"</span> }<br>
                  &nbsp;&nbsp;],<br>
                  &nbsp;&nbsp;<span class="doc-key" style="color:var(--purple)">"embedding"</span>: <span style="color:var(--purple)">[0.038, -0.015, … 1024 floats]</span><br>
                  <span class="doc-brace">}</span>
                </div>
              </div>
              <div style="flex:1;min-width:160px">
                <div style="font-size:11px;font-weight:700;color:var(--text3);text-transform:uppercase;letter-spacing:.5px;margin-bottom:8px">What each field does</div>
                <div style="font-size:11px;line-height:2;color:var(--text2)">
                  <div><span style="color:var(--purple);font-family:monospace">_id / uri</span> — unique node identity, doubles as graph edge target</div>
                  <div><span style="color:var(--purple);font-family:monospace">types</span> — the RDF class (StructuralPart, NC, Plant…)</div>
                  <div><span style="color:var(--purple);font-family:monospace">properties</span> — arbitrary key-value attributes, no schema migration needed</div>
                  <div><span style="color:var(--purple);font-family:monospace">connections</span> — the graph edges. <code>object</code> is the URI of the neighbour. <strong>$graphLookup follows these.</strong></div>
                  <div><span style="color:var(--purple);font-family:monospace">embedding</span> — VoyageAI vector. <strong>$vectorSearch uses this.</strong></div>
                </div>
              </div>
            </div>
            <div class="tour-doc-compare">
              <div class="tour-doc-side relational">
                <h4>Relational / PartVault shape</h4>
                <div class="rel-table-label">PARTS table</div>
                <table class="rel-mini-table"><tr><th>part_id</th><th>name</th><th>class</th></tr><tr><td class="rel-id">42</td><td>Wing Spar</td><td>structural</td></tr></table>
                <div class="rel-table-label">BOM_ENTRIES table</div>
                <table class="rel-mini-table"><tr><th>parent</th><th>child</th><th>qty</th></tr><tr><td class="rel-id">42</td><td class="rel-id">108</td><td>4</td></tr></table>
                <div class="rel-table-label">ATTRIBUTES table</div>
                <table class="rel-mini-table"><tr><th>part_id</th><th>key</th><th>value</th></tr><tr><td class="rel-id">42</td><td>material</td><td>Ti-6Al-4V</td></tr></table>
                <div class="rel-join-callout">3 tables, 2 JOINs to read one part</div>
              </div>
              <div class="tour-doc-arrow">
                <div class="arrow-icon">&#8596;</div>
                <div class="arrow-label">Embed vs Reference &mdash; a design choice</div>
              </div>
              <div class="tour-doc-side mongodb">
                <h4>MongoDB document shape</h4>
                <pre><span class="doc-brace">{</span>
  <span class="doc-key">"_id"</span>: <span class="doc-str">"http://meridian.com/mfg/WING-SPAR-001"</span>,
  <span class="doc-key">"label"</span>: <span class="doc-str">"Wing Spar Assembly"</span>,
  <span class="doc-key">"types"</span>: [<span class="doc-str">"StructuralPart"</span>, <span class="doc-str">"FlightCritical"</span>],
  <span class="doc-key">"properties"</span>: {<span class="doc-key">"material"</span>: <span class="doc-str">"Ti-6Al-4V"</span>},
  <span class="doc-key">"connections"</span>: [
    {<span class="doc-key">"predicate"</span>: <span class="doc-str">"hasParent"</span>, <span class="doc-key">"object"</span>: <span class="doc-str">"mfg:FWD-WING-BOX"</span>}
  ],
  <span class="doc-key" style="color:var(--purple)">"embedding"</span>: <span style="color:var(--purple)">[0.038, -0.015, ... 1024d]</span>
<span class="doc-brace">}</span></pre>
                <div class="doc-one-read-callout">1 document, 1 read, 0 JOINs + vector search built in</div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>

    <!-- Beyond enablement teaser -->
    <div class="row mt-3">
      <div class="col-12">
        <div class="info-box purple" style="text-align:center">
          <div class="ib-title" style="color:var(--purple)">Strategic Value: Beyond Enablement</div>
          MongoDB&rsquo;s <strong>$graphLookup</strong>, <strong>Atlas Vector Search</strong>, and <strong>aggregation framework</strong> can natively replicate
          many of the graph traversal and reasoning capabilities that currently require a separate in-memory engine.
          For industrial workloads where OWL/SHACL reasoning isn&rsquo;t required — operational BOM queries, NC triage, supplier risk dashboards —
          <strong>MongoDB Atlas alone can serve as the complete industrial knowledge graph platform</strong>, directly embedded in the industrial technology ecosystem.
        </div>
      </div>
    </div>
  </div>

  <!-- ====== TAB 2: PERSISTENCE ====== -->
  <div class="tab-pane fade" id="tabPersist">
    <div class="info-box blue mt-3">
      <div class="ib-title">KGS Interop Layer — Bidirectional RDF Sync</div>
      MongoDB stores the platform RDF triples in the <strong>graph_triples</strong> collection with idempotent upserts — safe to re-run without duplicates.
      <strong>Export</strong> serialises RDF triples as RDF/Turtle for KGStudio startup load.
      <strong>Import</strong> persists KGS write-backs (inferred triples, quality gate annotations) durably into MongoDB.
      <strong>Change Streams</strong> push real-time delta sync — only changed triples, no full reloads, with resume tokens that survive restarts.
      This is the bidirectional data bridge between Graph Studio reasoning engine and MongoDB Atlas.
    </div>
    <ul class="nav nav-tabs" id="persistTabs">
      <li class="nav-item"><a class="nav-link active" data-toggle="tab" href="#pExport">Export (MongoDB to RDF)</a></li>
      <li class="nav-item"><a class="nav-link" data-toggle="tab" href="#pImport">Import (RDF to MongoDB)</a></li>
      <li class="nav-item"><a class="nav-link" data-toggle="tab" href="#pSync">Live Sync</a></li>
    </ul>
    <div class="tab-content">
      <!-- Export -->
      <div class="tab-pane fade show active" id="pExport">
        <div class="row mt-3">
          <div class="col-lg-4">
            <div class="card mb-3">
              <div class="card-header">MongoDB → RDF (KGS Startup Load)</div>
              <div class="card-body">
                <div class="mb-2"><label class="field-label">Graph Workspace</label>
                  <select id="expGraphId" class="form-control form-control-sm">
                    <option value="aerocorp-a900x-bom">aerocorp-a900x-bom</option>
                    <option value="motogroup-ranger-bom">motogroup-ranger-bom</option>
                    <option value="autoforce-t150-powertrain">autoforce-t150-powertrain</option>
                  </select></div>
                <div class="mb-2"><label class="field-label">RDF Format</label>
                  <select id="expFormat" class="form-control form-control-sm">
                    <option value="turtle">Turtle (.ttl)</option>
                    <option value="nt">N-Triples (.nt)</option>
                    <option value="json-ld">JSON-LD</option>
                    <option value="xml">RDF/XML</option>
                  </select></div>
                <button class="btn-go" id="expBtn" onclick="doExport()">Export Graph</button>
                <span id="expStatus" style="font-size:11px;color:var(--text2);margin-left:8px"></span>
              </div>
            </div>
            <div class="card mb-3">
              <div class="card-header" style="display:flex;align-items:center;gap:6px">
                <span class="dot" id="expActDot" style="display:none"></span>
                <span>Live Activity</span>
              </div>
              <div id="expActivity" style="font-family:'SF Mono','Fira Code',monospace;font-size:10px;
                color:var(--text3);min-height:72px;max-height:120px;overflow-y:auto;padding:8px 10px;
                line-height:1.8;border-bottom:1px solid var(--border)">
                <span style="color:var(--text3);font-style:italic">Run Export to see live steps…</span>
              </div>
            </div>
            <div class="card">
              <div class="card-header">Stats</div>
              <div class="card-body">
                <div class="row text-center">
                  <div class="col-4 stat-box"><div class="stat-num" id="expCount">—</div><div class="stat-lbl">Triples</div></div>
                  <div class="col-4 stat-box"><div class="stat-num" id="expMs">—</div><div class="stat-lbl">ms</div></div>
                  <div class="col-3 stat-box"><div class="stat-num" id="expRps">—</div><div class="stat-lbl">t/s</div></div>
                </div>
              </div>
            </div>
          </div>
          <div class="col-lg-8">
            <div class="card">
              <div class="card-header d-flex justify-content-between">
                <span>RDF Output → paste to KGS import endpoint</span>
                <div style="display:flex;gap:6px">
                  <button class="btn-sec" onclick="copyExport()" id="copyExpBtn">&#128203; Copy</button>
                  <button class="btn-sec" onclick="downloadExport()">&#8595; Download</button>
                </div>
              </div>
              <div class="card-body p-2">
                <div class="output" style="height:440px"><pre id="expOutput" style="color:var(--text3)">Click Export Graph…</pre></div>
              </div>
            </div>
          </div>
        </div>
      </div>
      <!-- Import -->
      <div class="tab-pane fade" id="pImport">
        <div class="row mt-3">
          <div class="col-lg-5">
            <div class="card mb-3">
              <div class="card-header">RDF → MongoDB (KGS Write-back Persistence)</div>
              <div class="card-body">
                <div class="mb-2"><label class="field-label">Target Graph ID</label>
                  <input id="impGraphId" class="form-control form-control-sm" value="aerocorp-a900x-bom"></div>
                <div class="mb-2"><label class="field-label">Tenant</label>
                  <select id="impTenant" class="form-control form-control-sm">
                    <option value="aerocorp">aerocorp</option><option value="motogroup">gm</option><option value="autoforce">autoforce</option>
                  </select></div>
                <div class="mb-3"><label class="field-label">Format</label>
                  <select id="impFormat" class="form-control form-control-sm">
                    <option value="turtle">Turtle</option><option value="nt">N-Triples</option><option value="json-ld">JSON-LD</option>
                  </select></div>
                <div class="d-flex" style="gap:8px">
                  <button class="btn-go" id="impBtn" onclick="doImport()">Import RDF</button>
                  <button class="btn-sec" onclick="loadSampleWriteback()">Load KGS Sample</button>
                </div>
                <div id="impResult" class="output mt-2" style="min-height:60px"></div>
                <div class="card mt-2">
                  <div class="card-header" style="display:flex;align-items:center;gap:6px">
                    <span class="dot" id="impActDot" style="display:none"></span>
                    <span>Live Activity</span>
                  </div>
                  <div id="impActivity" style="font-family:'SF Mono','Fira Code',monospace;font-size:10px;
                    color:var(--text3);min-height:72px;max-height:120px;overflow-y:auto;padding:8px 10px;
                    line-height:1.8">
                    <span style="color:var(--text3);font-style:italic">Run Import to see live steps…</span>
                  </div>
                </div>
              </div>
            </div>
          </div>
          <div class="col-lg-7">
            <div class="card">
              <div class="card-header">Turtle / RDF Payload from KGS</div>
              <div class="card-body p-2">
                <textarea id="impRdf" class="form-control" style="height:420px;font-family:monospace;font-size:11px"
                  placeholder="Paste Turtle RDF here… or click 'Load KGS Sample'"></textarea>
              </div>
            </div>
          </div>
        </div>
      </div>
      <!-- Live Sync -->
      <div class="tab-pane fade" id="pSync">
        <div class="row mt-3">
          <div class="col-lg-4">
            <div class="card mb-3">
              <div class="card-header">Simulate KGS Write-back</div>
              <div class="card-body">
                <p style="color:var(--text2);font-size:11px">Injects synthetic KGS-inferred triples (risk scores, quality gate status) into MongoDB, triggering the change stream in real time.</p>
                <div class="mb-2"><label class="field-label">Graph</label>
                  <select id="simGraph" class="form-control form-control-sm">
                    <option value="aerocorp-a900x-bom">aerocorp-a900x-bom</option>
                    <option value="motogroup-ranger-bom">motogroup-ranger-bom</option>
                    <option value="autoforce-t150-powertrain">autoforce-t150-powertrain</option>
                  </select></div>
                <button class="btn-go" onclick="doSimulate()">▶ Simulate Write-back</button>
                <div id="simResult" style="font-size:11px;color:var(--green);margin-top:8px"></div>
              </div>
            </div>
            <div class="card">
              <div class="card-header">How It Works</div>
              <div class="card-body" style="font-size:11px;color:var(--text2)">
                <p>MongoDB <strong>Change Streams</strong> watch <code>graph_triples</code> for any insert/update/replace. KGS write-backs appear immediately.</p>
                <p><strong>Resume tokens</strong> survive restarts &mdash; no events are missed even during disconnections.</p>
                <p>In production: drives real-time KGS delta sync &mdash; only changed triples are pushed, avoiding full graph reloads.</p>
              </div>
            </div>
          </div>
          <div class="col-lg-8">
            <div class="card">
              <div class="card-header d-flex justify-content-between">
                <span>● Live Change Stream — graph_triples</span>
                <span id="streamStatus" style="font-size:10px;color:#666">connecting…</span>
              </div>
              <div id="syncFeed" style="height:520px;overflow-y:auto">
                <div class="feed-item" style="color:var(--text3)">Waiting for events…</div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  </div>

  <!-- ====== TAB 3: GRAPH EXPLORER ====== -->
  <div class="tab-pane fade" id="tabGraph">
    <!-- Educational intro -->
    <div class="info-box green mt-3">
      <div class="ib-title">Graph Explorer &mdash; powered by MongoDB</div>
      In Graph Studio, the graph explorer lets you navigate a knowledge graph (working set, multi-source data). Here, the same idea is backed by MongoDB: <strong>$graphLookup</strong> is a native aggregation stage that recursively traverses connected documents. Pick a starting node, set max depth, and traverse. The visualization shows nodes and edges from <code>graph_nodes</code> &mdash; <strong>no separate graph database needed.</strong>
    </div>

    <!-- Pipeline viewer button -->
    <div style="display:flex;gap:8px;margin-bottom:12px;align-items:center;flex-wrap:wrap">
      <button class="btn-sec" onclick="document.getElementById('gxFloatPanel').classList.toggle('visible')">
        &#9654; Show Pipeline Viewer
      </button>
      <span style="font-size:11px;color:var(--text3)">Opens the $graphLookup aggregation pipeline — drag it anywhere on screen.</span>
    </div>

    <div class="row">
      <div class="col-lg-3">
        <div class="card mb-3">
          <div class="card-header">Traverse Controls</div>
          <div class="card-body">
            <div class="mb-2"><label class="field-label">Starting Node</label>
              <select id="gxUri" class="form-control form-control-sm" style="font-size:11px">
                <option value="">Loading nodes...</option>
              </select></div>
            <div class="mb-3"><label class="field-label">Max Depth</label>
              <select id="gxDepth" class="form-control form-control-sm">
                <option value="1">1 hop</option><option value="2" selected>2 hops</option>
                <option value="3">3 hops</option><option value="4">4 hops</option>
              </select></div>
            <button class="btn-go" onclick="doTraverse()">Traverse Graph</button>
            <span id="gxStatus" style="font-size:11px;color:var(--text2);margin-left:8px"></span>
            <div id="gxStats" style="font-size:10px;color:var(--text3);margin-top:8px"></div>
          </div>
        </div>
        <div class="card mb-3">
          <div class="card-header">Node Detail</div>
          <div class="node-detail" id="gxDetail" style="color:var(--text3)">Click a node in the graph to inspect its properties...</div>
        </div>
        <!-- Document model shape -->
        <div class="card">
          <div class="card-header">Document Shape &mdash; graph_nodes</div>
          <div class="card-body p-2">
            <div class="doc-shape">
              <div class="doc-shape-collection">graph_nodes</div>
              <div class="doc-shape-fields">
                <div class="doc-shape-field"><span class="fname">_id</span><span class="fval">URI (string, unique)</span></div>
                <div class="doc-shape-field"><span class="fname">uri</span><span class="fval">same as _id</span></div>
                <div class="doc-shape-field"><span class="fname">label</span><span class="fval">human-readable name</span></div>
                <div class="doc-shape-field"><span class="fname">types</span><span class="fval">["Part", "FlightCritical"]</span></div>
                <div class="doc-shape-field"><span class="fname">properties</span><span class="fval">{key: value, ...}</span></div>
                <div class="doc-shape-field"><span class="fname">connections</span><span class="fval">[{predicate, object}]</span></div>
                <div class="doc-shape-field"><span class="fname" style="color:var(--purple)">embedding</span><span class="fval" style="color:var(--purple)">Float[1024] (VoyageAI)</span></div>
              </div>
            </div>
          </div>
        </div>
      </div>
      <div class="col-lg-9">
        <div class="card">
          <div class="card-header d-flex justify-content-between align-items-center flex-wrap">
            <div style="display:flex;align-items:center;gap:0;border-bottom:none">
              <button id="gxTabGraph" onclick="gxSwitchView('graph')"
                style="background:none;border:none;border-bottom:2px solid var(--blue);padding:5px 14px;
                font-size:11px;font-weight:700;color:var(--blue);cursor:pointer;text-transform:uppercase;letter-spacing:.5px">
                Graph
              </button>
              <button id="gxTabTree" onclick="gxSwitchView('tree')"
                style="background:none;border:none;border-bottom:2px solid transparent;padding:5px 14px;
                font-size:11px;font-weight:700;color:var(--text3);cursor:pointer;text-transform:uppercase;letter-spacing:.5px">
                Tree
              </button>
              <span style="margin-left:8px;font-size:11px;color:var(--text2);font-weight:normal">
                Hover a node for doc preview · Click to inspect
              </span>
            </div>
            <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap">
              <div id="gxLegend" style="font-size:10px;color:var(--text3)">
                <span style="color:#4a90d9">&#9632;</span> Part
                <span style="color:#28a745">&#9632;</span> Assembly
                <span style="color:#dc3545">&#9632;</span> NC
                <span style="color:#fd7e14">&#9632;</span> Operation
                <span style="color:#6c757d">&#9632;</span> Plant
                <span style="color:#ff0055">&#9632;</span> Flight Critical
              </div>
              <div id="gxGraphControls" style="display:flex;gap:4px">
                <button class="btn-sec" style="padding:3px 8px;font-size:10px" onclick="runGraphLayout(cy,true)" title="Hierarchy layout">&#9735; Hierarchy</button>
                <button class="btn-sec" style="padding:3px 8px;font-size:10px" onclick="runGraphLayout(cy,false)" title="Force layout">&#11835; Force</button>
                <button class="btn-sec" style="padding:3px 8px;font-size:10px" onclick="if(cy)cy.fit()" title="Fit all nodes">&#8689; Fit</button>
                <button class="btn-sec" style="padding:3px 8px;font-size:10px" onclick="if(cy)cy.zoom(cy.zoom()*1.2)" title="Zoom in">+</button>
                <button class="btn-sec" style="padding:3px 8px;font-size:10px" onclick="if(cy)cy.zoom(cy.zoom()*0.8)" title="Zoom out">&minus;</button>
              </div>
            </div>
          </div>
          <div class="card-body p-2">
            <div id="cyContainer"></div>
            <div id="gxTreeContainer" class="gx-tree-wrap" style="display:none;overflow-y:auto;max-height:480px;padding:6px 4px">
              <div id="gxTree"></div>
            </div>
            <div id="gxLearnerCallout" class="mt-2" style="display:none"></div>
          </div>
        </div>
      </div>
    </div>
  </div>

  <!-- ====== TAB 4: GRAPHRAG ====== -->
  <div class="tab-pane fade" id="tabGRAG">
    <!-- Educational intro -->
    <div class="info-box purple mt-3">
      <div class="ib-title">Manufacturing GraphRAG — AI Grounded in the Industrial Knowledge Graph</div>
      <strong>Graph-Augmented Retrieval</strong> combines two MongoDB Atlas capabilities to give Claude structured, graph-aware context from manufacturing graph data:
      <strong>$vectorSearch</strong> finds semantically relevant the platform components by meaning, then <strong>$graphLookup</strong> expands context by traversing connected BOM neighbours.
      The result: AI that understands the platform part hierarchies, NC cascades, and regulatory scope — not just keyword matches from flat documents.
      <br><br>
      <strong>Use cases:</strong> NC triage and root cause analysis &bull; BOM risk assessment &bull; Quality gate status queries &bull; Supplier impact tracing &bull; Regulatory scope determination
    </div>

    <!-- Scenario Selector -->
    <div class="card mt-2 mb-2" style="border-color:rgba(130,80,223,.3)">
      <div class="card-header" style="background:rgba(130,80,223,.06);color:var(--purple)">Scenario Playground — Select a Pre-Built Scenario or Write Your Own</div>
      <div class="card-body py-2">
        <div class="d-flex align-items-center gap-2" style="gap:10px;flex-wrap:wrap">
          <select id="grScenario" class="form-control form-control-sm" style="max-width:480px;font-size:12px" onchange="applyGrScenario()">
            <option value="">— Choose a manufacturing scenario —</option>
            <option value="nc_risk">AeroCorp A900X: Wing Spar NC Risk Assessment</option>
            <option value="flight_critical">Flight Critical Parts: Safety Impact Analysis</option>
            <option value="quality_gate">Quality Gate HOLD: Downstream BOM Impact</option>
            <option value="regulatory">Regulatory Escalation Risk: Open NCs above threshold</option>
            <option value="cross_program">Cross-Program NC Comparison: AeroCorp vs MotoGroup vs AutoForce</option>
            <option value="titanium_parts">Material Risk: Ti-6Al-4V structural parts with issues</option>
            <option value="custom">— Write my own question —</option>
          </select>
          <span style="font-size:11px;color:var(--text3)">Scenarios pre-fill the question and optional start node below</span>
        </div>
      </div>
    </div>

    <!-- Semantic flow diagram -->
    <div class="sf-steps" id="grFlow">
      <div class="sf-step" id="sf1"><div class="sf-icon">&#9997;</div><div class="sf-label">Question</div><div class="sf-detail" id="sf1d">natural language</div></div>
      <div class="sf-arrow">&#8594;</div>
      <div class="sf-step" id="sf2"><div class="sf-icon">&#10070;</div><div class="sf-label">Embed</div><div class="sf-detail" id="sf2d">VoyageAI 1024d</div></div>
      <div class="sf-arrow">&#8594;</div>
      <div class="sf-step" id="sf3"><div class="sf-icon">&#128269;</div><div class="sf-label">$vectorSearch</div><div class="sf-detail" id="sf3d">semantic anchor</div></div>
      <div class="sf-arrow">&#8594;</div>
      <div class="sf-step" id="sf4"><div class="sf-icon">&#128316;</div><div class="sf-label">$graphLookup</div><div class="sf-detail" id="sf4d">expand subgraph</div></div>
      <div class="sf-arrow">&#8594;</div>
      <div class="sf-step" id="sf5"><div class="sf-icon">&#129302;</div><div class="sf-label">Claude LLM</div><div class="sf-detail" id="sf5d">grounded answer</div></div>
    </div>
    <div class="sf-timer" id="sfTimer"></div>

    <!-- Pipeline strip button -->
    <div style="display:flex;gap:8px;margin-bottom:8px;align-items:center;flex-wrap:wrap">
      <button class="btn-sec" onclick="document.getElementById('grFloatPanel').classList.toggle('visible')">
        &#9654; Show Aggregation Pipelines
      </button>
      <span style="font-size:11px;color:var(--text3)">Opens the $vectorSearch + $graphLookup pipeline — drag it anywhere on screen.</span>
    </div>

    <div class="row mt-2">
      <!-- Left: input -->
      <div class="col-lg-4">
        <div class="card mb-3">
          <div class="card-header">GraphRAG Query</div>
          <div class="card-body">
            <div class="mb-2">
              <label class="field-label">Question</label>
              <textarea id="grQuestion" class="form-control" rows="3"
                style="font-size:13px;resize:vertical"
                placeholder="Ask anything about the manufacturing graph..."></textarea>
            </div>
            <div class="mb-2">
              <label class="field-label">Start Node (optional)</label>
              <select id="grStartUri" class="form-control form-control-sm" style="font-size:11px">
                <option value="">Auto (semantic anchor)</option>
              </select>
            </div>
            <div class="mb-3">
              <label class="field-label">Example Questions</label>
              <div id="grExamples" style="font-size:11px;color:var(--text3)"></div>
            </div>
            <button class="btn-go" id="grBtn" onclick="doGraphRAG()">Run GraphRAG</button>
            <span id="grStatus" style="font-size:11px;color:var(--text2);margin-left:8px"></span>
          </div>
        </div>
        <!-- Semantic matches -->
        <div class="card">
          <div class="card-header">Semantic Matches ($vectorSearch)</div>
          <div id="grSemantic" class="card-body" style="min-height:80px;font-size:11px;color:var(--text3);padding:10px">
            Run a query to see semantic matches...
          </div>
        </div>
      </div>
      <!-- Middle: graph -->
      <div class="col-lg-4">
        <div class="card mb-3">
          <div class="card-header">Subgraph Context ($graphLookup)</div>
          <div class="card-body p-2">
            <div id="grContainer"></div>
            <div id="grGraphStats" style="font-size:10px;color:var(--text3);margin-top:5px;padding:0 4px"></div>
          </div>
        </div>
        <div class="card">
          <div class="card-header">Timings</div>
          <div class="card-body" id="grTimings" style="font-size:11px;color:var(--text3)">-</div>
        </div>
      </div>
      <!-- Right: answer -->
      <div class="col-lg-4">
        <div class="card mb-3">
          <div class="card-header">AI Answer (Claude Sonnet)</div>
          <div class="card-body p-2">
            <div class="answer-box" id="grAnswer">Run a GraphRAG query to see the AI-grounded answer...</div>
          </div>
        </div>
        <div class="card">
          <div class="card-header">Context Preview (sent to LLM)</div>
          <div class="output" style="max-height:200px"><pre id="grContext" style="color:var(--text3)">-</pre></div>
        </div>
      </div>
    </div>
  </div>

  <!-- ====== TAB 5: AGENT ====== -->
  <div class="tab-pane fade" id="tabAgent">
    <div class="info-box blue mt-3">
      <div class="ib-title">Manufacturing Multi-Agent: Autonomous Industrial Knowledge Graph Reasoning</div>
      Claude autonomously decides <strong>which MongoDB operations to call and in what order</strong> to answer complex manufacturing questions.
      Each tool maps to a live MongoDB query against the platform graph data — <code>$graphLookup</code> for BOM traversal, <code>$vectorSearch</code> for semantic NC search, point lookups for specific parts, and filtered finds for NC triage.
      The agent reasons over the results, calls more tools if needed, then synthesises a grounded recommendation. This is the path to AI-assisted industrial PLM and quality management — all powered by MongoDB Atlas.
    </div>

    <!-- Scenario Selector -->
    <div class="card mt-2 mb-2" style="border-color:rgba(9,105,218,.3)">
      <div class="card-header" style="color:var(--blue)">Agent Scenario Playground — Select a Pre-Built Investigation or Write Your Own</div>
      <div class="card-body py-2">
        <div class="d-flex align-items-center" style="gap:10px;flex-wrap:wrap">
          <select id="agScenario" class="form-control form-control-sm" style="max-width:520px;font-size:12px" onchange="applyAgScenario()">
            <option value="">— Choose a investigation scenario —</option>
            <option value="nc_cascade">NC Cascade Analysis: Trace AeroCorp wing spar risk through BOM</option>
            <option value="release_decision">Release Decision: Is the Forward Wing Box safe to ship?</option>
            <option value="quality_hold">Quality Hold Investigation: Which plants are blocked and why?</option>
            <option value="cross_program">Cross-Program Risk: Compare NC profiles across all graphs</option>
            <option value="impact_tree">Impact Assessment: Quarantine Wing Spar — what breaks?</option>
            <option value="material_check">Material Audit: Find all Ti-6Al-4V parts with quality issues</option>
            <option value="custom">— Write my own investigation —</option>
          </select>
          <span style="font-size:11px;color:var(--text3)">Scenarios pre-fill the message below. Watch the agent call MongoDB tools autonomously.</span>
        </div>
      </div>
    </div>
    <div class="row">
      <!-- Left: input + tools -->
      <div class="col-lg-4">
        <div class="card mb-3">
          <div class="card-header">Agent Query</div>
          <div class="card-body">
            <div class="mb-2">
              <label class="field-label">Message</label>
              <textarea id="agMsg" class="form-control" rows="4" style="font-size:13px;resize:vertical"
                placeholder="Ask the agent anything about the manufacturing graph..."></textarea>
            </div>
            <div class="mb-3">
              <label class="field-label">Example Questions</label>
              <div id="agExamples" style="font-size:11px;color:var(--text3)"></div>
            </div>
            <button class="btn-go" id="agBtn" onclick="doAgent()">Run Agent</button>
            <span id="agStatus" style="font-size:11px;color:var(--text2);margin-left:8px"></span>
          </div>
        </div>
        <div class="card">
          <div class="card-header">Available MongoDB Tools</div>
          <div id="agTools" class="card-body" style="padding:10px;color:var(--text3)">Loading...</div>
        </div>
      </div>
      <!-- Middle: tool call trace -->
      <div class="col-lg-4">
        <div class="card">
          <div class="card-header d-flex justify-content-between align-items-center">
            <span>Tool Call Trace</span>
            <span id="agLiveStatus" style="font-size:10px;color:var(--text3)"></span>
          </div>
          <!-- Live streaming status — Cursor-style -->
          <div id="agLiveStream" style="display:none;padding:8px 12px;border-bottom:1px solid var(--border);background:rgba(9,105,218,.04)">
            <div style="font-size:10px;font-weight:700;color:var(--blue);text-transform:uppercase;letter-spacing:.5px;margin-bottom:4px">&#9679; Agent running</div>
            <div id="agStreamLog" style="font-family:'SF Mono','Fira Code',monospace;font-size:10px;color:var(--text2);max-height:100px;overflow-y:auto;line-height:1.6"></div>
          </div>
          <div id="agTrace" style="height:540px;overflow-y:auto;padding:10px;font-size:11px;color:var(--text3)">
            Run the agent to see its reasoning steps...
          </div>
        </div>
      </div>
      <!-- Right: final answer -->
      <div class="col-lg-4">
        <div class="card mb-3">
          <div class="card-header">Agent Answer</div>
          <div class="card-body p-2">
            <div class="answer-box" id="agAnswer">Run the agent to see its answer...</div>
          </div>
        </div>
        <div class="card">
          <div class="card-header">Agent Stats</div>
          <div id="agStats" class="card-body" style="font-size:11px;color:var(--text3)">-</div>
        </div>
      </div>
    </div>
  </div>

  <!-- ====== TAB 6: SCALE ====== -->
  <div class="tab-pane fade" id="tabBench">
    <div class="info-box green mt-3">
      <div class="ib-title">the platform Enterprise Scale — Data Fabric Loading Proof Point</div>
      the platform's data fabric requires <strong>parallel bulk ingestion</strong> of millions of RDF triples from PartVault, OpCore, NX, and supplier systems — often from multiple concurrent sources.
      MongoDB Atlas handles this natively with <strong>ordered=False bulk writes</strong> across parallel workers with no custom ingestion infrastructure.
      This benchmark directly validates the throughput needed to load industrial PLM data at enterprise scale, in real time, with full round-trip RDF export.
      <br><br>
      <strong>Success criteria for the platform:</strong> &ge;10,000 triples/sec insert throughput &bull; Linear parallel scaling across workers &bull; Full RDF export round-trip in &lt;2s for 5,000 triples
    </div>

    <!-- Locust load simulator -->
    <div class="card mb-3" style="border-color:rgba(184,108,0,.3)">
      <div class="card-header" style="background:rgba(184,108,0,.06);color:var(--orange)">
        &#127987; Locust Load Simulator &mdash; Simulate concurrent API traffic against MongoDB
      </div>
      <div class="card-body">
        <div class="row">
          <div class="col-lg-4">
            <p style="color:var(--text2);font-size:11px">Simulates <strong>N concurrent users</strong> hitting the traversal and vector search endpoints in a tight loop, giving you live throughput and latency metrics side-by-side with the change stream feed.</p>
            <div class="row mb-2">
              <div class="col-6"><label class="field-label">Users</label>
                <select id="locustUsers" class="form-control form-control-sm">
                  <option value="5">5</option><option value="10" selected>10</option><option value="25">25</option><option value="50">50</option>
                </select></div>
              <div class="col-6"><label class="field-label">Spawn rate /s</label>
                <select id="locustSpawn" class="form-control form-control-sm">
                  <option value="2">2</option><option value="5" selected>5</option><option value="10">10</option>
                </select></div>
            </div>
            <div class="mb-2"><label class="field-label">Target endpoint</label>
              <select id="locustTarget" class="form-control form-control-sm">
                <option value="traverse">Graph Traverse ($graphLookup)</option>
                <option value="stats">Stats (read-heavy)</option>
                <option value="export">Export (serialize triples)</option>
              </select></div>
            <div style="display:flex;gap:8px;margin-top:8px">
              <button class="btn-go" id="locustStartBtn" onclick="locustStart()">&#9654; Start Load Test</button>
              <button class="btn-sec" id="locustStopBtn" onclick="locustStop()" disabled>&#9646;&#9646; Stop</button>
            </div>
            <div id="locustStatusMsg" style="font-size:11px;color:var(--text2);margin-top:6px"></div>
          </div>
          <div class="col-lg-8">
            <div class="row">
              <!-- Live metrics -->
              <div class="col-12 mb-2">
                <div style="display:flex;gap:8px;flex-wrap:wrap" id="locustMetricCards">
                  <div class="bench-cell" style="flex:1;min-width:100px"><div class="bench-val" id="lmRps">—</div><div class="bench-lbl">req/sec</div></div>
                  <div class="bench-cell" style="flex:1;min-width:100px"><div class="bench-val" id="lmP50">—</div><div class="bench-lbl">p50 ms</div></div>
                  <div class="bench-cell" style="flex:1;min-width:100px"><div class="bench-val" id="lmP95">—</div><div class="bench-lbl">p95 ms</div></div>
                  <div class="bench-cell" style="flex:1;min-width:100px"><div class="bench-val" id="lmFail" style="color:var(--red)">—</div><div class="bench-lbl">failures</div></div>
                  <div class="bench-cell" style="flex:1;min-width:100px"><div class="bench-val" id="lmTotal">—</div><div class="bench-lbl">total reqs</div></div>
                </div>
              </div>
              <!-- Side-by-side: live metrics chart + change stream -->
              <div class="col-md-6">
                <div style="font-size:11px;font-weight:600;color:var(--text2);margin-bottom:4px">Throughput over time</div>
                <canvas id="locustChart" height="120" style="width:100%;background:var(--bg);border:1px solid var(--border);border-radius:6px"></canvas>
              </div>
              <div class="col-md-6">
                <div style="font-size:11px;font-weight:600;color:var(--text2);margin-bottom:4px">Live change stream (triggered by load)</div>
                <div id="locustFeed" style="height:120px;overflow-y:auto;background:var(--bg);border:1px solid var(--border);border-radius:6px;padding:6px;font-size:10px;font-family:monospace;color:var(--text2)">
                  Start a load test to see triggered change stream events...
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>

    <div class="row">
      <div class="col-lg-4">
        <div class="card mb-3">
          <div class="card-header">Sequential Benchmark</div>
          <div class="card-body">
            <p style="color:var(--text2);font-size:11px">Insert, Export, Import round-trip for N synthetic triples.</p>
            <div class="mb-3"><label class="field-label">Triple Count</label>
              <select id="bSeqN" class="form-control form-control-sm">
                <option value="1000">1,000</option><option value="5000" selected>5,000</option>
                <option value="10000">10,000</option><option value="50000">50,000</option>
              </select></div>
            <button class="btn-go" id="bSeqBtn" onclick="doBenchSeq()">Run Sequential</button>
            <span id="bSeqStatus" style="font-size:11px;color:var(--text2);margin-left:8px"></span>
          </div>
        </div>
        <div class="card mb-3">
          <div class="card-header">Parallel Insert &mdash; Data Fabric Loader</div>
          <div class="card-body">
            <p style="color:var(--text2);font-size:11px">Parallel bulk insert across N workers &mdash; directly addresses data fabric parallel loading requirements.</p>
            <div class="mb-2"><label class="field-label">Total Triples</label>
              <select id="bParN" class="form-control form-control-sm">
                <option value="10000" selected>10,000</option><option value="50000">50,000</option>
                <option value="100000">100,000</option><option value="200000">200,000</option>
              </select></div>
            <div class="mb-3"><label class="field-label">Workers</label>
              <select id="bParW" class="form-control form-control-sm">
                <option value="2">2</option><option value="4" selected>4</option>
                <option value="8">8</option>
              </select></div>
            <button class="btn-go" id="bParBtn" onclick="doBenchPar()">Run Parallel</button>
            <span id="bParStatus" style="font-size:11px;color:var(--text2);margin-left:8px"></span>
          </div>
        </div>
      </div>
      <div class="col-lg-8">
        <div class="card">
          <div class="card-header">Benchmark Results</div>
          <div class="card-body" id="benchResults" style="min-height:200px;color:var(--text3)">
            Run a benchmark to see results.
          </div>
        </div>
      </div>
    </div>
  </div>

  </div><!-- tab-content -->
</div>

<script src="https://cdn.jsdelivr.net/npm/jquery@3.6.0/dist/jquery.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/bootstrap@4.6.2/dist/js/bootstrap.bundle.min.js"></script>
<script>

// ── Markdown + Typewriter renderer ───────────────────────────────────── //
// Configure marked for clean output
if (typeof marked !== 'undefined') {
  marked.setOptions({ breaks: true, gfm: true });
}

function renderMd(text) {
  if (typeof marked === 'undefined') return text.replace(/</g,'&lt;');
  try { return marked.parse(text); }
  catch(_) { return '<pre>'+text.replace(/</g,'&lt;')+'</pre>'; }
}

// Typewriter: streams rendered HTML char-by-char (DOM text nodes) at ~speed chars/ms
// We render the full markdown first, then replay the visible text fast.
var _twTimers = {};

function typewriterRender(elId, markdown, speedMs) {
  var speedMs = speedMs || 8; // ms between chars — 8ms ≈ 125 chars/sec, feels fast but visible
  var el = document.getElementById(elId);
  if (!el) return;
  // Cancel any running typewriter on this element
  if (_twTimers[elId]) { clearTimeout(_twTimers[elId]); delete _twTimers[elId]; }

  // Render full markdown to HTML
  var html = renderMd(markdown);
  // Set full HTML immediately but invisible via a hidden clone — we use it to
  // extract plain text length for the animation, then swap in the real HTML at the end.
  // For streaming feel: render full HTML but "type" it by revealing a character-count
  // overlay. Simpler approach: just set innerHTML directly and animate with a clip.

  // Actually the simplest readable approach: set the HTML, then do a fast char-by-char
  // reveal by writing into a <div> one text node at a time using a scratch walker.
  el.innerHTML = '';
  // Add cursor
  var cursor = document.createElement('span');
  cursor.className = 'tw-cursor';
  el.appendChild(cursor);

  // Extract all text from the rendered HTML in order
  var scratch = document.createElement('div');
  scratch.innerHTML = html;

  // Walk the scratch DOM, collecting (node, charIndex) pairs to replay
  var chars = []; // [{html: fullHtmlUpToThisChar}] — too expensive. Instead use text chunks.
  // Better: build a list of {text, isBold, isCode} — but that loses structure.
  // Best for this use case: insert the full HTML immediately then animate a
  // text-reveal using a ::after overlay — but that's complex cross-browser.
  //
  // Practical winner: chunk the raw markdown into ~4-char pieces, render each
  // progressively. Gives the RPG effect without breaking HTML structure mid-tag.

  var chunks = [];
  var i = 0;
  while (i < markdown.length) {
    chunks.push(markdown.substring(0, i + 4));
    i += 4;
  }
  chunks.push(markdown); // ensure final full render

  var idx = 0;
  function tick() {
    if (idx >= chunks.length) {
      // Final render — remove cursor
      el.innerHTML = renderMd(markdown);
      return;
    }
    el.innerHTML = renderMd(chunks[idx]) + '<span class="tw-cursor"></span>';
    // Auto-scroll to bottom as text arrives
    el.scrollTop = el.scrollHeight;
    idx++;
    _twTimers[elId] = setTimeout(tick, speedMs);
  }
  tick();
}

// Instant markdown render (no animation) — used for error messages etc.
function renderMarkdown(elId, markdown) {
  var el = document.getElementById(elId);
  if (!el) return;
  if (_twTimers[elId]) { clearTimeout(_twTimers[elId]); delete _twTimers[elId]; }
  el.innerHTML = renderMd(markdown);
}
function makeDraggable(el, handleEl) {
  handleEl = handleEl || el;
  var ox = 0, oy = 0, startX = 0, startY = 0;
  handleEl.addEventListener('mousedown', function(e) {
    if (e.target.classList.contains('fp-dot') || e.target.classList.contains('tour-tb-dot')) return;
    e.preventDefault();
    startX = e.clientX; startY = e.clientY;
    var rect = el.getBoundingClientRect();
    ox = rect.left; oy = rect.top;
    el.style.right = 'auto'; // clear right so left works
    el.style.left = ox + 'px'; el.style.top = oy + 'px';
    function onMove(e2) {
      var dx = e2.clientX - startX, dy = e2.clientY - startY;
      el.style.left = Math.max(0, ox + dx) + 'px';
      el.style.top  = Math.max(0, oy + dy) + 'px';
    }
    function onUp() {
      document.removeEventListener('mousemove', onMove);
      document.removeEventListener('mouseup', onUp);
    }
    document.addEventListener('mousemove', onMove);
    document.addEventListener('mouseup', onUp);
  });
}

// Make tour bar + all float panels draggable on DOM ready
document.addEventListener('DOMContentLoaded', function() {
  makeDraggable(document.getElementById('tour-bar'), document.getElementById('tour-titlebar'));
  document.querySelectorAll('.float-panel').forEach(function(fp) {
    makeDraggable(fp, fp.querySelector('.float-panel-titlebar'));
  });
});
// Also init immediately in case DOMContentLoaded already fired
(function() {
  var tb = document.getElementById('tour-bar');
  if (tb) makeDraggable(tb, document.getElementById('tour-titlebar'));
  document.querySelectorAll('.float-panel').forEach(function(fp) {
    makeDraggable(fp, fp.querySelector('.float-panel-titlebar'));
  });
})();

// ── the platform Scenario Presets ─────────────────────────────────────────── //
var GR_SCENARIOS = {
  nc_risk: {
    question: "What are the safety risks in the AeroCorp A900X wing assembly? Identify all open non-conformances and explain how they cascade up the BOM to affect the Forward Wing Box.",
    start_uri: ""
  },
  flight_critical: {
    question: "Which the platform-supplied FlightCritical parts have open non-conformances and what is their current quality gate status?",
    start_uri: ""
  },
  quality_gate: {
    question: "What quality gate issues exist in the manufacturing graphs and which downstream BOM assemblies are blocked from release?",
    start_uri: ""
  },
  regulatory: {
    question: "Which assemblies have inferred risk scores above 0.7 and are therefore at risk of regulatory escalation? List all affected parts.",
    start_uri: ""
  },
  cross_program: {
    question: "Compare the NC defect type profiles across the AeroCorp, MotoGroup, and AutoForce manufacturing graphs. Which program has the most critical open issues?",
    start_uri: ""
  },
  titanium_parts: {
    question: "Find all structural components made of Ti-6Al-4V titanium alloy. Are any of them associated with open non-conformances or HOLD quality gates?",
    start_uri: ""
  },
};

var AG_SCENARIOS = {
  nc_cascade: "Trace the quality risk from the AeroCorp A900X wing spar non-conformance all the way up through the BOM hierarchy to the top-level assembly. What is the full impact scope?",
  release_decision: "Is the Forward Wing Box safe to release to production? Check all connected NCs, traverse the BOM for any quality gate holds, look up inferred risk scores, and give me a go/no-go recommendation with evidence.",
  quality_hold: "Which manufacturing plants currently have quality gates on HOLD? For each one, find the root cause NCs and explain what PartVault objects triggered the hold.",
  cross_program: "Compare the NC severity and inferred risk score profiles across all three manufacturing graphs (AeroCorp, MotoGroup, AutoForce). Rank them by risk and identify the single most critical open issue across all programs.",
  impact_tree: "If we had to quarantine the Wing Spar Assembly due to a critical defect, which assemblies up and down the BOM would be affected? Traverse the full impact tree and list every part at risk.",
  material_check: "Find all structural parts with material Ti-6Al-4V across all manufacturing graphs. For each one, check if there are any associated non-conformances or quality gate issues.",
};

function applyGrScenario() {
  var sel = document.getElementById('grScenario').value;
  if (!sel || sel === 'custom') return;
  var s = GR_SCENARIOS[sel];
  if (!s) return;
  document.getElementById('grQuestion').value = s.question;
  if (s.start_uri) {
    var el = document.getElementById('grStartUri');
    if (el) {
      for (var i = 0; i < el.options.length; i++) {
        if (el.options[i].value.indexOf(s.start_uri) >= 0) {
          el.selectedIndex = i; break;
        }
      }
    }
  } else {
    var el2 = document.getElementById('grStartUri');
    if (el2) el2.selectedIndex = 0;
  }
}

function applyAgScenario() {
  var sel = document.getElementById('agScenario').value;
  if (!sel || sel === 'custom') return;
  var msg = AG_SCENARIOS[sel];
  if (msg) document.getElementById('agMsg').value = msg;
}

// ── Tour System ──────────────────────────────────────────────────────── //
var TOUR_STEPS = [
  {step:1, title:'The the platform × MongoDB Partnership', tab:'tabOverview',
   narrative:'Manufacturing Intelligence Platform runs one of the world\'s most complex manufacturing ecosystems. This POC shows how MongoDB Atlas acts as the intelligent data layer alongside KGStudio — giving the platform a single Atlas cluster that handles RDF triple storage, native graph traversal, and AI-ready vector search. No separate graph DB, vector DB, or triple store needed.',
   why:'MongoDB Atlas is an AWS/Azure/GCP ecosystem partner whose operational maturity, hybrid deployment, and developer-first API align with the platform\' cloud strategy. This is not just a technical fit — it\'s an ecosystem partnership that reduces infrastructure complexity and accelerates time-to-value for the platform knowledge graph initiatives.'},
  {step:2, title:'Document Model vs Relational', tab:'tabOverview',
   narrative:'MongoDB stores each the platform graph node as a rich document: label, types, properties, BOM connections, and a 1024-dimension VoyageAI embedding — all in one read. Compare this to the PartVault/relational shape that needs 3 tables and 2 JOINs to retrieve the same part.',
   why:'The document model eliminates impedance mismatch between the platform\' PLM data and the knowledge graph layer. One read returns the full node with all relationships and its embedding vector — enabling both $graphLookup BOM traversal and $vectorSearch semantic retrieval on the same collection without any data transformation layer.'},
  {step:3, title:'Bidirectional KGS Sync', tab:'tabPersist',
   narrative:'The Persistence tab demonstrates production-grade bidirectional RDF sync between MongoDB Atlas and KGStudio. Export serialises RDF triples as Turtle for KGS startup. Import persists KGS write-backs (inferred NCs, risk scores). Change Streams push real-time delta sync — only changed triples, with resume tokens that survive restarts.',
   why:'This is not a batch ETL — it is event-driven, idempotent, and production-safe. the platform can re-import the same graph safely. Change streams guarantee zero missed events even across KGS restarts. This is the operational bridge between the platform\' Graph Studio reasoning engine and the MongoDB persistence layer.'},
  {step:4, title:'$graphLookup BOM Traversal', tab:'tabGraph',
   narrative:'Select any the platform component node and watch MongoDB recursively traverse the full BOM hierarchy using $graphLookup — finding all connected parts within N hops. The pipeline viewer shows the exact aggregation stages. Click any node in the graph to inspect its properties.',
   why:'$graphLookup is a native MongoDB aggregation stage — no separate graph database, no Neo4j license, no custom graph engine. It follows BOM edges within the same collection, discovering reachable nodes in milliseconds. This replaces what would otherwise require a separate graph DB and doubles the infrastructure the platform needs to manage.'},
  {step:5, title:'GraphRAG: AI-Grounded in the Graph', tab:'tabGRAG',
   narrative:'GraphRAG is the centrepiece: it combines $vectorSearch (semantic anchor node retrieval) with $graphLookup (structural BOM expansion) to give Claude graph-aware context before generating an answer. Ask a manufacturing question and watch the 5-step pipeline execute — embedding, vector search, graph traversal, context build, LLM answer.',
   why:'Traditional RAG retrieves flat text chunks. manufacturing questions need structural answers — which parts are at risk, how far up the BOM does the NC cascade, what is the regulatory scope. GraphRAG retrieves structured graph context so the LLM can reason about relationships, not just keywords. This is the AI capability that differentiates MongoDB Atlas from a plain document store.'},
  {step:6, title:'Multi-Agent: Autonomous MongoDB Reasoning', tab:'tabAgent',
   narrative:'Claude autonomously selects and calls MongoDB tools — $graphLookup, $vectorSearch, point lookups, filtered NC finds — deciding which operations to run and in what order to answer a complex manufacturing question. Watch the tool call trace to see exactly how the agent reasons across the graph.',
   why:'A multi-agent system powered by MongoDB tools enables autonomous investigation of complex the platform quality and supply chain questions — without engineering a custom query pipeline. The agent plans its own investigation, traverses BOM hierarchies, searches for related NCs, and synthesises a grounded recommendation. This is the path to AI-assisted industrial PLM and quality management.'},
  {step:7, title:'Enterprise Scale for the platform Data Fabric', tab:'tabBench',
   narrative:'Run parallel bulk inserts across multiple workers to benchmark MongoDB Atlas throughput for the platform data fabric loading. This directly addresses the parallel ingestion requirement for PLM data from PartVault and OpCore — millions of triples, multiple concurrent sources.',
   why:'the platform\' data fabric requires parallel ingestion of millions of RDF triples from PartVault, OpCore, NX, and supplier systems. MongoDB handles this natively with ordered=false bulk writes and connection pooling. The benchmark proves Atlas can sustain the throughput needed for enterprise-scale industrial PLM data loading without custom ingestion infrastructure.'},
];

function tourGetStep(){return parseInt(localStorage.getItem('tourStep')||'0',10)}
function tourStart(){localStorage.setItem('tourStep','1');tourRender()}
function tourExit(){localStorage.removeItem('tourStep');document.getElementById('tour-bar').classList.remove('active');var ex=document.getElementById('tour-extra');ex.classList.remove('active');ex.innerHTML=''}

// ── Easter egg: MongoDB Remembers ───────────────────────────────────────
(function(){
  var clicks=0,timer=null;
  document.getElementById('eggTrigger').addEventListener('click',function(){
    clicks++;
    clearTimeout(timer);
    if(clicks>=3){
      clicks=0;
      openEgg();
    } else {
      timer=setTimeout(function(){clicks=0;},700);
    }
  });
})();

function openEgg(){
  var p=document.getElementById('eggPanel');
  p.style.display='block';
  loadEgg();
}
function closeEgg(){document.getElementById('eggPanel').style.display='none';}

function resetEggMemory(){
  if(!confirm('Reset all session memory in MongoDB?')) return;
  fetch('/api/memory/reset',{method:'POST'})
    .then(function(){loadEgg();});
}

function loadEgg(){
  var body=document.getElementById('eggBody');
  body.innerHTML='<div style="color:var(--text3);text-align:center;padding:24px 0">Loading memory\u2026</div>';
  fetch('/api/memory').then(function(r){return r.json();}).then(function(d){
    if(d.error){body.innerHTML='<div style="color:#f07070;padding:12px">'+d.error+'</div>';return;}
    var html='';

    // Stats row
    html+='<div style="display:flex;gap:16px;margin-bottom:14px">';
    html+=eggStat('Queries logged',d.total_queries,'#4fc08d');
    html+=eggStat('Edge events',d.total_edge_events,'#4a9cf5');
    html+='</div>';

    // Hot paths
    html+='<div style="margin-bottom:14px">';
    html+='<div style="font-weight:600;color:#e2e8f0;margin-bottom:8px;font-size:11px;text-transform:uppercase;letter-spacing:.07em">&#x1f525; Hot Traversal Paths</div>';
    if(d.hot_paths && d.hot_paths.length){
      var maxC=d.hot_paths[0].count||1;
      d.hot_paths.forEach(function(p){
        var pct=Math.round((p.count/maxC)*100);
        html+='<div style="margin-bottom:7px">';
        html+='<div style="display:flex;justify-content:space-between;font-size:11px;color:#c8d5e8;margin-bottom:3px">';
        html+='<span style="max-width:78%;overflow:hidden;white-space:nowrap;text-overflow:ellipsis">';
        html+='<span style="color:#4fc08d;font-weight:600">'+esc(p.from_short)+'</span>';
        html+=' <span style="color:#8899aa">&#8594;</span> ';
        html+='<span style="color:#8899aa;font-style:italic">'+esc(p.pred_short)+'</span>';
        html+=' <span style="color:#7eb8f7">'+esc(p.to_short)+'</span>';
        html+='</span>';
        html+='<span style="color:#8899aa;font-size:10px">'+p.count+'x</span>';
        html+='</div>';
        html+='<div style="background:rgba(255,255,255,.07);border-radius:3px;height:4px">';
        html+='<div style="background:#0d7d4d;width:'+pct+'%;height:100%;border-radius:3px;transition:width .4s"></div>';
        html+='</div></div>';
      });
    } else {
      html+='<div style="color:#8899aa;font-size:11px">No traversals logged yet. Run a Graph Explorer or GraphRAG query first.</div>';
    }
    html+='</div>';

    // Top anchor nodes
    if(d.hot_anchors && d.hot_anchors.length){
      html+='<div style="margin-bottom:14px">';
      html+='<div style="font-weight:600;color:#e2e8f0;margin-bottom:8px;font-size:11px;text-transform:uppercase;letter-spacing:.07em">&#x1f4cd; Most Queried Nodes</div>';
      html+='<div style="display:flex;flex-wrap:wrap;gap:6px">';
      d.hot_anchors.forEach(function(a){
        html+='<span style="background:rgba(74,156,245,.15);border:1px solid rgba(74,156,245,.35);border-radius:12px;padding:3px 10px;font-size:11px;color:#7eb8f7">';
        html+=esc(a.label)+' <span style="color:#8899aa">'+a.queries+'q</span></span>';
      });
      html+='</div></div>';
    }

    // Recent queries
    if(d.recent_queries && d.recent_queries.length){
      html+='<div style="margin-bottom:14px">';
      html+='<div style="font-weight:600;color:#e2e8f0;margin-bottom:8px;font-size:11px;text-transform:uppercase;letter-spacing:.07em">&#x1f552; Recent Queries</div>';
      d.recent_queries.forEach(function(q){
        if(q.question==='[graph-explorer]') return;
        html+='<div style="margin-bottom:6px;padding:7px 10px;background:rgba(255,255,255,.05);border-radius:6px;border-left:2px solid rgba(13,125,77,.6)">';
        html+='<div style="color:#e2e8f0;font-size:11px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis">'+esc(q.question)+'</div>';
        html+='<div style="color:#8899aa;font-size:10px;margin-top:3px">';
        if(q.anchor_short) html+='anchor: <span style="color:#c8d5e8">'+esc(q.anchor_short)+'</span> &bull; ';
        html+=q.graph_node_count+' nodes &bull; '+q.elapsed_ms+'ms';
        html+='</div></div>';
      });
      html+='</div>';
    }

    // Query cache stats
    html+='<div style="margin-bottom:14px;padding:10px 12px;background:rgba(255,255,255,.04);border-radius:8px;border:1px solid rgba(255,255,255,.08)">';
    html+='<div style="font-weight:600;color:#e2e8f0;margin-bottom:6px;font-size:11px;text-transform:uppercase;letter-spacing:.07em">&#x26A1; In-Process Query Cache</div>';
    html+='<div style="font-size:11px;color:#c8d5e8;line-height:1.7">';
    html+='VoyageAI embeddings are cached in-process. Exact query matches return instantly (embed_ms: 0). ';
    html+='Fuzzy token matches (Jaccard &ge; 55%) also skip the API call and show a &#x26A1; badge in the UI. ';
    html+='Cache resets on server restart.';
    html+='</div>';
    html+='</div>';

    // Teaser line
    html+='<div style="padding:9px 12px;background:rgba(13,125,77,.1);border:1px solid rgba(13,125,77,.3);border-radius:8px;font-size:11px;color:#a8bbc8;line-height:1.6">';
    html+='&#x1f4a1; <strong style="color:#e2e8f0">What this could become:</strong> ';
    html+='role-aware path filtering, recommended next queries, cross-session knowledge accumulation, ';
    html+='and a personalised graph view based on what <em>your</em> engineers actually look at. ';
    html+='Try <strong style="color:#4fc08d">Story Mode</strong> at <code style="background:rgba(255,255,255,.08);padding:1px 5px;border-radius:3px">/story</code> for a guided walkthrough. ';
    html+='All powered by MongoDB — same cluster, same collections, zero new infra.';
    html+='</div>';

    body.innerHTML=html;
  }).catch(function(e){
    body.innerHTML='<div style="color:#f07070;padding:12px">'+e+'</div>';
  });
}

function eggStat(label,val,color){
  return '<div style="flex:1;background:rgba(255,255,255,.07);border-radius:8px;padding:10px 14px;border:1px solid rgba(255,255,255,.1);text-align:center">'
    +'<div style="font-size:22px;font-weight:700;color:'+color+'">'+val+'</div>'
    +'<div style="font-size:10px;color:#8899aa;margin-top:2px">'+label+'</div>'
    +'</div>';
}
function esc(s){var d=document.createElement('div');d.textContent=s||'';return d.innerHTML;}
function tourPrev(){var c=tourGetStep();if(c<=1)return;localStorage.setItem('tourStep',String(c-1));tourRender()}
function tourNext(){var c=tourGetStep();if(c>=TOUR_STEPS.length){tourExit();return}localStorage.setItem('tourStep',String(c+1));tourRender()}
function tourGoTo(n){if(n<1||n>TOUR_STEPS.length)return;localStorage.setItem('tourStep',String(n));tourRender()}
function tourBuildNav(cs){var nav=document.getElementById('tour-step-nav');if(!nav)return;var h='';for(var i=0;i<TOUR_STEPS.length;i++){var cls='sn';if(i+1===cs)cls+=' active';h+='<span class="'+cls+'" onclick="tourGoTo('+(i+1)+')" title="'+TOUR_STEPS[i].title+'">'+(i+1)+'</span>'}nav.innerHTML=h}
function tourRender(){
  var step=tourGetStep();if(step<1||step>TOUR_STEPS.length){tourExit();return}
  var s=TOUR_STEPS[step-1];
  var bar=document.getElementById('tour-bar');bar.classList.add('active');
  document.getElementById('tour-step-ind').textContent='Step '+s.step+' of '+TOUR_STEPS.length+' \u2014 '+s.title;
  var wt=document.getElementById('tour-window-title');if(wt)wt.textContent='Step '+s.step+' — '+s.title;
  tourBuildNav(step);
  document.getElementById('tour-narrative').textContent=s.narrative;
  document.getElementById('tour-why-body').textContent=s.why;
  document.getElementById('tour-why-body').classList.remove('open');
  document.getElementById('tour-prev').style.display=step>1?'':'none';
  document.getElementById('tour-next').textContent=step<TOUR_STEPS.length?'Next \u2192':'Finish';
  if(step>=TOUR_STEPS.length){document.getElementById('tour-next').onclick=tourExit}else{document.getElementById('tour-next').onclick=tourNext}
  // Switch to the correct tab
  if(s.tab){var tabLink=document.querySelector('a[href="#'+s.tab+'"]');if(tabLink)tabLink.click()}
  var extra=document.getElementById('tour-extra');extra.innerHTML='';extra.classList.remove('active');
}
(function(){var step=tourGetStep();if(step>=1)setTimeout(tourRender,300)})();


// ── Cytoscape init ────────────────────────────────────────────────────── //
// Layout config: single place to tune Dagre (hierarchy) vs Cose (force-directed). Easy to debug.
// Dagre requires: cytoscape, dagre (cdn dagre.min.js), cytoscape-dagre (load order above). If Dagre fails, Cose is used.
var GRAPH_LAYOUT_CONFIG = {
  useDagre: true,
  dagre: {
    name: 'dagre',
    rankDir: 'TB',
    fit: true,
    padding: 40,
    nodeSep: 60,
    rankSep: 100,
    animate: true,
    animationDuration: 400
  },
  cose: {
    name: 'cose',
    animate: true,
    animationDuration: 500,
    nodeRepulsion: 12000,
    idealEdgeLength: 100,
    padding: 30
  }
};

function runGraphLayout(cyInstance, preferDagre) {
  if (!cyInstance || cyInstance.destroyed()) return;
  var useDagre = preferDagre !== false && GRAPH_LAYOUT_CONFIG.useDagre;
  var opts = useDagre ? GRAPH_LAYOUT_CONFIG.dagre : GRAPH_LAYOUT_CONFIG.cose;
  try {
    cyInstance.layout(opts).run();
    return useDagre ? 'dagre' : 'cose';
  } catch (e) {
    if (useDagre) {
      console.warn('Graph layout: Dagre failed, using Cose.', e.message);
      cyInstance.layout(GRAPH_LAYOUT_CONFIG.cose).run();
      return 'cose';
    }
    throw e;
  }
}

let cy = null, grCy = null;

function initCy(containerId) {
  var isDark = document.documentElement.getAttribute('data-theme') === 'dark';
  var labelColor = isDark ? '#8b949e' : '#1f2933';
  var borderColor = isDark ? '#30363d' : '#1f2933';
  var edgeColor = isDark ? '#484f58' : '#52606d';
  var textBg = isDark ? '#0d1117' : '#ffffff';
  return cytoscape({
    container: document.getElementById(containerId),
    style: [
      { selector: 'node', style: {
          'background-color': 'data(color)',
          'label': 'data(label)',
          'color': labelColor,
          'font-size': '14px',
          'font-weight': '600',
          'text-valign': 'bottom',
          'text-halign': 'center',
          'text-margin-y': '8px',
          'text-max-width': '100px',
          'text-wrap': 'wrap',
          'text-justification': 'center',
          'width': '52px',
          'height': '52px',
          'border-width': '2px',
          'border-color': borderColor,
          'text-background-color': textBg,
          'text-background-opacity': 0.9,
          'text-background-padding': '3px',
          'text-background-shape': 'round-rectangle',
        }
      },
      { selector: 'node:selected', style: { 'border-color': '#0969da', 'border-width': '3px' } },
      { selector: 'edge', style: {
          'line-color': edgeColor,
          'target-arrow-color': edgeColor,
          'target-arrow-shape': 'triangle',
          'curve-style': 'bezier',
          'label': 'data(label)',
          'font-size': '11px',
          'font-weight': '600',
          'color': labelColor,
          'text-rotation': 'autorotate',
          'text-background-color': textBg,
          'text-background-opacity': 0.95,
          'text-background-padding': '2px',
          'width': 2,
        }
      },
      { selector: 'edge.hot-1', style: { 'line-color': '#e6a817', 'target-arrow-color': '#e6a817', 'width': 3 } },
      { selector: 'edge.hot-2', style: { 'line-color': '#e07b30', 'target-arrow-color': '#e07b30', 'width': 4 } },
      { selector: 'edge.hot-3', style: { 'line-color': '#d63e3e', 'target-arrow-color': '#d63e3e', 'width': 6 } },
    ],
    layout: { name: 'cose', animate: false, padding: 30,
              nodeRepulsion: 12000, edgeElasticity: 120 },
  });
}

// ── Startup ───────────────────────────────────────────────────────────── //

// Overlay hot traversal paths on a Cytoscape instance (from memory layer)
function applyHotPaths(cyInst) {
  if (!cyInst) return;
  fetch('/api/memory').then(r => r.json()).then(d => {
    if (!d.hot_paths || !d.hot_paths.length) return;
    const maxCount = d.hot_paths[0].count || 1;
    d.hot_paths.forEach(p => {
      const tier = p.count / maxCount > 0.66 ? 'hot-3'
                 : p.count / maxCount > 0.33 ? 'hot-2'
                 : 'hot-1';
      // match edges by source/target URI in node data
      cyInst.edges().forEach(e => {
        const src = e.source().data('uri') || '';
        const tgt = e.target().data('uri') || '';
        if ((src === p.from || src.endsWith(p.from_short)) &&
            (tgt === p.to   || tgt.endsWith(p.to_short))) {
          e.addClass(tier);
        }
      });
    });
  }).catch(() => {});
}
function loadStats() {
  fetch('/api/stats').then(r => r.json()).then(d => {
    document.getElementById('dbStatus').innerHTML =
      '<span class="dot dot-ok"></span>Atlas connected';
    document.getElementById('voyageStatus').innerHTML =
      d.voyage_ok
        ? '<span class="dot dot-ok"></span>VoyageAI'
        : '<span class="dot dot-err"></span>VoyageAI';
    document.getElementById('llmStatus').innerHTML =
      d.llm_ok
        ? '<span class="dot dot-ok"></span>Claude'
        : '<span class="dot dot-err"></span>Claude';
    const total = (d.graphs || []).reduce((s,r) => s + r.total, 0);
    document.getElementById('graphStats').textContent =
      (d.graphs||[]).length + ' graphs \xB7 ' + total.toLocaleString() + ' triples \xB7 ' + d.n_nodes + ' nodes';
    const graphs = (d.graphs || []).map(r => r.graphId);
    ['expGraphId','simGraph'].forEach(id => {
      const el = document.getElementById(id);
      if (!el) return;
      el.innerHTML = '';
      graphs.forEach(g => { const o = document.createElement('option'); o.value = o.text = g; el.appendChild(o); });
    });
  }).catch(() => {
    document.getElementById('dbStatus').innerHTML = '<span class="dot dot-err"></span>DB error';
  });
}

function loadNodes() {
  fetch('/api/graph/nodes').then(r => r.json()).then(nodes => {
    const grOpts = ['<option value="">Auto (semantic anchor)</option>'];
    const gxOpts = [];
    nodes.forEach(n => {
      const label = (n.label || n.uri.split('/').pop()).substring(0, 60);
      const opt = `<option value="${n.uri}">[${n.graphId}] ${label}</option>`;
      grOpts.push(opt);
      gxOpts.push(opt);
    });
    document.getElementById('grStartUri').innerHTML = grOpts.join('');
    document.getElementById('gxUri').innerHTML = gxOpts.join('');
  });
}

function loadExamples() {
  fetch('/api/graphrag/examples').then(function(r){return r.json()}).then(function(qs) {
    var el = document.getElementById('grExamples');
    el.innerHTML = qs.map(function(q){
      return '<div style="cursor:pointer;padding:4px 0;border-bottom:1px solid #d1d9e0;color:var(--text2);transition:color .15s" onmouseover="this.style.color=\'var(--purple)\'" onmouseout="this.style.color=\'var(--text2)\'" onclick="setQuestion(this.dataset.q)" data-q="'+q.replace(/"/g,'&quot;')+'">'+q+'</div>';
    }).join('');
  });
}

loadStats();
loadNodes();
loadExamples();

function setQuestion(q) {
  document.getElementById('grQuestion').value = q;
}

// ── Tab 2: Persistence ────────────────────────────────────────────────── //
let _expRdf = '';

// ── Persistence activity log helpers ─────────────────────────────────── //
function _persistLog(panelId, dotId, msg, color) {
  color = color || 'var(--text2)';
  var panel = document.getElementById(panelId);
  if (!panel) return;
  // Clear placeholder on first real entry
  if (panel.querySelector('span[style*="italic"]')) panel.innerHTML = '';
  var ts = new Date().toISOString().split('T')[1].slice(0,8);
  panel.insertAdjacentHTML('beforeend',
    '<div style="color:'+color+'"><span style="color:var(--text3)">'+ts+'</span> '+msg+'</div>');
  panel.scrollTop = panel.scrollHeight;
  // Mirror to live sync feed too
  var feed = document.getElementById('syncFeed');
  if (feed) {
    var first = feed.querySelector('.feed-item');
    if (first && first.textContent.includes('Waiting')) first.remove();
    feed.insertAdjacentHTML('afterbegin',
      '<div class="feed-item" style="border-left:2px solid rgba(88,166,255,.35);padding-left:8px">'+
      '<span style="color:var(--blue);font-size:10px;font-weight:600">[Persist]</span> '+
      '<span style="color:'+color+';font-size:11px"> '+msg+'</span>'+
      '<span style="color:var(--text3);font-size:10px;margin-left:6px">'+ts+'</span></div>');
  }
  // Animate dot
  var dot = document.getElementById(dotId);
  if (dot) { dot.style.display='inline-block'; dot.className='dot dot-ok'; }
}
function _persistDone(dotId) {
  var dot = document.getElementById(dotId);
  if (dot) dot.className = 'dot dot-ok';
}

async function doExport() {
  const btn = document.getElementById('expBtn');
  if (btn) btn.disabled = true;
  document.getElementById('expStatus').innerHTML = '<span class="spin"></span>';
  document.getElementById('expOutput').textContent = 'Exporting…';
  const graphId = document.getElementById('expGraphId').value;
  const format  = document.getElementById('expFormat').value;

  // ── Live activity log ─────────────────────────────────────────────── //
  var panel = document.getElementById('expActivity');
  if (panel) panel.innerHTML = '';
  _persistLog('expActivity','expActDot','🔵 Connecting to MongoDB Atlas…','var(--text2)');
  await new Promise(r=>setTimeout(r,180));
  _persistLog('expActivity','expActDot','🔵 Querying <code style="color:var(--purple)">graph_triples</code> · graph_id: <strong>'+graphId+'</strong>','var(--text2)');
  await new Promise(r=>setTimeout(r,160));
  _persistLog('expActivity','expActDot','🔵 Cursor open — reading triples…','var(--text2)');

  const body = { graph_id: graphId, format: format };
  try {
    const r = await fetch('/api/export', { method:'POST',
      headers:{'Content-Type':'application/json'}, body: JSON.stringify(body) });
    const d = await r.json();
    if (d.error) {
      document.getElementById('expOutput').textContent = 'Error: ' + d.error;
      _persistLog('expActivity','expActDot','🔴 Error: '+d.error,'var(--red)');
      return;
    }
    _expRdf = d.rdf;
    document.getElementById('expOutput').textContent = d.rdf;
    document.getElementById('expCount').textContent = d.stats.triple_count.toLocaleString();
    document.getElementById('expMs').textContent    = d.stats.elapsed_ms;
    document.getElementById('expRps').textContent   = d.stats.rate_per_sec.toLocaleString();
    document.getElementById('expStatus').innerHTML  = '<span style="color:var(--green)">✓</span>';
    _persistLog('expActivity','expActDot',
      '🔵 Serializing <strong>'+d.stats.triple_count.toLocaleString()+'</strong> triples → '+format+'…','var(--text2)');
    await new Promise(r=>setTimeout(r,120));
    _persistLog('expActivity','expActDot',
      '🟢 Done — <strong style="color:var(--green)">'+d.stats.triple_count.toLocaleString()+' triples</strong> · '+
      d.stats.elapsed_ms+'ms · '+d.stats.rate_per_sec.toLocaleString()+'/s','var(--green)');
    _persistDone('expActDot');
  } catch(e) {
    document.getElementById('expOutput').textContent = 'Error: ' + e.message;
    _persistLog('expActivity','expActDot','🔴 Error: '+e.message,'var(--red)');
  }
  if (btn) btn.disabled = false;
}

function downloadExport() {
  if (!_expRdf) return;
  const ext = {turtle:'ttl',nt:'nt','json-ld':'jsonld',xml:'rdf'};
  const fmt = document.getElementById('expFormat').value;
  const blob = new Blob([_expRdf], {type:'text/plain'});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = document.getElementById('expGraphId').value + '.' + (ext[fmt]||'ttl');
  a.click();
}

function copyExport() {
  if (!_expRdf) { alert('Export a graph first.'); return; }
  navigator.clipboard.writeText(_expRdf).then(function() {
    var btn = document.getElementById('copyExpBtn');
    var orig = btn.innerHTML;
    btn.innerHTML = '&#10003; Copied!';
    btn.style.color = 'var(--green)';
    setTimeout(function(){ btn.innerHTML = orig; btn.style.color = ''; }, 2000);
  }).catch(function() {
    // Fallback for older browsers
    var ta = document.createElement('textarea');
    ta.value = _expRdf; ta.style.position='fixed'; ta.style.opacity='0';
    document.body.appendChild(ta); ta.select();
    document.execCommand('copy');
    document.body.removeChild(ta);
  });
}

async function loadSampleWriteback() {
  const r = await fetch('/api/sample-writeback');
  const d = await r.json();
  document.getElementById('impRdf').value = d.rdf;
  document.getElementById('impGraphId').value = 'aerocorp-a900x-bom';
  document.getElementById('impTenant').value = 'aerocorp';
}

async function doImport() {
  const rdf = document.getElementById('impRdf').value.trim();
  if (!rdf) { alert('Paste RDF first.'); return; }
  const btn = document.getElementById('impBtn');
  if (btn) btn.disabled = true;
  document.getElementById('impResult').innerHTML = '<span class="spin"></span> Importing…';
  const graphId = document.getElementById('impGraphId').value;
  const format  = document.getElementById('impFormat').value;

  var panel = document.getElementById('impActivity');
  if (panel) panel.innerHTML = '';
  _persistLog('impActivity','impActDot','🔵 Parsing <strong>'+format+'</strong> payload from KGS…','var(--text2)');
  await new Promise(r=>setTimeout(r,150));
  _persistLog('impActivity','impActDot','🔵 Connecting to MongoDB Atlas…','var(--text2)');
  await new Promise(r=>setTimeout(r,160));
  _persistLog('impActivity','impActDot',
    '🔵 Upserting triples into <code style="color:var(--purple)">graph_triples</code> · graph_id: <strong>'+graphId+'</strong>','var(--text2)');

  const body = { rdf, graph_id: graphId,
    tenant_id: document.getElementById('impTenant').value,
    format: format, source: 'kgs_inference' };
  try {
    const r = await fetch('/api/import', { method:'POST',
      headers:{'Content-Type':'application/json'}, body: JSON.stringify(body) });
    const d = await r.json();
    if (d.error) {
      document.getElementById('impResult').textContent = 'Error: ' + d.error;
      _persistLog('impActivity','impActDot','🔴 Error: '+d.error,'var(--red)');
      if (btn) btn.disabled = false;
      return;
    }
    document.getElementById('impResult').innerHTML = `
      <div style="color:var(--green)">✓ Import complete</div>
      <div>Parsed: <strong>${d.parsed}</strong> triples</div>
      <div>Upserted: <strong>${d.upserted}</strong> &nbsp; Modified: <strong>${d.modified}</strong></div>
      <div>Rate: <strong>${d.rate_per_sec.toLocaleString()} t/s</strong> in ${d.elapsed_ms}ms</div>`;
    _persistLog('impActivity','impActDot',
      '🔵 Bulk upsert complete — change stream notified…','var(--text2)');
    await new Promise(r=>setTimeout(r,120));
    _persistLog('impActivity','impActDot',
      '🟢 Done — <strong style="color:var(--green)">'+d.upserted+' upserted</strong> · '+
      d.modified+' modified · '+d.elapsed_ms+'ms · '+d.rate_per_sec.toLocaleString()+'/s','var(--green)');
    _persistDone('impActDot');
    loadStats();
  } catch(e) {
    document.getElementById('impResult').textContent = 'Error: ' + e.message;
    _persistLog('impActivity','impActDot','🔴 Error: '+e.message,'var(--red)');
  }
  if (btn) btn.disabled = false;
}

async function doSimulate() {
  const body = { graph_id: document.getElementById('simGraph').value };
  const r = await fetch('/api/simulate-writeback', { method:'POST',
    headers:{'Content-Type':'application/json'}, body: JSON.stringify(body) });
  const d = await r.json();
  const el = document.getElementById('simResult');
  if (d.error) { el.style.color = 'var(--red)'; el.textContent = d.error; return; }
  el.style.color = 'var(--green)';
  el.textContent = `✓ +${d.upserted} triples → ${d.simulated_part}`;
}

// Change stream SSE
const sse = new EventSource('/api/stream');
const streamEl = document.getElementById('streamStatus');
sse.onopen  = () => { streamEl.textContent='● live'; streamEl.style.color='var(--green)'; };
sse.onerror = () => { streamEl.textContent='○ reconnecting'; streamEl.style.color='var(--orange)'; };
sse.onmessage = (e) => {
  try {
    const ev = JSON.parse(e.data);
    const feed = document.getElementById('syncFeed');
    const first = feed.querySelector('.feed-item');
    if (first && first.textContent.includes('Waiting')) first.remove();
    const cls = ev.ags ? 'feed-item feed-ags' : 'feed-item';
    feed.insertAdjacentHTML('afterbegin', `
      <div class="${cls}">
        <span style="color:var(--text3);font-size:10px">${ev.op}</span>
        ${ev.ags ? '<span class="badge-ags ml-1">KGS</span>' : ''}
        <span style="color:var(--text2);margin-left:6px;font-size:10px">${ev.graph_id}</span><br>
        <span style="color:var(--blue)">${ev.s}</span>
        <span style="color:var(--text3)"> → </span>
        <span style="color:var(--orange)">${ev.p.replace('http://meridian.com/mfg/','mfg:')}</span>
        <span style="color:var(--text3)"> → </span>
        <span>${ev.o}</span>
        <span style="color:#444;font-size:10px;margin-left:6px">${(ev.ts||'').split('T')[1]?.slice(0,8)||''}</span>
      </div>`);
  } catch(_) {}
};

// ── Tab 3: Graph Explorer ─────────────────────────────────────────────── //

function gxSwitchView(view) {
  var isGraph = view === 'graph';
  document.getElementById('cyContainer').style.display      = isGraph ? '' : 'none';
  document.getElementById('gxTreeContainer').style.display  = isGraph ? 'none' : 'block';
  document.getElementById('gxGraphControls').style.display  = isGraph ? 'flex' : 'none';
  document.getElementById('gxLegend').style.display         = isGraph ? '' : 'none';
  var gBtn = document.getElementById('gxTabGraph');
  var tBtn = document.getElementById('gxTabTree');
  if (gBtn) { gBtn.style.borderBottomColor = isGraph ? 'var(--blue)' : 'transparent'; gBtn.style.color = isGraph ? 'var(--blue)' : 'var(--text3)'; }
  if (tBtn) { tBtn.style.borderBottomColor = isGraph ? 'transparent' : 'var(--blue)'; tBtn.style.color = isGraph ? 'var(--text3)' : 'var(--blue)'; }
  if (isGraph && cy) cy.fit(50);
}

// Node tooltip
var _ttip = document.getElementById('nodeTooltip');
function showNodeTooltip(data, x, y) {
  if (!_ttip) return;
  var types = (data.types||[]).join(', ') || '—';
  var props = Object.entries(data.properties||{}).slice(0,4).map(function(e){
    return '<div><span style="color:var(--purple);font-size:10px">'+e[0].split('/').pop()+'</span>: <span style="color:var(--text)">'+String(e[1]).substring(0,40)+'</span></div>';
  }).join('');
  _ttip.innerHTML =
    '<div style="color:var(--blue);font-weight:700;margin-bottom:4px">'+data.label+'</div>'+
    '<div style="color:var(--text3);font-size:10px;margin-bottom:4px">'+types+'</div>'+
    (props ? props : '<div style="color:var(--text3);font-size:10px">no properties</div>')+
    (data.hop != null ? '<div style="margin-top:4px;font-size:10px;color:var(--orange)">hop '+data.hop+' from root</div>' : '');
  var tw = 280, th = _ttip.offsetHeight || 120;
  var px = x + 14, py = y - 10;
  if (px + tw > window.innerWidth - 10) px = x - tw - 10;
  if (py + th > window.innerHeight - 10) py = window.innerHeight - th - 10;
  _ttip.style.left = px + 'px';
  _ttip.style.top  = py + 'px';
  _ttip.style.display = 'block';
}
function hideNodeTooltip() { if (_ttip) _ttip.style.display = 'none'; }

async function doTraverse() {
  const uri   = document.getElementById('gxUri').value;
  const depth = document.getElementById('gxDepth').value;
  if (!uri) return;
  document.getElementById('gxStatus').innerHTML = '<span class="spin"></span>';
  document.getElementById('gxStats').textContent = '';

  // Update float panel pipeline viewer
  var shortUri = '"' + uri.split('/').pop() + '"';
  ['gxPipeUri','gxPipeUri2'].forEach(function(id){ var el=document.getElementById(id); if(el) el.textContent=shortUri; });
  ['gxPipeDepth','gxPipeDepth2'].forEach(function(id){ var el=document.getElementById(id); if(el) el.textContent=depth; });
  // auto-show the float panel on first traverse
  document.getElementById('gxFloatPanel').classList.add('visible');

  try {
    const r = await fetch('/api/graph/traverse', { method:'POST',
      headers:{'Content-Type':'application/json'},
      body: JSON.stringify({ uri, max_depth: parseInt(depth) }) });
    const d = await r.json();
    if (d.error) { document.getElementById('gxStatus').textContent = d.error; return; }

    // Update float panel result stats
    ['gxPipeNodes','gxPipeNodes2'].forEach(function(id){ var el=document.getElementById(id); if(el) el.textContent=d.node_count; });
    ['gxPipeEdges','gxPipeEdges2'].forEach(function(id){ var el=document.getElementById(id); if(el) el.textContent=d.edge_count; });
    ['gxPipeMs','gxPipeMs2'].forEach(function(id){ var el=document.getElementById(id); if(el) el.textContent=d.elapsed_ms; });

    // Render Cytoscape
    if (cy) { cy.destroy(); }
    cy = initCy('cyContainer');
    cy.add(d.cytoscape.nodes);
    cy.add(d.cytoscape.edges);
    var layoutUsed = runGraphLayout(cy, true);
    applyHotPaths(cy);
    // Reset to graph view and build tree
    gxSwitchView('graph');
    buildGxTreeView(d.cytoscape.nodes, d.cytoscape.edges);

    cy.on('tap', 'node', function(evt) {
      const data = evt.target.data();
      const types = (data.types||[]).join(', ') || '\u2014';
      const props = Object.entries(data.properties||{})
        .map(([k,v]) => '<div><span class="node-key">'+k.split('/').pop()+'</span>: '+v+'</div>')
        .join('');
      document.getElementById('gxDetail').innerHTML =
        '<div style="color:var(--blue);font-weight:700;margin-bottom:4px">'+data.label+'</div>'+
        '<div class="node-key">URI</div><div style="color:var(--text2);word-break:break-all;font-size:10px">'+data.uri+'</div>'+
        '<div class="node-key mt-1">Types</div><div>'+types+'</div>'+
        '<div class="node-key mt-1">Properties</div>'+(props||'<div style="color:var(--text3)">none</div>')+
        (data.hop != null ? '<div class="node-key mt-1">Hop</div><div>'+data.hop+'</div>' : '');
    });

    // Hover tooltip
    cy.on('mouseover', 'node', function(evt) {
      var pos = evt.originalEvent;
      showNodeTooltip(evt.target.data(), pos.clientX, pos.clientY);
    });
    cy.on('mouseout', 'node', hideNodeTooltip);
    cy.on('drag pan zoom', hideNodeTooltip);

    document.getElementById('gxStatus').innerHTML = '<span style="color:var(--green)">\u2713</span>';
    document.getElementById('gxStats').textContent =
      d.node_count + ' nodes \xB7 ' + d.edge_count + ' edges \xB7 ' + d.elapsed_ms + 'ms' +
      (layoutUsed === 'dagre' ? ' \xB7 Hierarchy (Dagre)' : ' \xB7 Cose');

    // Learner callout when graph is sparse
    var callout = document.getElementById('gxLearnerCallout');
    if (d.node_count <= 1) {
      callout.style.display = 'block';
      callout.className = 'mt-2 info-box blue';
      callout.innerHTML = '<div class="ib-title">What you\'re seeing</div>' +
        'Only <strong>' + d.node_count + ' node</strong> is in this traversal. ' +
        'That usually means: the start node has no connections in the graph, or some connections point to URIs that don\'t exist as documents (those edges are skipped). ' +
        'Try another <strong>Starting Node</strong> from the dropdown, or run the <strong>Persistence</strong> import to ensure the graph has nodes and edges.';
    } else {
      callout.style.display = 'none';
      callout.innerHTML = '';
    }
  } catch(e) {
    document.getElementById('gxStatus').textContent = e.message;
  }
}

function buildGxTreeView(cyNodes, cyEdges) {
  var adj = {};
  cyNodes.forEach(function(n) { adj[(n.data||n).id] = []; });
  cyEdges.forEach(function(e) {
    var ed = e.data || e;
    if (adj[ed.source]) adj[ed.source].push({pred: ed.label || ed.predicate || '', target: ed.target});
  });
  var hasIncoming = new Set(cyEdges.map(function(e){ return (e.data||e).target; }));
  var nodeMap = {};
  cyNodes.forEach(function(n) { var d = n.data||n; nodeMap[d.id] = d; });
  var roots = cyNodes.map(function(n){ return (n.data||n).id; }).filter(function(id){ return !hasIncoming.has(id); });
  var root = roots[0] || (cyNodes[0] && (cyNodes[0].data||cyNodes[0]).id);

  var TYPE_COLORS = {
    StructuralPart:'#4a90d9', Assembly:'#28a745', NonConformance:'#dc3545',
    Operation:'#fd7e14', Plant:'#6c757d', FlightCriticalPart:'#ff0055',
    SafetyCriticalAssembly:'#ff0055', QualityGate:'#9c6a00',
  };
  function typeColor(types) {
    for (var i=0; i<(types||[]).length; i++) {
      var k = types[i].split('/').pop().split('#').pop();
      if (TYPE_COLORS[k]) return TYPE_COLORS[k];
    }
    return '#8b949e';
  }
  function shortPred(pred) { return (pred||'').split('/').pop().split('#').pop().replace('mfg:',''); }

  function buildNode(nodeId, visited) {
    if (visited.has(nodeId)) return null;
    visited.add(nodeId);
    var nd = nodeMap[nodeId];
    if (!nd) return null;
    var children = adj[nodeId] || [];
    var hasChildren = children.length > 0;
    var color = typeColor(nd.types);
    var label = (nd.label || nd.short || nodeId).substring(0, 60);
    var typeLabels = (nd.types||[]).map(function(t){ return t.split('/').pop().split('#').pop(); }).join(', ');
    var props = Object.entries(nd.properties||{}).slice(0,5);

    var li = document.createElement('li');
    li.className = 'tree-li';
    var nodeDiv = document.createElement('div');
    nodeDiv.className = 'tree-node';
    var toggle = document.createElement('span');
    if (hasChildren || props.length > 0) {
      toggle.className = 'tree-toggle open';
      toggle.textContent = '\u2212';
    } else {
      toggle.className = 'tree-toggle';
      toggle.style.visibility = 'hidden';
    }
    var dot = document.createElement('span');
    dot.className = 'tree-dot';
    dot.style.background = color;
    var labelEl = document.createElement('span');
    labelEl.className = 'tree-label';
    labelEl.textContent = label;
    if (typeLabels) {
      var typeBadge = document.createElement('span');
      typeBadge.className = 'tree-types';
      typeBadge.textContent = typeLabels;
      labelEl.appendChild(typeBadge);
    }
    nodeDiv.appendChild(toggle); nodeDiv.appendChild(dot); nodeDiv.appendChild(labelEl);
    li.appendChild(nodeDiv);
    if (props.length > 0) {
      var propsDiv = document.createElement('div');
      propsDiv.className = 'tree-props open';
      props.forEach(function(entry) {
        var row = document.createElement('div');
        row.className = 'tree-prop-row';
        row.innerHTML = '<span class="tree-prop-key">'+entry[0].split('/').pop()+
          '</span>: <span class="tree-prop-val">'+String(entry[1]).substring(0,50)+'</span>';
        propsDiv.appendChild(row);
      });
      li.appendChild(propsDiv);
    }
    var childUl = null;
    if (hasChildren) {
      childUl = document.createElement('ul');
      childUl.className = 'tree-ul';
      children.forEach(function(c) {
        var childLi = buildNode(c.target, visited);
        if (childLi) {
          if (c.pred) {
            var edgeLabel = document.createElement('span');
            edgeLabel.className = 'tree-edge-label';
            edgeLabel.textContent = shortPred(c.pred);
            childLi.insertBefore(edgeLabel, childLi.firstChild);
          }
          childUl.appendChild(childLi);
        }
      });
      if (childUl.children.length > 0) li.appendChild(childUl);
    }
    if (hasChildren || props.length > 0) {
      nodeDiv.addEventListener('click', function() {
        var isOpen = toggle.classList.contains('open');
        toggle.classList.toggle('open', !isOpen);
        toggle.textContent = isOpen ? '+' : '\u2212';
        if (childUl) childUl.style.display = isOpen ? 'none' : '';
        var tp = li.querySelector('.tree-props');
        if (tp) tp.classList.toggle('open', !isOpen);
      });
    }
    return li;
  }

  var container = document.getElementById('gxTree');
  container.innerHTML = '';
  var ul = document.createElement('ul');
  ul.className = 'tree-ul';
  var visited = new Set();
  if (root) { var rootLi = buildNode(root, visited); if (rootLi) ul.appendChild(rootLi); }
  cyNodes.forEach(function(n) {
    var id = (n.data||n).id;
    if (!visited.has(id)) { var li2 = buildNode(id, visited); if (li2) ul.appendChild(li2); }
  });
  container.innerHTML = '';
  if (ul.children.length === 0) {
    container.innerHTML = '<span style="color:var(--text3);font-size:12px">No tree data. Run a traversal first.</span>';
  } else {
    container.appendChild(ul);
  }
}

// ── Tab 4: GraphRAG ───────────────────────────────────────────────────── //
var _sfTimerInt = null, _sfStepStart = 0;
function setSfStep(n, detail, state) {
  var el = document.getElementById('sf'+n);
  var dd = document.getElementById('sf'+n+'d');
  if (!el) return;
  el.className = 'sf-step' + (state === 'active' ? ' active' : state === 'done' ? ' done' : '');
  if (detail && dd) dd.textContent = detail;
  var timerEl = document.getElementById('sfTimer');
  if (state === 'active') {
    clearInterval(_sfTimerInt);
    _sfStepStart = Date.now();
    var label = (el.querySelector('.sf-label')||{}).textContent || '';
    _sfTimerInt = setInterval(function() {
      if (timerEl) timerEl.textContent = '⏱ ' + label + ' — ' + ((Date.now()-_sfStepStart)/1000).toFixed(1) + 's';
    }, 100);
  } else {
    clearInterval(_sfTimerInt);
    if (timerEl) timerEl.textContent = '';
  }
}

function resetFlow() {
  clearInterval(_sfTimerInt);
  var timerEl = document.getElementById('sfTimer');
  if (timerEl) timerEl.textContent = '';
  for (var i = 1; i <= 5; i++) {
    var el = document.getElementById('sf'+i);
    if (el) el.className = 'sf-step';
  }
}

var _grSse = null;

async function doGraphRAG() {
  const q = document.getElementById('grQuestion').value.trim();
  if (!q) { alert('Enter a question first.'); return; }

  if (_grSse) { _grSse.close(); _grSse = null; }

  const btn = document.getElementById('grBtn');
  btn.disabled = true;
  document.getElementById('grStatus').innerHTML = '<span class="spin"></span>';
  document.getElementById('grAnswer').textContent = '';
  document.getElementById('grSemantic').innerHTML = '<span class="spin"></span>';
  document.getElementById('grGraphStats').textContent = '';
  document.getElementById('grTimings').textContent = '';
  document.getElementById('grContext').textContent = '';
  resetFlow();
  setSfStep(1, q.substring(0,30)+'...', 'done');
  setSfStep(2, 'embedding...', 'active');

  const body = {
    question:  q,
    start_uri: document.getElementById('grStartUri').value || null,
    max_depth: 2,
  };

  // Use fetch + ReadableStream to consume the SSE stream
  let metaReceived = false;
  let answerBuf = '';

  try {
    const resp = await fetch('/api/graphrag/stream', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(body),
    });

    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buf = '';

    while (true) {
      const {done, value} = await reader.read();
      if (done) break;
      buf += decoder.decode(value, {stream: true});
      const lines = buf.split('\n');
      buf = lines.pop(); // keep incomplete line
      for (const line of lines) {
        if (!line.startsWith('data: ')) continue;
        let ev;
        try { ev = JSON.parse(line.slice(6)); } catch(_) { continue; }

        if (ev.type === 'progress') {
          const stepMap = {embed: 2, vector: 3, graph: 4, llm: 5};
          const n = stepMap[ev.step];
          if (n) {
            // mark previous steps done
            for (let i = 2; i < n; i++) setSfStep(i, null, 'done');
            setSfStep(n, ev.detail, 'active');
          }
        }

        else if (ev.type === 'meta') {
          metaReceived = true;
          // render graph immediately — before LLM finishes
          setSfStep(3, ev.semantic_node_count+' nodes', 'done');
          setSfStep(4, ev.graph_node_count+' nodes', 'done');
          setSfStep(5, 'streaming...', 'active');

          if (grCy) { grCy.destroy(); }
          grCy = initCy('grContainer');
          grCy.add(ev.cytoscape.nodes);
          grCy.add(ev.cytoscape.edges);
          var grLayoutUsed = runGraphLayout(grCy, true);
          applyHotPaths(grCy);
          grCy.on('mouseover', 'node', function(evt) {
            showNodeTooltip(evt.target.data(), evt.originalEvent.clientX, evt.originalEvent.clientY);
          });
          grCy.on('mouseout', 'node', hideNodeTooltip);
          grCy.on('drag pan zoom', hideNodeTooltip);
          document.getElementById('grGraphStats').textContent =
            ev.graph_node_count+' graph nodes · '+ev.semantic_node_count+' semantic · anchor: '+
            (ev.anchor_uri ? ev.anchor_uri.split('/').pop() : 'none')+
            (grLayoutUsed === 'dagre' ? ' · Hierarchy' : ' · Cose');

          const sem = ev.semantic_nodes || [];
          document.getElementById('grSemantic').innerHTML = sem.length ? sem.map(function(n) {
            var score = n.score || 0;
            return '<div class="semantic-card">'+
              '<div style="color:var(--purple);font-weight:600">'+(n.label||n.uri||'').substring(0,60)+'</div>'+
              '<div style="color:var(--text3);font-size:10px">'+(n.uri||'').split('/').pop()+'</div>'+
              '<div class="score-bar" style="width:'+Math.round(score*100)+'%"></div>'+
              '<div style="font-size:10px;color:var(--text2)">similarity: '+score.toFixed(3)+'</div>'+
            '</div>';
          }).join('') : '<div style="color:var(--text3)">No semantic matches</div>';

          document.getElementById('grContext').textContent = ev.context_preview || '';

          // Show float panel
          document.getElementById('grFloatPanel').classList.add('visible');
        }

        else if (ev.type === 'token') {
          answerBuf += ev.text;
          if (answerBuf.length % 80 < 4) {
            var el = document.getElementById('grAnswer');
            el.innerHTML = renderMd(answerBuf) + '<span class="tw-cursor"></span>';
            el.scrollTop = el.scrollHeight;
          }
        }

        else if (ev.type === 'done') {
          clearInterval(_sfTimerInt);
          var timerEl = document.getElementById('sfTimer');
          if (timerEl && ev.timings && ev.timings.llm_ms) {
            timerEl.textContent = '✓ Claude — ' + ev.timings.llm_ms + 'ms';
            timerEl.style.color = 'var(--green)';
            setTimeout(function(){if(timerEl){timerEl.textContent='';timerEl.style.color='var(--purple)';}},3000);
          }
          setSfStep(5, (ev.timings && ev.timings.llm_ms ? ev.timings.llm_ms+'ms' : ''), 'done');
          var finalAnswer = ev.answer || answerBuf;
          // Final typewriter pass on the complete answer
          typewriterRender('grAnswer', finalAnswer, 18);
          const t = ev.timings || {};
          document.getElementById('grTimings').innerHTML = Object.entries(t)
            .filter(function(e){return e[0].endsWith('_ms')})
            .map(function(e){return '<div>'+e[0].replace('_ms','')+': <strong>'+e[1]+'ms</strong></div>'}).join('');
          document.getElementById('grStatus').innerHTML = '<span style="color:var(--green)">✓</span>';
          btn.disabled = false;
        }

        else if (ev.type === 'error') {
          renderMarkdown('grAnswer', '**Error:** ' + ev.message);
          document.getElementById('grStatus').textContent = 'error';
          btn.disabled = false;
        }
      }
    }
  } catch(e) {
    renderMarkdown('grAnswer', '**Error:** ' + e.message);
    document.getElementById('grStatus').textContent = 'error';
  }
  btn.disabled = false;
}

// ── Tab 5: Agent ─────────────────────────────────────────────────────── //

function loadAgentExamples() {
  fetch('/api/agent/examples').then(function(r){return r.json()}).then(function(qs) {
    document.getElementById('agExamples').innerHTML = qs.map(function(q){
      return '<div style="cursor:pointer;padding:4px 0;border-bottom:1px solid #d1d9e0;color:var(--text2);transition:color .15s" onmouseover="this.style.color=\'var(--blue)\'" onmouseout="this.style.color=\'var(--text2)\'" onclick="document.getElementById(\'agMsg\').value=this.dataset.q" data-q="'+q.replace(/"/g,'&quot;')+'">'+q+'</div>';
    }).join('');
  });
  fetch('/api/agent/tools').then(function(r){return r.json()}).then(function(tools) {
    var TC = {traverse_bom:'var(--blue)',semantic_search:'var(--purple)',get_node:'var(--orange)',find_ncs:'var(--red)'};
    document.getElementById('agTools').innerHTML = tools.map(function(t){
      var c = TC[t.name]||'var(--text2)';
      return '<div class="tool-card" style="border-left:3px solid '+c+'">'+
        '<div class="tc-name" style="color:'+c+'">'+t.name+'</div>'+
        '<div class="tc-desc">'+t.description.substring(0,120)+'...</div>'+
        '<div class="tc-params">params: '+Object.keys(t.input_schema.properties||{}).join(', ')+'</div></div>';
    }).join('');
  });
}
loadAgentExamples();

// ── Dark mode toggle (main demo) ──────────────────────────────────── //
(function() {
  var saved = localStorage.getItem('main_theme');
  if (saved === 'dark') {
    document.documentElement.setAttribute('data-theme', 'dark');
    var btn = document.getElementById('mainThemeToggle');
    if (btn) btn.textContent = '☀️';
  }
})();

function toggleMainTheme() {
  var cur = document.documentElement.getAttribute('data-theme') || 'light';
  var next = cur === 'dark' ? 'light' : 'dark';
  if (next === 'light') {
    document.documentElement.removeAttribute('data-theme');
  } else {
    document.documentElement.setAttribute('data-theme', next);
  }
  localStorage.setItem('main_theme', next);
  document.getElementById('mainThemeToggle').textContent = next === 'dark' ? '☀️' : '🌙';
  // Update graph canvas backgrounds
  var cyBg = next === 'dark' ? '#0d1117' : '#f0f3f6';
  ['cyContainer','grContainer'].forEach(function(id) {
    var el = document.getElementById(id); if (el) el.style.background = cyBg;
  });
}

var TOOL_COLORS = {
  traverse_bom:    'var(--blue)',
  semantic_search: 'var(--purple)',
  get_node:        'var(--orange)',
  find_ncs:        'var(--red)',
};

function renderStep(step, index) {
  var color   = TOOL_COLORS[step.tool] || 'var(--text2)';
  var r       = step.result || {};
  var errMsg  = r.error ? '<div style="color:var(--red);margin-top:4px">Error: '+r.error+'</div>' : '';
  var summary = r.node_count != null ? r.node_count+' nodes returned'
              : r.result_count != null ? r.result_count+' results'
              : r.nc_count != null ? r.nc_count+' NCs found'
              : r.label ? 'label: '+r.label
              : r.error ? r.error
              : Object.keys(r).length+' fields';
  var inputStr = Object.entries(step.input || {})
    .map(function(e){return '<span style="color:var(--text2)">'+e[0]+'</span>=<span style="color:var(--text)">'+JSON.stringify(e[1])+'</span>'})
    .join(' ');

  return '<div style="border-left:3px solid '+color+';padding:8px 12px;margin-bottom:8px;background:var(--bg);border-radius:0 6px 6px 0">'+
    '<div style="display:flex;align-items:center;gap:8px;margin-bottom:4px">'+
      '<span style="color:var(--text3);font-size:10px;font-weight:600">Step '+(index+1)+'</span>'+
      '<span style="color:'+color+';font-weight:700;font-size:12px;font-family:monospace">'+step.tool+'</span>'+
    '</div>'+
    '<div style="font-size:10px;color:var(--text3);margin-bottom:4px;font-family:monospace">'+inputStr+'</div>'+
    '<div style="font-size:10px;color:var(--text2)">\u21B3 '+summary+'</div>'+
    errMsg+
  '</div>';
}

async function doAgent() {
  const msg = document.getElementById('agMsg').value.trim();
  if (!msg) { alert('Enter a message first.'); return; }

  const btn = document.getElementById('agBtn');
  btn.disabled = true;
  document.getElementById('agStatus').innerHTML = '<span class="spin"></span>';
  document.getElementById('agAnswer').textContent = '';
  document.getElementById('agStats').textContent = '';

  // Show live streaming panel
  var liveStream = document.getElementById('agLiveStream');
  var streamLog  = document.getElementById('agStreamLog');
  var liveStatus = document.getElementById('agLiveStatus');
  liveStream.style.display = 'block';
  streamLog.innerHTML = '';
  liveStatus.textContent = '';
  document.getElementById('agTrace').innerHTML = '<span style="color:var(--text3)">Waiting for tool calls…</span>';

  var TOOL_ICONS = { traverse_bom:'&#128316;', semantic_search:'&#128269;', get_node:'&#128214;', find_ncs:'&#9888;' };
  var allSteps = [];
  var answerBuf = '';

  function appendLog(html) {
    streamLog.insertAdjacentHTML('beforeend','<div>'+html+'</div>');
    streamLog.scrollTop = streamLog.scrollHeight;
  }

  try {
    const resp = await fetch('/api/agent/stream', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({message: msg}),
    });

    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buf = '';

    while (true) {
      const {done, value} = await reader.read();
      if (done) break;
      buf += decoder.decode(value, {stream: true});
      const lines = buf.split('\n');
      buf = lines.pop();
      for (const line of lines) {
        if (!line.startsWith('data: ')) continue;
        let ev;
        try { ev = JSON.parse(line.slice(6)); } catch(_) { continue; }

        if (ev.type === 'status') {
          appendLog('<span style="color:var(--blue)">&#9654; '+ev.text+'</span>');
          liveStatus.textContent = ev.text.substring(0,40);
        }

        else if (ev.type === 'tool_call') {
          var icon = TOOL_ICONS[ev.tool] || '&#9670;';
          var r2 = ev.result || {};
          var summary = r2.node_count != null ? r2.node_count+' nodes'
                      : r2.result_count != null ? r2.result_count+' results'
                      : r2.nc_count != null ? r2.nc_count+' NCs'
                      : r2.label ? r2.label
                      : r2.error ? '&#10005; '+r2.error
                      : Object.keys(r2).length+' fields';
          appendLog(icon+' <strong style="color:var(--blue)">'+ev.tool+'</strong> '
            +'<span style="color:var(--text3);font-size:10px">&#8594; '+summary+'</span>');
          allSteps.push(ev);
          // Render in trace panel live
          document.getElementById('agTrace').innerHTML = allSteps.map(function(s,i){
            return renderStep({tool:s.tool,input:s.input,result:s.result}, i);
          }).join('');
        }

        else if (ev.type === 'token') {
          answerBuf += ev.text;
          if (answerBuf.length % 80 < 4) {
            var agEl = document.getElementById('agAnswer');
            agEl.innerHTML = renderMd(answerBuf) + '<span class="tw-cursor"></span>';
            agEl.scrollTop = agEl.scrollHeight;
          }
        }

        else if (ev.type === 'done') {
          var finalAnswer = ev.answer || answerBuf;
          typewriterRender('agAnswer', finalAnswer, 18);
          appendLog('<span style="color:var(--green)">&#10003; Done — '
            +allSteps.length+' tool call'+(allSteps.length!==1?'s':'')+' in '+ev.iterations+' iteration'+(ev.iterations!==1?'s':'')+'</span>');
          liveStatus.innerHTML = '<span style="color:var(--green)">&#10003;</span>';
          document.getElementById('agStats').innerHTML =
            '<div>Iterations: <strong>'+ev.iterations+'</strong></div>'+
            '<div>Tool calls: <strong>'+allSteps.length+'</strong></div>'+
            '<div>Tools used: <strong>'+([...new Set(allSteps.map(function(s){return s.tool}))].join(', ')||'none')+'</strong></div>';
          document.getElementById('agStatus').innerHTML = '<span style="color:var(--green)">✓</span>';
          btn.disabled = false;
        }

        else if (ev.type === 'error') {
          appendLog('<span style="color:var(--red)">&#10005; '+ev.message+'</span>');
          renderMarkdown('agAnswer', '**Error:** ' + ev.message);
          document.getElementById('agStatus').textContent = 'error';
          btn.disabled = false;
        }
      }
    }
  } catch(e) {
    renderMarkdown('agAnswer', '**Error:** ' + e.message);
    document.getElementById('agStatus').textContent = 'error';
  }
  btn.disabled = false;
}

// ── Tab 6: Benchmark ──────────────────────────────────────────────────── //
async function doBenchSeq() {
  var n = parseInt(document.getElementById('bSeqN').value);
  document.getElementById('bSeqBtn').disabled = true;
  document.getElementById('bSeqStatus').innerHTML = '<span class="spin"></span> Running...';
  document.getElementById('benchResults').innerHTML = '<span style="color:var(--text3)">Running sequential benchmark...</span>';
  try {
    var r = await fetch('/api/benchmark/sequential', { method:'POST',
      headers:{'Content-Type':'application/json'}, body: JSON.stringify({n:n}) });
    var d = await r.json();
    if (d.error) { document.getElementById('benchResults').textContent = d.error; return; }
    var res = d.results;
    document.getElementById('benchResults').innerHTML =
      '<div style="font-size:12px;color:var(--text2);margin-bottom:12px">'+n.toLocaleString()+' triples \xB7 sequential</div>'+
      '<div class="bench-row">'+
      ['insert','export','import'].map(function(op){return '<div class="bench-cell"><div class="bench-val">'+(res[op].tps||0).toLocaleString()+'</div><div class="bench-lbl">'+op.toUpperCase()+' triples/sec</div><div style="font-size:10px;color:var(--text3)">'+res[op].ms+'ms total</div></div>'}).join('')+
      '</div>';
    document.getElementById('bSeqStatus').innerHTML = '<span style="color:var(--green)">\u2713 Done</span>';
  } catch(e) { document.getElementById('benchResults').textContent = e.message; }
  document.getElementById('bSeqBtn').disabled = false;
}

async function doBenchPar() {
  var n = parseInt(document.getElementById('bParN').value);
  var w = parseInt(document.getElementById('bParW').value);
  document.getElementById('bParBtn').disabled = true;
  document.getElementById('bParStatus').innerHTML = '<span class="spin"></span> Running...';
  document.getElementById('benchResults').innerHTML = '<span style="color:var(--text3)">Running parallel benchmark ('+w+' workers)...</span>';
  try {
    var r = await fetch('/api/benchmark/parallel', { method:'POST',
      headers:{'Content-Type':'application/json'}, body: JSON.stringify({n:n, workers: w}) });
    var d = await r.json();
    if (d.error) { document.getElementById('benchResults').textContent = d.error; return; }
    var workerRows = (d.per_worker || []).map(function(pw){
      return '<div class="worker-row">'+
        '<div class="worker-cell">Worker '+pw.worker+'</div>'+
        '<div class="worker-cell">'+(pw.n||0).toLocaleString()+' triples</div>'+
        '<div class="worker-cell">'+pw.ms+'ms</div>'+
        '<div class="worker-cell" style="color:var(--green)">'+(pw.tps||0).toLocaleString()+' t/s</div></div>'}).join('');
    document.getElementById('benchResults').innerHTML =
      '<div style="font-size:12px;color:var(--text2);margin-bottom:12px">'+(d.n||0).toLocaleString()+' triples \xB7 '+d.workers+' parallel workers \xB7 total '+d.total_ms+'ms</div>'+
      '<div class="bench-row">'+
        '<div class="bench-cell"><div class="bench-val">'+(d.aggregate_tps||0).toLocaleString()+'</div><div class="bench-lbl">AGGREGATE triples/sec</div><div style="font-size:10px;color:var(--text3)">'+d.workers+' workers \xD7 '+Math.round((d.n||0)/d.workers).toLocaleString()+' each</div></div>'+
        '<div class="bench-cell"><div class="bench-val">'+d.total_ms+'ms</div><div class="bench-lbl">TOTAL wall time</div><div style="font-size:10px;color:var(--text3)">parallel, not sequential sum</div></div>'+
      '</div>'+
      '<div style="margin-top:10px;font-size:11px;color:var(--text2)">Per-worker breakdown:</div>'+
      workerRows;
    document.getElementById('bParStatus').innerHTML = '<span style="color:var(--green)">\u2713 Done</span>';
  } catch(e) { document.getElementById('benchResults').textContent = e.message; }
  document.getElementById('bParBtn').disabled = false;
}
// ── Locust Load Simulator ─────────────────────────────────────────────── //
var _locustRunning = false;
var _locustTimer = null;
var _locustStats = { reqs: 0, failures: 0, latencies: [] };
var _locustChartData = [];
var _locustCanvas = null;
var _locustCtx = null;

var LOCUST_ENDPOINTS = {
  traverse: { url: '/api/graph/traverse', method: 'POST',
    bodyFn: function() { return JSON.stringify({uri:'http://meridian.com/mfg/FWD-WING-BOX-001', max_depth:1}); } },
  stats: { url: '/api/stats', method: 'GET', bodyFn: null },
  export: { url: '/api/export', method: 'POST',
    bodyFn: function() { return JSON.stringify({graph_id:'aerocorp-a900x-bom', format:'nt'}); } },
};

function locustStart() {
  if (_locustRunning) return;
  _locustRunning = true;
  _locustStats = { reqs: 0, failures: 0, latencies: [] };
  _locustChartData = [];
  document.getElementById('locustStartBtn').disabled = true;
  document.getElementById('locustStopBtn').disabled = false;
  document.getElementById('locustStatusMsg').innerHTML = '<span class="spin"></span> Load test running…';

  var users = parseInt(document.getElementById('locustUsers').value) || 10;
  var spawn = parseInt(document.getElementById('locustSpawn').value) || 5;
  var targetKey = document.getElementById('locustTarget').value;
  var ep = LOCUST_ENDPOINTS[targetKey] || LOCUST_ENDPOINTS.stats;

  _locustCanvas = document.getElementById('locustChart');
  _locustCtx = _locustCanvas ? _locustCanvas.getContext('2d') : null;

  // spawn virtual users at the spawn rate
  var activeUsers = 0;
  var spawnDone = false;
  var spawnTimer = setInterval(function() {
    if (!_locustRunning) { clearInterval(spawnTimer); return; }
    var toSpawn = Math.min(spawn, users - activeUsers);
    for (var i = 0; i < toSpawn; i++) {
      activeUsers++;
      (function spawnUser() {
        if (!_locustRunning) return;
        var t0 = performance.now();
        var opts = { method: ep.method };
        if (ep.bodyFn) opts = Object.assign(opts, { headers: {'Content-Type':'application/json'}, body: ep.bodyFn() });
        fetch(ep.url, opts).then(function(r) {
          var ms = Math.round(performance.now() - t0);
          _locustStats.reqs++;
          _locustStats.latencies.push(ms);
          if (!r.ok) _locustStats.failures++;
          // feed event
          var feed = document.getElementById('locustFeed');
          var first = feed.firstChild;
          if (first && first.textContent && first.textContent.includes('Start')) feed.innerHTML = '';
          feed.insertAdjacentHTML('afterbegin', '<div>'+ep.url.split('/').pop()+' <span style="color:var(--green)">'+ms+'ms</span></div>');
          if (feed.children.length > 30) feed.removeChild(feed.lastChild);
          setTimeout(spawnUser, 100 + Math.random() * 300);
        }).catch(function() {
          _locustStats.failures++;
          _locustStats.reqs++;
          setTimeout(spawnUser, 500);
        });
      })();
    }
    if (activeUsers >= users) { clearInterval(spawnTimer); spawnDone = true; }
  }, 1000 / spawn);

  // metrics refresh
  _locustTimer = setInterval(function() {
    if (!_locustRunning) return;
    var lats = _locustStats.latencies.slice(-200).sort(function(a,b){return a-b;});
    var p50  = lats.length ? lats[Math.floor(lats.length * 0.5)] : 0;
    var p95  = lats.length ? lats[Math.floor(lats.length * 0.95)] : 0;
    var rps  = _locustStats.reqs > 0 ? Math.round(_locustStats.reqs / ((_locustChartData.length+1) * 0.5)) : 0;
    _locustChartData.push(rps);
    if (_locustChartData.length > 60) _locustChartData.shift();

    document.getElementById('lmRps').textContent = rps;
    document.getElementById('lmP50').textContent = p50;
    document.getElementById('lmP95').textContent = p95;
    document.getElementById('lmFail').textContent = _locustStats.failures;
    document.getElementById('lmTotal').textContent = _locustStats.reqs;

    locustDrawChart();
  }, 500);
}

function locustStop() {
  _locustRunning = false;
  clearInterval(_locustTimer);
  document.getElementById('locustStartBtn').disabled = false;
  document.getElementById('locustStopBtn').disabled = true;
  document.getElementById('locustStatusMsg').innerHTML = '<span style="color:var(--text3)">Stopped. ' + _locustStats.reqs + ' total requests.</span>';
}

function locustDrawChart() {
  if (!_locustCtx || !_locustCanvas) return;
  var w = _locustCanvas.offsetWidth || 300;
  var h = _locustCanvas.offsetHeight || 120;
  _locustCanvas.width = w; _locustCanvas.height = h;
  var ctx = _locustCtx;
  ctx.clearRect(0, 0, w, h);
  // bg
  ctx.fillStyle = '#f0f3f6';
  ctx.fillRect(0, 0, w, h);
  if (_locustChartData.length < 2) return;
  var max = Math.max.apply(null, _locustChartData) || 1;
  var step = w / (_locustChartData.length - 1);
  // line
  ctx.strokeStyle = '#0d7d4d';
  ctx.lineWidth = 2;
  ctx.beginPath();
  _locustChartData.forEach(function(v, i) {
    var x = i * step;
    var y = h - (v / max) * (h - 10) - 4;
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.stroke();
  // fill
  ctx.fillStyle = 'rgba(13,125,77,.12)';
  ctx.lineTo(w, h); ctx.lineTo(0, h); ctx.closePath();
  ctx.fill();
  // label
  ctx.fillStyle = '#52606d'; ctx.font = '10px monospace';
  ctx.fillText('req/s: '+_locustChartData[_locustChartData.length-1], 4, 14);
}

// ── Guided Tour Autoplay Controller (/?autoplay=tour) ─────────────────── //
(function() {
  var params = new URLSearchParams(window.location.search);
  if (params.get('autoplay') !== 'tour') return;

  var AP_BAR_HTML = [
    '<div id="apBar" style="display:none;position:fixed;bottom:24px;left:50%;',
    'transform:translateX(-50%);z-index:99999;background:#131920;',
    'border:1.5px solid #4fc08d;border-radius:12px;padding:11px 18px;',
    'box-shadow:0 10px 40px rgba(0,0,0,.65);font-size:12px;color:#e2e8f0;',
    'min-width:380px;max-width:600px;display:flex;gap:12px;align-items:center">',
    '<span id="apDot" style="width:8px;height:8px;border-radius:50%;',
    'background:#4fc08d;flex-shrink:0;animation:apPulse 1.2s ease-in-out infinite"></span>',
    '<div style="flex:1;min-width:0">',
    '<div style="font-size:10px;font-weight:700;color:#4fc08d;text-transform:uppercase;',
    'letter-spacing:.06em;margin-bottom:2px" id="apPhase">Guided Tour</div>',
    '<div id="apMsg" style="white-space:nowrap;overflow:hidden;text-overflow:ellipsis">',
    'Starting guided tour\u2026</div></div>',
    '<div style="display:flex;gap:6px;flex-shrink:0">',
    '<button id="apPauseBtn" onclick="apTogglePause()" style="background:rgba(255,255,255,.08);',
    'border:1px solid rgba(255,255,255,.18);border-radius:5px;padding:2px 10px;',
    'font-size:11px;color:#e2e8f0;cursor:pointer">\u23f8</button>',
    '<button onclick="apStop()" style="background:rgba(248,81,73,.12);',
    'border:1px solid rgba(248,81,73,.35);border-radius:5px;padding:2px 10px;',
    'font-size:11px;color:#f07070;cursor:pointer">\u2715 Stop</button>',
    '</div></div>',
    '<style>@keyframes apPulse{0%,100%{opacity:1;transform:scale(1)}50%{opacity:.4;transform:scale(.7)}}</style>'
  ].join('');
  document.body.insertAdjacentHTML('beforeend', AP_BAR_HTML);

  var _apRunning = false;
  var _apPaused  = false;

  window.apStop = function() {
    _apRunning = false;
    var b = document.getElementById('apBar');
    if (b) b.style.display = 'none';
  };
  window.apTogglePause = function() {
    _apPaused = !_apPaused;
    var btn = document.getElementById('apPauseBtn');
    if (btn) btn.textContent = _apPaused ? '\u25b6' : '\u23f8';
    var dot = document.getElementById('apDot');
    if (dot) dot.style.animationPlayState = _apPaused ? 'paused' : 'running';
  };

  function apPhase(p) { var e = document.getElementById('apPhase'); if(e) e.textContent = p; }
  function apMsg(m)   { var e = document.getElementById('apMsg');   if(e) e.textContent = m; }

  function apDelay(ms) {
    return new Promise(function(resolve) {
      var start = Date.now();
      function tick() {
        if (!_apRunning) { resolve(); return; }
        if (_apPaused)   { setTimeout(tick, 200); return; }
        if (Date.now() - start >= ms) resolve();
        else setTimeout(tick, Math.min(200, ms - (Date.now()-start)));
      }
      tick();
    });
  }

  function apType(el, text, speed) {
    speed = speed || 42;
    return new Promise(function(resolve) {
      if (!el) { resolve(); return; }
      el.value = '';
      el.focus();
      var i = 0;
      function next() {
        if (!_apRunning) { resolve(); return; }
        if (_apPaused)   { setTimeout(next, 200); return; }
        if (i >= text.length) { resolve(); return; }
        el.value += text[i++];
        el.dispatchEvent(new Event('input', {bubbles:true}));
        var ch = text[i-1];
        var pause = (ch===',' || ch==='.') ? speed*4 : speed + Math.random()*25;
        setTimeout(next, pause);
      }
      next();
    });
  }

  function apPollUntil(check, maxMs, interval) {
    maxMs    = maxMs    || 35000;
    interval = interval || 600;
    return new Promise(function(resolve) {
      var start = Date.now();
      function tick() {
        if (!_apRunning || check() || Date.now()-start > maxMs) { resolve(); return; }
        if (_apPaused) { setTimeout(tick, 200); return; }
        setTimeout(tick, interval);
      }
      tick();
    });
  }

  function apScrollTo(el) {
    if (el) el.scrollIntoView({behavior:'smooth', block:'center'});
  }

  function apSwitchTab(tabId) {
    var link = document.querySelector('a[href="#'+tabId+'"]');
    if (link) link.click();
  }

  // ── Per-step tour actions ─────────────────────────────────────────── //

  async function tourStep1() {
    // Overview – Partnership
    apPhase('Tour Step 1 / 7 — Overview');
    apMsg('Introducing the the platform \u00d7 MongoDB partnership…');
    // Scroll to overview hero
    var overview = document.getElementById('tabOverview');
    if (overview) overview.scrollIntoView({behavior:'smooth', block:'start'});
    await apDelay(6000);
  }

  async function tourStep2() {
    // Overview – Document Model
    apPhase('Tour Step 2 / 7 — Document Model');
    apMsg('Showing the document model vs relational schema…');
    var docSection = document.querySelector('.doc-shape');
    if (docSection) apScrollTo(docSection);
    await apDelay(6000);
  }

  async function tourStep3() {
    // Persistence – Export RDF
    apPhase('Tour Step 3 / 7 — Persistence');
    apMsg('Exporting the platform RDF triples to KGStudio…');
    await apDelay(1200);

    // Make sure Export sub-tab is active
    var exportTab = document.querySelector('a[href="#pExport"]');
    if (exportTab) exportTab.click();
    await apDelay(800);

    doExport();
    apMsg('Serialising triples as Turtle — waiting for result…');

    await apPollUntil(function() {
      var st = document.getElementById('expStatus');
      return st && st.textContent && st.textContent.trim().length > 0;
    }, 18000);
    await apDelay(4000);
  }

  async function tourStep4() {
    // Graph Explorer – Pipeline viewer + traverse
    apPhase('Tour Step 4 / 7 — Graph Explorer');
    apMsg('Opening the $graphLookup pipeline viewer…');
    await apDelay(1000);

    // Show float panel
    var panel = document.getElementById('gxFloatPanel');
    if (panel) panel.classList.add('visible');
    await apDelay(3500);

    // Close float panel, then traverse (doTraverse auto-reopens it)
    if (panel) panel.classList.remove('visible');
    await apDelay(800);

    // Make sure a node is selected
    var gxUri = document.getElementById('gxUri');
    if (gxUri && !gxUri.value) {
      var firstOpt = gxUri.querySelector('option[value]:not([value=""])');
      if (firstOpt) gxUri.value = firstOpt.value;
    }

    apMsg('Running $graphLookup BOM traversal…');
    doTraverse();

    await apPollUntil(function() {
      var st = document.getElementById('gxStatus');
      return st && st.textContent && !st.querySelector('.spin') && st.textContent.trim().length > 0;
    }, 22000);
    await apDelay(1500);

    // Close the auto-opened float panel after a beat so we can see the graph
    apMsg('Inspecting traversal result — closing pipeline panel…');
    if (panel) panel.classList.remove('visible');
    await apDelay(4000);
  }

  async function tourStep5() {
    // GraphRAG – Scenario + pipeline panel + search
    apPhase('Tour Step 5 / 7 — GraphRAG');
    apMsg('Selecting the NC Risk scenario…');
    await apDelay(1000);

    var grScen = document.getElementById('grScenario');
    if (grScen) {
      grScen.value = 'nc_risk';
      grScen.dispatchEvent(new Event('change'));
    }
    await apDelay(1200);

    // Show aggregation pipeline panel
    apMsg('Opening the $vectorSearch + $graphLookup pipeline…');
    var grPanel = document.getElementById('grFloatPanel');
    if (grPanel) grPanel.classList.add('visible');
    await apDelay(3500);
    if (grPanel) grPanel.classList.remove('visible');
    await apDelay(700);

    // Type the question
    apMsg('Typing the GraphRAG question…');
    var grQ = document.getElementById('grQuestion');
    if (grQ) {
      await apType(grQ, 'titanium structural parts with open non-conformances in the wing assembly', 38);
    }
    await apDelay(800);

    apMsg('Running 6-step GraphRAG pipeline: embed \u2192 $vectorSearch \u2192 rerank \u2192 $graphLookup \u2192 Claude\u2026');
    doGraphRAG();

    await apPollUntil(function() {
      var btn = document.getElementById('grBtn');
      return btn && !btn.disabled;
    }, 45000);

    // Show pipeline panel briefly to highlight results
    if (grPanel) grPanel.classList.add('visible');
    await apDelay(3500);
    if (grPanel) grPanel.classList.remove('visible');
    await apDelay(3000);
  }

  async function tourStep6() {
    // Agent – Autonomous reasoning
    apPhase('Tour Step 6 / 7 — Multi-Agent');
    apMsg('Selecting NC Cascade investigation scenario…');
    await apDelay(1000);

    var agScen = document.getElementById('agScenario');
    if (agScen) {
      agScen.value = 'nc_cascade';
      agScen.dispatchEvent(new Event('change'));
    }
    await apDelay(1200);

    // Type the question
    apMsg('Typing the agent query…');
    var agMsgEl = document.getElementById('agMsg');
    if (agMsgEl) {
      await apType(agMsgEl,
        'Trace the AeroCorp A900X wing spar non-conformance through the full BOM. ' +
        'Identify which assemblies are at risk of quality gate holds and give me a go/no-go recommendation.',
        35);
    }
    await apDelay(900);

    apMsg('Agent running — watch it call MongoDB tools autonomously…');
    var agBtn = document.getElementById('agBtn');
    if (agBtn) {
      apScrollTo(agBtn);
      await apDelay(400);
    }
    doAgent();

    // Scroll to the trace panel while agent works
    await apDelay(1500);
    var agTrace = document.getElementById('agTrace');
    if (agTrace) apScrollTo(agTrace);

    await apPollUntil(function() {
      var btn = document.getElementById('agBtn');
      return btn && !btn.disabled;
    }, 120000);
    await apDelay(6000);
  }

  async function tourStep7() {
    // Scale – Parallel benchmark
    apPhase('Tour Step 7 / 7 — Enterprise Scale');
    apMsg('Running parallel bulk-insert benchmark…');
    await apDelay(1500);

    // Use parallel bench for the big numbers
    var bParBtn = document.getElementById('bParBtn');
    if (bParBtn) {
      apScrollTo(bParBtn);
      await apDelay(500);
    }
    doBenchPar();

    await apPollUntil(function() {
      var btn = document.getElementById('bParBtn');
      return btn && !btn.disabled;
    }, 35000);
    await apDelay(5000);
  }

  var TOUR_STEPS = [tourStep1, tourStep2, tourStep3, tourStep4, tourStep5, tourStep6, tourStep7];
  var TOUR_TABS  = ['tabOverview','tabOverview','tabPersist','tabGraph','tabGRAG','tabAgent','tabBench'];

  async function runTourAutoplay() {
    _apRunning = true;
    document.getElementById('apBar').style.display = 'flex';

    await apDelay(1200);
    tourStart();
    await apDelay(800);

    for (var i = 0; i < TOUR_STEPS.length; i++) {
      if (!_apRunning) break;

      // Switch to correct tab first
      apSwitchTab(TOUR_TABS[i]);
      await apDelay(600);

      // Run the step action
      await TOUR_STEPS[i]();
      if (!_apRunning) break;

      // Advance tour bar (except after last step)
      if (i < TOUR_STEPS.length - 1) {
        tourNext();
        await apDelay(1000);
      }
    }

    if (_apRunning) {
      apPhase('Tour complete');
      apMsg('Full demo complete! The graph is all yours. \ud83c\udf89');
      var dot = document.getElementById('apDot');
      if (dot) { dot.style.background='#4a9cf5'; dot.style.animation='none'; }
      tourExit();
      await apDelay(4000);
      window.apStop();
    }
  }

  window.addEventListener('load', function() { setTimeout(runTourAutoplay, 1500); });
})();

</script>
</body>
</html>"""


@app.route("/")
def index():
    return render_template_string(HTML)


# ── Story Mode ──────────────────────────────────────────────────────────── #

STORY_HTML = r"""<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
<meta charset="UTF-8">
<title>the platform × MongoDB — Story Mode</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/bootstrap@4.6.2/dist/css/bootstrap.min.css">
<script src="https://cdn.jsdelivr.net/npm/cytoscape@3.28.1/dist/cytoscape.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/dagre@0.8.5/dist/dagre.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/cytoscape-dagre@2.5.0/cytoscape-dagre.js"></script>
<script src="https://cdn.jsdelivr.net/npm/marked@12.0.0/marked.min.js"></script>
<style>
/* ── Dark theme (default) ── */
[data-theme="dark"]{
  --bg:#0d1117;--bg2:#161b22;--bg3:#21262d;--border:#30363d;
  --text:#e6edf3;--text2:#8b949e;--text3:#484f58;
  --blue:#58a6ff;--green:#3fb950;--yellow:#d29922;--purple:#bc8cff;
  --orange:#f0883e;--red:#f85149;--cyan:#39c5cf;
  --accent:#238636;--accent2:#1f6feb;
  --cy-bg:#0d1117;--cy-edge:#30363d;--cy-label:#8b949e;--cy-sel:#58a6ff;
}
/* ── Light theme ── */
[data-theme="light"]{
  --bg:#f6f8fa;--bg2:#ffffff;--bg3:#f0f3f6;--border:#d1d9e0;
  --text:#1f2933;--text2:#52606d;--text3:#7b8794;
  --blue:#0969da;--green:#0d7d4d;--yellow:#9c6a00;--purple:#8250df;
  --orange:#b86c00;--red:#cf222e;--cyan:#0560ae;
  --accent:#0d7d4d;--accent2:#0969da;
  --cy-bg:#f6f8fa;--cy-edge:#52606d;--cy-label:#52606d;--cy-sel:#0969da;
}
*{box-sizing:border-box;margin:0;padding:0}
body{background:var(--bg);color:var(--text);font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;font-size:14px;min-height:100vh;transition:background .2s,color .2s}

/* ── NAV ── */
.top-nav{background:var(--bg2);border-bottom:1px solid var(--border);padding:0 24px;display:flex;align-items:center;justify-content:space-between;height:52px;position:sticky;top:0;z-index:100}
.top-nav .brand{font-weight:700;font-size:15px;color:var(--blue);letter-spacing:0.3px}
.top-nav .brand span{color:var(--text2);font-weight:400}
.skip-link{font-size:11px;color:var(--text2);text-decoration:none;border:1px solid var(--border);border-radius:6px;padding:4px 10px;transition:all .15s}
.skip-link:hover{color:var(--blue);border-color:var(--blue);text-decoration:none}

/* ── CHAPTER TABS ── */
.chapter-nav{background:var(--bg2);border-bottom:1px solid var(--border);padding:0 24px;display:flex;gap:0;overflow-x:auto}
.ch-tab{display:none;align-items:center;gap:8px;padding:14px 20px;font-size:12px;font-weight:600;color:var(--text2);border-bottom:2px solid transparent;cursor:pointer;white-space:nowrap;transition:all .15s;text-transform:uppercase;letter-spacing:0.5px;background:none;border-top:none;border-left:none;border-right:none}
.ch-tab.visible{display:flex}
.ch-tab:hover{color:var(--text);background:rgba(88,166,255,.06)}
.ch-tab.active{color:var(--blue);border-bottom-color:var(--blue)}
.ch-tab.done{color:var(--green)}
.ch-tab .ch-num{width:20px;height:20px;border-radius:50%;background:var(--bg3);border:1px solid var(--border);font-size:10px;display:flex;align-items:center;justify-content:center;flex-shrink:0;transition:all .3s}
.ch-tab.active .ch-num{background:var(--accent2);border-color:var(--accent2);color:#fff}
.ch-tab.done .ch-num{background:var(--accent);border-color:var(--accent);color:#fff}
@keyframes pulse-in{0%{transform:scale(0.8);opacity:0}60%{transform:scale(1.1)}100%{transform:scale(1);opacity:1}}
.ch-tab.new-unlock{animation:pulse-in .4s ease-out forwards}

/* ── TOAST ── */
#unlockToast{position:fixed;bottom:24px;right:24px;background:var(--accent);color:#fff;padding:12px 20px;border-radius:8px;font-size:13px;font-weight:600;z-index:999;opacity:0;transform:translateY(20px);transition:all .3s;pointer-events:none}
#unlockToast.show{opacity:1;transform:translateY(0)}

/* ── CHAPTER PAGES ── */
.chapter-page{display:none;padding:32px 24px;max-width:900px;margin:0 auto;animation:fade-in .4s ease}
.chapter-page.active{display:block}
@keyframes fade-in{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:translateY(0)}}

.ch-header{margin-bottom:28px}
.ch-eyebrow{font-size:11px;color:var(--text2);text-transform:uppercase;letter-spacing:1px;font-weight:600;margin-bottom:6px}
.ch-eyebrow .ch-label{color:var(--blue)}
.ch-title{font-size:26px;font-weight:700;color:var(--text);line-height:1.3;margin-bottom:10px}
.ch-subtitle{font-size:14px;color:var(--text2);line-height:1.6}

/* ── CARDS ── */
.card-dark{background:var(--bg2);border:1px solid var(--border);border-radius:10px;overflow:hidden;margin-bottom:20px}
.card-dark .card-head{background:var(--bg3);border-bottom:1px solid var(--border);padding:10px 16px;font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:0.5px;color:var(--text2)}
.card-dark .card-body-p{padding:20px}

/* ── COMPARISON ── */
.compare-grid{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-bottom:20px}
@media(max-width:640px){.compare-grid{grid-template-columns:1fr}}
.compare-box{background:var(--bg2);border:1px solid var(--border);border-radius:8px;padding:16px}
.compare-box.bad{border-color:rgba(248,81,73,.3)}
.compare-box.good{border-color:rgba(63,185,80,.3)}
.compare-box h4{font-size:12px;font-weight:700;text-transform:uppercase;letter-spacing:0.5px;margin-bottom:12px}
.compare-box.bad h4{color:var(--red)}
.compare-box.good h4{color:var(--green)}

/* ── CODE BLOCKS ── */
.code-block{background:var(--bg);border:1px solid var(--border);border-radius:6px;padding:14px;font-family:'SF Mono','Fira Code',monospace;font-size:11px;line-height:1.7;white-space:pre;overflow-x:auto;color:var(--text)}
.code-block .kw{color:var(--purple)}.code-block .str{color:var(--orange)}.code-block .field{color:var(--blue)}.code-block .val{color:var(--green)}.code-block .comment{color:var(--text2)}
.reveal-code{overflow:hidden;transition:max-height .6s ease,opacity .5s ease;max-height:0;opacity:0}
.reveal-code.open{max-height:600px;opacity:1}

/* ── BUTTONS ── */
.btn-primary-dark{background:var(--accent2);color:#fff;border:none;padding:10px 24px;border-radius:6px;font-size:13px;font-weight:600;cursor:pointer;transition:background .15s}
.btn-primary-dark:hover{background:#388bfd}
.btn-primary-dark:disabled{background:var(--bg3);color:var(--text3);cursor:default}
.btn-outline-dark{background:transparent;color:var(--text2);border:1px solid var(--border);padding:8px 18px;border-radius:6px;font-size:12px;font-weight:600;cursor:pointer;transition:all .15s}
.btn-outline-dark:hover{border-color:var(--blue);color:var(--blue)}
.btn-unlock{background:linear-gradient(135deg,var(--accent2),var(--purple));color:#fff;border:none;padding:12px 28px;border-radius:8px;font-size:14px;font-weight:700;cursor:pointer;width:100%;margin-top:24px;transition:opacity .15s;display:flex;align-items:center;justify-content:center;gap:8px}
.btn-unlock:hover{opacity:.88}
.btn-unlock:disabled{background:var(--bg3);color:var(--text3);cursor:default}

/* ── STEP FLOW ── */
.step-flow{display:flex;align-items:center;gap:0;margin:16px 0;flex-wrap:wrap}
.sf-step{display:flex;flex-direction:column;align-items:center;min-width:80px;padding:8px;
  border-radius:6px;border:1px solid transparent;transition:border-color .2s,background .2s}
.sf-step .sf-icon{font-size:18px;margin-bottom:4px;transition:transform .2s}
.sf-step .sf-label{font-size:10px;font-weight:700;text-transform:uppercase;color:var(--text2);letter-spacing:0.5px}
.sf-step .sf-detail{font-size:9px;color:var(--text3);margin-top:2px}
.sf-step.active{border-color:var(--blue);background:rgba(88,166,255,.08);
  animation:sf-story-pulse 1.4s ease-in-out infinite}
.sf-step.active .sf-label{color:var(--blue);font-weight:800}
.sf-step.done{border-color:var(--green);background:rgba(63,185,80,.04)}
.sf-step.done .sf-label{color:var(--green)}
@keyframes sf-story-pulse{
  0%,100%{box-shadow:0 0 0 2px rgba(88,166,255,.12),0 0 10px rgba(88,166,255,.18)}
  50%{box-shadow:0 0 0 3px rgba(88,166,255,.3),0 0 18px rgba(88,166,255,.38)}}
@keyframes sf-pulse{0%,100%{transform:scale(1)}50%{transform:scale(1.25)}}
.sf-step.active .sf-icon{animation:sf-pulse .9s ease-in-out infinite}
.sf-step.done .sf-icon{transform:scale(1)}
.sf-arrow{color:var(--text3);font-size:16px;padding:0 4px;flex-shrink:0}
.sf-step-timer{font-size:10px;color:var(--blue);text-align:center;margin:-10px 0 8px;
  height:14px;font-family:'SF Mono','Fira Code',monospace}

/* ── RESULTS ── */
.result-panel{background:var(--bg2);border:1px solid var(--border);border-radius:8px;padding:16px;min-height:80px;font-size:13px;line-height:1.6;color:var(--text2)}
.result-panel.has-result{color:var(--text);border-color:var(--blue)}
.node-pill{display:inline-flex;align-items:center;gap:6px;background:var(--bg3);border:1px solid var(--border);border-radius:16px;padding:4px 10px;font-size:11px;margin:3px;color:var(--text)}
.node-pill .score{color:var(--purple);font-weight:700}

/* ── GRAPH CANVAS ── */
#storyGraphCy{width:100%;height:340px;background:var(--cy-bg);border:1px solid var(--border);border-radius:8px;transition:background .2s}

/* ── SCENARIO CARDS ── */
.scenario-card{background:var(--bg3);border:2px solid var(--border);border-radius:10px;padding:16px;cursor:pointer;transition:all .18s;position:relative;overflow:hidden}
.scenario-card:hover{border-color:var(--blue);background:rgba(88,166,255,.06);transform:translateY(-1px)}
.scenario-card.selected{border-color:var(--blue);background:rgba(88,166,255,.08)}
.scenario-card.selected::after{content:'✓';position:absolute;top:10px;right:12px;color:var(--blue);font-weight:700;font-size:14px}
.scenario-card .sc-icon{font-size:26px;margin-bottom:8px}
.scenario-card .sc-industry{font-size:10px;font-weight:700;text-transform:uppercase;letter-spacing:.6px;color:var(--text3);margin-bottom:4px}
.scenario-card .sc-title{font-size:13px;font-weight:700;color:var(--text);margin-bottom:6px;line-height:1.3}
.scenario-card .sc-desc{font-size:11px;color:var(--text2);line-height:1.5}
.scenario-card .sc-tags{margin-top:8px;display:flex;gap:4px;flex-wrap:wrap}
.scenario-card .sc-tag{background:var(--bg);border:1px solid var(--border);border-radius:3px;padding:1px 6px;font-size:9px;color:var(--text3);font-family:monospace}

/* ── STAT BOXES ── */
.stat-row{display:flex;gap:12px;margin:16px 0;flex-wrap:wrap}
.stat-dark{background:var(--bg2);border:1px solid var(--border);border-radius:8px;padding:14px 20px;text-align:center;flex:1;min-width:100px}
.stat-dark .snum{font-size:28px;font-weight:800;color:var(--blue)}
.stat-dark .slbl{font-size:10px;color:var(--text2);text-transform:uppercase;letter-spacing:0.5px;margin-top:2px}

/* ── ARCH DIAGRAM ── */
.arch-row{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin:20px 0}
@media(max-width:640px){.arch-row{grid-template-columns:1fr}}
.arch-box{background:var(--bg2);border:1px solid var(--border);border-radius:8px;padding:16px;text-align:center}
.arch-box .arch-icon{font-size:28px;margin-bottom:8px}
.arch-box .arch-label{font-size:12px;font-weight:700;color:var(--text);margin-bottom:4px}
.arch-box .arch-desc{font-size:11px;color:var(--text2);line-height:1.5}
.arch-arrow{display:flex;align-items:center;justify-content:center;font-size:24px;color:var(--text3)}

/* ── AGENT TRACE ── */
.trace-step{background:var(--bg3);border:1px solid var(--border);border-radius:6px;padding:10px 14px;margin-bottom:8px;font-size:12px}
.trace-step .tool-name{color:var(--purple);font-weight:700;font-family:monospace}
.trace-step .tool-result{color:var(--text2);margin-top:4px;font-size:11px}

/* ── TREE VIEW ── */
.tree-ul{list-style:none;padding:0;margin:0}
.tree-ul .tree-ul{padding-left:0;margin-left:22px;border-left:1.5px solid var(--border);position:relative}
.tree-li{position:relative;padding:0}
.tree-ul .tree-li::before{content:'';position:absolute;left:-22px;top:16px;width:18px;height:1.5px;background:var(--border)}
.tree-node{display:flex;align-items:flex-start;gap:8px;padding:5px 8px 5px 0;cursor:pointer;border-radius:6px;transition:background .1s;user-select:none}
.tree-node:hover{background:var(--bg3)}
.tree-toggle{width:16px;height:16px;border-radius:3px;border:1px solid var(--border);background:var(--bg3);display:flex;align-items:center;justify-content:center;font-size:9px;flex-shrink:0;margin-top:1px;color:var(--text2);transition:transform .15s}
.tree-toggle.open{background:var(--accent2);border-color:var(--accent2);color:#fff}
.tree-dot{width:10px;height:10px;border-radius:50%;flex-shrink:0;margin-top:3px;border:1.5px solid rgba(255,255,255,.25)}
.tree-label{font-size:12px;font-weight:600;color:var(--text);line-height:1.4}
.tree-types{font-size:10px;color:var(--text3);font-weight:400;margin-left:4px}
.tree-props{padding:4px 0 4px 26px;display:none}
.tree-props.open{display:block}
.tree-prop-row{font-size:11px;font-family:'SF Mono','Fira Code',monospace;padding:1px 0;line-height:1.6}
.tree-prop-key{color:var(--purple)}
.tree-prop-val{color:var(--green)}
.tree-edge-label{display:block;font-size:9px;color:var(--text3);font-family:'SF Mono','Fira Code',monospace;padding:0 0 0 4px;margin-top:2px;opacity:.7}

/* ── ANSWER ── */
.answer-box{background:var(--bg2);border:1px solid var(--green);border-radius:8px;padding:20px;line-height:1.7;font-size:13px}
.answer-box h1,.answer-box h2,.answer-box h3{color:var(--blue);margin:12px 0 6px;font-size:15px}
.answer-box strong{color:var(--text)}
.answer-box ul,.answer-box ol{padding-left:20px;margin:8px 0}
.answer-box li{margin-bottom:4px}
.answer-box code{background:var(--bg3);padding:1px 5px;border-radius:3px;font-family:monospace;font-size:11px}

/* ── LOADING SPINNER ── */
.spin{display:inline-block;width:14px;height:14px;border:2px solid var(--border);border-top-color:var(--blue);border-radius:50%;animation:spin .8s linear infinite;vertical-align:middle}
@keyframes spin{to{transform:rotate(360deg)}}

/* ── PROGRESS ── */
.progress-hint{font-size:11px;color:var(--text3);text-align:center;margin-top:28px;padding-top:20px;border-top:1px solid var(--border)}

/* ── FORM ELEMENTS ── */
textarea,select,input[type=text]{background:var(--bg)!important;color:var(--text)!important;border:1px solid var(--border)!important;font-size:13px;border-radius:6px;padding:8px 12px;width:100%;transition:border .15s;resize:vertical}
textarea:focus,select:focus,input:focus{border-color:var(--blue)!important;outline:none}
</style>
</head>
<body>

<!-- TOP NAV -->
<nav class="top-nav">
  <div class="brand">Knowledge Graph × MongoDB <span>/ Story Mode</span></div>
  <div style="display:flex;align-items:center;gap:10px">
    <button onclick="resetStory()" title="Start from Chapter 1" style="background:var(--bg3);border:1px solid var(--border);border-radius:6px;padding:4px 10px;cursor:pointer;font-size:11px;font-weight:600;color:var(--text2);transition:all .15s" onmouseover="this.style.borderColor='var(--blue)';this.style.color='var(--blue)'" onmouseout="this.style.borderColor='var(--border)';this.style.color='var(--text2)'">↺ Start over</button>
    <a href="/story?autoplay=1" title="Run full demo hands-free (good for recording)" style="background:rgba(79,192,141,.12);border:1px solid rgba(79,192,141,.4);border-radius:6px;padding:4px 10px;cursor:pointer;font-size:11px;font-weight:600;color:#4fc08d;text-decoration:none;transition:all .15s" onmouseover="this.style.background='rgba(79,192,141,.22)'" onmouseout="this.style.background='rgba(79,192,141,.12)'">▶ Autoplay</a>
    <button id="themeToggle" onclick="toggleTheme()" title="Toggle light/dark mode" style="background:var(--bg3);border:1px solid var(--border);border-radius:6px;padding:5px 10px;cursor:pointer;font-size:14px;line-height:1;color:var(--text2);transition:all .15s">🌙</button>
    <a href="/" class="skip-link">Skip to full demo →</a>
  </div>
</nav>

<!-- Story node tooltip -->
<div id="storyNodeTooltip" style="position:fixed;z-index:9990;background:var(--bg2);border:1.5px solid var(--blue);border-radius:8px;padding:10px 12px;box-shadow:0 4px 20px rgba(0,0,0,.3);font-size:11px;max-width:300px;pointer-events:none;display:none;line-height:1.6;color:var(--text)"></div>

<!-- CHAPTER TABS (fog of war — only unlocked tabs rendered) -->
<div class="chapter-nav" id="chapterNav"></div>

<!-- TOAST -->
<div id="unlockToast"></div>

<!-- ══════════════════════════════════════════════════════════════════════ -->
<!-- CHAPTER 1: THE DATA PROBLEM -->
<!-- ══════════════════════════════════════════════════════════════════════ -->
<div class="chapter-page" id="ch1Page">
  <div class="ch-header">
    <div class="ch-eyebrow"><span class="ch-label">Chapter 1</span> · The Problem</div>
    <div class="ch-title">Your parts data is trapped in tables.</div>
    <div class="ch-subtitle">the platform PartVault stores a AeroCorp wing assembly across three separate tables. To answer "what's connected to this part?" you need 2 JOINs, a schema lookup, and a migration plan every time the data model changes.</div>
  </div>

  <div class="compare-grid">
    <div class="compare-box bad">
      <h4>Relational (PartVault today)</h4>
      <div class="code-block"><span class="comment">-- 3 tables, 2 JOINs, 1 question</span>
<span class="kw">SELECT</span> p.label, r.predicate, t.label
<span class="kw">FROM</span>   <span class="field">parts</span> p
<span class="kw">JOIN</span>   <span class="field">relationships</span> r <span class="kw">ON</span> r.source = p.id
<span class="kw">JOIN</span>   <span class="field">parts</span> t        <span class="kw">ON</span> t.id = r.target
<span class="kw">WHERE</span>  p.uri = <span class="str">'urn:meridian:part:wing-spar'</span></div>
      <div style="margin-top:10px;font-size:11px;color:var(--text2)">Every relationship type = another JOIN. BOM depth of 5 = 5 self-joins.</div>
    </div>
    <div class="compare-box good">
      <h4>MongoDB document model</h4>
      <button class="btn-outline-dark" onclick="revealDoc()" id="revealBtn" style="width:100%;margin-bottom:12px">▶ See the MongoDB document</button>
      <div class="reveal-code" id="revealDoc">
        <div class="code-block"><span class="comment">// One read. Everything is here.</span>
{
  <span class="field">"uri"</span>: <span class="str">"urn:meridian:part:wing-spar"</span>,
  <span class="field">"label"</span>: <span class="str">"Wing Spar Assembly"</span>,
  <span class="field">"types"</span>: [<span class="str">"Part"</span>, <span class="str">"FlightCritical"</span>],
  <span class="field">"properties"</span>: {
    <span class="field">"material"</span>: <span class="str">"Ti-6Al-4V"</span>,
    <span class="field">"riskScore"</span>: <span class="val">0.87</span>
  },
  <span class="field">"connections"</span>: [
    { <span class="field">"predicate"</span>: <span class="str">"hasNC"</span>,
      <span class="field">"object"</span>: <span class="str">"urn:meridian:nc:NC-2024-0892"</span> },
    { <span class="field">"predicate"</span>: <span class="str">"partOf"</span>,
      <span class="field">"object"</span>: <span class="str">"urn:meridian:part:wing-box-fwd"</span> }
  ],
  <span class="field">"embedding"</span>: [<span class="val">0.023</span>, <span class="val">-0.41</span>, <span class="comment">/* 1024 floats */</span>]
}</div>
      </div>
    </div>
  </div>

  <div class="card-dark">
    <div class="card-head">Why this matters for the platform</div>
    <div class="card-body-p">
      <p style="color:var(--text2);line-height:1.7;margin-bottom:12px">A AeroCorp A900X wing assembly has thousands of parts. Each part can have non-conformances, quality gates, BOM relationships, and inferred risk scores. In a relational system, that's a schema change every time a new relationship type appears.</p>
      <p style="color:var(--text2);line-height:1.7">MongoDB's document model stores the whole node — properties, connections, and a vector embedding — in one document. One read returns everything you need. The schema evolves without migrations.</p>
    </div>
  </div>

  <button class="btn-unlock" id="ch1Unlock" onclick="unlockChapter(2)" disabled>
    Got it — show me the data →
  </button>
  <div class="progress-hint">You're at the beginning. More unlocks as you go.</div>
</div>

<!-- ══════════════════════════════════════════════════════════════════════ -->
<!-- CHAPTER 2: STORE IT -->
<!-- ══════════════════════════════════════════════════════════════════════ -->
<div class="chapter-page" id="ch2Page">
  <div class="ch-header">
    <div class="ch-eyebrow"><span class="ch-label">Chapter 2</span> · Store It</div>
    <div class="ch-title" id="ch2Title">Load the the platform knowledge graph.</div>
    <div class="ch-subtitle" id="ch2Subtitle">This imports RDF triples from KGStudio into MongoDB. Each triple becomes a node document with its full context — no schema changes, no migrations.</div>
  </div>

  <!-- Live data panel — shown when data already exists -->
  <div class="card-dark" id="ch2LivePanel" style="display:none">
    <div class="card-head" style="display:flex;align-items:center;justify-content:space-between">
      <span>Data already loaded</span>
      <span style="color:var(--green);font-size:11px">✓ Ready</span>
    </div>
    <div class="card-body-p">
      <div class="stat-row" id="ch2Stats">
        <div class="stat-dark"><div class="snum" id="ch2NodeCount">—</div><div class="slbl">Nodes</div></div>
        <div class="stat-dark"><div class="snum" id="ch2TripleCount">—</div><div class="slbl">Triples</div></div>
        <div class="stat-dark"><div class="snum" id="ch2GraphCount">—</div><div class="slbl">Graphs</div></div>
      </div>
    </div>
  </div>

  <!-- Empty state — shown when no data -->
  <div class="card-dark" id="ch2EmptyPanel" style="display:none">
    <div class="card-head">No data found</div>
    <div class="card-body-p">
      <p style="color:var(--text2);font-size:13px">Run <code style="background:var(--bg3);padding:2px 6px;border-radius:3px">python seed.py</code> to seed the knowledge graph, then refresh this page.</p>
    </div>
  </div>

  <!-- Scenario picker — the core of Ch2 -->
  <div class="card-dark" id="ch2ScenarioPicker" style="display:none">
    <div class="card-head" style="display:flex;align-items:center;justify-content:space-between">
      <span>Pick a scenario to explore</span>
      <button onclick="ch2Randomize()" style="background:var(--bg3);border:1px solid var(--border);border-radius:6px;padding:3px 10px;font-size:11px;font-weight:600;color:var(--text2);cursor:pointer;display:flex;align-items:center;gap:5px;transition:all .15s" onmouseover="this.style.borderColor='var(--blue)';this.style.color='var(--blue)'" onmouseout="this.style.borderColor='var(--border)';this.style.color='var(--text2)'">
        🎲 Randomize
      </button>
    </div>
    <div class="card-body-p">
      <p style="color:var(--text2);font-size:12px;margin-bottom:14px">Your choice shapes the rest of the story — the graph traversal, the semantic search, and the AI question will all reflect the scenario you pick.</p>
      <div id="ch2ScenarioCards" style="display:grid;grid-template-columns:repeat(auto-fill,minmax(240px,1fr));gap:12px"></div>
    </div>
  </div>

  <!-- How the import works -->
  <div class="card-dark" id="ch2HowItWorks" style="display:none">
    <div class="card-head">How the import works</div>
    <div class="card-body-p">
      <div class="step-flow">
        <div class="sf-step"><div class="sf-icon">📄</div><div class="sf-label">RDF/TTL</div><div class="sf-detail">Source triples</div></div>
        <div class="sf-arrow">→</div>
        <div class="sf-step"><div class="sf-icon">🔄</div><div class="sf-label">Parse</div><div class="sf-detail">KGS adapter</div></div>
        <div class="sf-arrow">→</div>
        <div class="sf-step"><div class="sf-icon">📦</div><div class="sf-label">Upsert</div><div class="sf-detail">graph_triples</div></div>
        <div class="sf-arrow">→</div>
        <div class="sf-step"><div class="sf-icon">🗂</div><div class="sf-label">Materialise</div><div class="sf-detail">graph_nodes</div></div>
        <div class="sf-arrow">→</div>
        <div class="sf-step"><div class="sf-icon">🧠</div><div class="sf-label">Embed</div><div class="sf-detail">VoyageAI 1024d</div></div>
      </div>
    </div>
  </div>

  <div id="ch2Status" style="font-size:12px;color:var(--text2);margin:12px 0">Checking what's loaded…</div>

  <button class="btn-unlock" id="ch2Unlock" onclick="ch2Continue()" disabled>
    <span id="ch2BtnText">Choose a scenario to continue →</span>
  </button>
</div>

<!-- ══════════════════════════════════════════════════════════════════════ -->
<!-- CHAPTER 3: TRAVERSE IT -->
<!-- ══════════════════════════════════════════════════════════════════════ -->
<div class="chapter-page" id="ch3Page">
  <div class="ch-header">
    <div class="ch-eyebrow"><span class="ch-label">Chapter 3</span> · Traverse It</div>
    <div class="ch-title" id="ch3Title">Follow the graph.</div>
    <div class="ch-subtitle">MongoDB's <code style="background:var(--bg3);padding:1px 5px;border-radius:3px;font-family:monospace">$graphLookup</code> recursively follows edges within a single collection — no separate graph database, no Neo4j license needed.</div>
  </div>

  <div class="card-dark">
    <div class="card-head" id="ch3StartingNodeHead">Starting node</div>
    <div class="card-body-p">
      <div style="display:flex;align-items:center;gap:12px;flex-wrap:wrap;margin-bottom:16px">
        <div style="flex:1;min-width:0">
          <div style="font-size:13px;font-weight:700;color:var(--text)" id="ch3NodeTitle"></div>
          <div style="font-size:11px;color:var(--text2);margin-top:2px;word-break:break-all" id="ch3NodeUri"></div>
          <div style="margin-top:6px;display:flex;gap:6px;flex-wrap:wrap" id="ch3NodeTags"></div>
        </div>
        <button class="btn-primary-dark" onclick="ch3Traverse()" id="ch3TraverseBtn">
          <span id="ch3TraverseBtnText">Traverse the graph →</span>
        </button>
      </div>
      <!-- View toggle tabs -->
      <div id="ch3ViewTabs" style="display:none;align-items:center;border-bottom:1px solid var(--border);margin-bottom:10px">
        <button id="ch3TabGraph" onclick="ch3SwitchView('graph')" style="background:none;border:none;border-bottom:2px solid var(--blue);padding:7px 16px;font-size:11px;font-weight:700;color:var(--blue);cursor:pointer;text-transform:uppercase;letter-spacing:.5px">Graph</button>
        <button id="ch3TabTree" onclick="ch3SwitchView('tree')" style="background:none;border:none;border-bottom:2px solid transparent;padding:7px 16px;font-size:11px;font-weight:700;color:var(--text2);cursor:pointer;text-transform:uppercase;letter-spacing:.5px">Tree</button>
        <button id="ch3FitBtn" onclick="if(storyCy)storyCy.fit(50)" title="Fit graph to screen" style="display:none;margin-left:auto;background:none;border:1px solid var(--border);border-radius:5px;padding:3px 9px;font-size:12px;color:var(--text2);cursor:pointer;line-height:1.4" title="Fit to screen">⊡ Fit</button>
      </div>
      <!-- Graph view -->
      <div id="ch3GraphView">
        <div id="storyGraphCy" style="display:none"></div>
        <div id="ch3Legend" style="display:none;margin-top:10px;font-size:11px;color:var(--text3);flex-wrap:wrap;gap:14px">
          <span><span style="color:#4a90d9">&#9632;</span> Part</span>
          <span><span style="color:#28a745">&#9632;</span> Assembly</span>
          <span><span style="color:#dc3545">&#9632;</span> NC</span>
          <span><span style="color:#fd7e14">&#9632;</span> Operation</span>
          <span><span style="color:#6c757d">&#9632;</span> Plant</span>
          <span><span style="color:#ff0055">&#9632;</span> Flight Critical</span>
        </div>
      </div>
      <!-- Tree view -->
      <div id="ch3TreeView" style="display:none">
        <div id="ch3Tree" style="overflow-y:auto;max-height:380px;padding:4px 0"></div>
      </div>
      <div id="ch3Empty" style="color:var(--text3);font-size:12px;text-align:center;padding:40px;border:1px dashed var(--border);border-radius:8px">
        <span id="ch3EmptyText">Click the button above to run <code style="background:var(--bg3);padding:1px 5px;border-radius:3px;font-family:monospace">$graphLookup</code> and see the connected subgraph.</span>
      </div>
    </div>
  </div>

  <div class="card-dark" id="ch3PipelineCard" style="display:none">
    <div class="card-head">The $graphLookup pipeline that ran</div>
    <div class="card-body-p">
      <div class="code-block"><span class="comment">// One aggregation stage replaces a graph DB</span>
db.<span class="field">graph_nodes</span>.aggregate([
  { <span class="field">$match</span>: { <span class="field">uri</span>: <span class="str" id="ch3PipeUri">"http://meridian.com/mfg/NC-DEMO-003"</span> } },
  { <span class="field">$graphLookup</span>: {
      <span class="field">from</span>:             <span class="str">"graph_nodes"</span>,
      <span class="field">startWith</span>:        <span class="str">"$uri"</span>,
      <span class="field">connectFromField</span>: <span class="str">"connections.object"</span>,
      <span class="field">connectToField</span>:   <span class="str">"uri"</span>,
      <span class="field">as</span>:               <span class="str">"connected"</span>,
      <span class="field">maxDepth</span>:         <span class="val">2</span>
  }}
])</div>
      <div style="margin-top:10px;font-size:11px;color:var(--text2)" id="ch3NodeCount"></div>
    </div>
  </div>

  <button class="btn-unlock" id="ch3Unlock" onclick="unlockChapter(4)" disabled style="display:none">
    Now let's search it semantically →
  </button>
</div>

<!-- ══════════════════════════════════════════════════════════════════════ -->
<!-- CHAPTER 4: SEARCH IT -->
<!-- ══════════════════════════════════════════════════════════════════════ -->
<div class="chapter-page" id="ch4Page">
  <div class="ch-header">
    <div class="ch-eyebrow"><span class="ch-label">Chapter 4</span> · Search It</div>
    <div class="ch-title">Find parts without knowing their names.</div>
    <div class="ch-subtitle">Voyage AI converts your question into a 1024-dimension vector. MongoDB's <code style="background:var(--bg3);padding:1px 5px;border-radius:3px;font-family:monospace">$vectorSearch</code> finds semantically similar nodes — no keywords, no exact match required.</div>
  </div>

  <div class="card-dark">
    <div class="card-head">Try a semantic question</div>
    <div class="card-body-p">
      <div id="ch4ScenarioContext" style="display:none;font-size:11px;color:var(--text2);margin-bottom:12px;padding:8px 10px;background:rgba(88,166,255,.07);border:1px solid rgba(88,166,255,.2);border-radius:6px"></div>
      <div style="margin-bottom:12px;display:flex;gap:8px;flex-wrap:wrap" id="ch4Chips">
        <button class="btn-outline-dark" onclick="ch4SetQ('titanium structural parts with quality issues')">titanium parts with quality issues</button>
        <button class="btn-outline-dark" onclick="ch4SetQ('flight safety risks in the wing assembly')">flight safety risks</button>
        <button class="btn-outline-dark" onclick="ch4SetQ('open non-conformances blocking shipment')">NCs blocking shipment</button>
      </div>
      <textarea id="ch4Question" rows="2" placeholder="Type a question about the platform parts…">titanium structural parts with quality issues</textarea>
      <button class="btn-primary-dark" onclick="ch4Search()" id="ch4SearchBtn" style="margin-top:10px">
        Search with Voyage AI →
      </button>
    </div>
  </div>

  <div class="step-flow" style="margin:0 0 2px;padding:0 4px">
    <div class="sf-step" id="s4a"><div class="sf-icon" id="s4a-icon">❓</div><div class="sf-label">Question</div><div class="sf-detail">Your text</div></div>
    <div class="sf-arrow">→</div>
    <div class="sf-step" id="s4b"><div class="sf-icon" id="s4b-icon">🧠</div><div class="sf-label">Embed</div><div class="sf-detail" id="s4b-detail">VoyageAI 1024d</div></div>
    <div class="sf-arrow">→</div>
    <div class="sf-step" id="s4c"><div class="sf-icon" id="s4c-icon">🔍</div><div class="sf-label">$vectorSearch</div><div class="sf-detail">top-10 candidates</div></div>
    <div class="sf-arrow">→</div>
    <div class="sf-step" id="s4r"><div class="sf-icon" id="s4r-icon">🎯</div><div class="sf-label">Rerank</div><div class="sf-detail">VoyageAI rerank-2</div></div>
    <div class="sf-arrow">→</div>
    <div class="sf-step" id="s4d"><div class="sf-icon" id="s4d-icon">📋</div><div class="sf-label">Results</div><div class="sf-detail">top-5 reranked</div></div>
  </div>
  <div class="sf-step-timer" id="sf4Timer"></div>

  <!-- Status bar -->
  <div id="ch4StatusBar" style="margin-bottom:14px;display:none">
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:5px">
      <span id="ch4StatusText" style="font-size:11px;color:var(--text2)">Starting…</span>
      <span id="ch4StatusTime" style="font-size:10px;color:var(--text3)"></span>
    </div>
    <div style="background:var(--bg3);border-radius:4px;height:5px;overflow:hidden;border:1px solid var(--border)">
      <div id="ch4ProgressBar" style="height:100%;width:0%;background:linear-gradient(90deg,var(--blue),var(--purple));border-radius:4px;transition:width .4s ease"></div>
    </div>
    <div id="ch4StepTimes" style="display:flex;gap:16px;margin-top:6px;font-size:10px;color:var(--text3)"></div>
  </div>

  <div class="result-panel" id="ch4Results">
    <span style="color:var(--text3)">Results will appear here after your first search.</span>
  </div>

  <button class="btn-unlock" id="ch4Unlock" onclick="unlockChapter(5)" disabled style="display:none;margin-top:20px">
    Now let's get an AI answer →
  </button>
</div>

<!-- ══════════════════════════════════════════════════════════════════════ -->
<!-- CHAPTER 5: ASK IT -->
<!-- ══════════════════════════════════════════════════════════════════════ -->
<div class="chapter-page" id="ch5Page">
  <div class="ch-header">
    <div class="ch-eyebrow"><span class="ch-label">Chapter 5</span> · Ask It</div>
    <div class="ch-title">Ask a question. Get a grounded answer.</div>
    <div class="ch-subtitle">Now Claude reads the graph context MongoDB retrieved — the semantically matched nodes + the BOM subgraph — and answers in plain English. No hallucination: every claim is backed by data that just came out of MongoDB.</div>
  </div>

  <div class="card-dark">
    <div class="card-head">Ask Claude about the graph</div>
    <div class="card-body-p">
      <div id="ch5ScenarioContext" style="display:none;font-size:11px;color:var(--text2);margin-bottom:12px;padding:8px 10px;background:rgba(88,166,255,.07);border:1px solid rgba(88,166,255,.2);border-radius:6px"></div>
      <div id="ch5Chips" style="margin-bottom:12px;display:flex;gap:8px;flex-wrap:wrap"></div>
      <textarea id="ch5Question" rows="3" placeholder="Ask anything about the the platform knowledge graph…"></textarea>
      <button class="btn-primary-dark" onclick="ch5Ask()" id="ch5AskBtn" style="margin-top:10px">
        Ask →
      </button>
    </div>
  </div>

  <div class="step-flow" style="margin:0 0 2px;padding:0 4px">
    <div class="sf-step" id="s5a"><div class="sf-icon">❓</div><div class="sf-label">Question</div></div>
    <div class="sf-arrow">→</div>
    <div class="sf-step" id="s5b"><div class="sf-icon">🧠</div><div class="sf-label">Embed</div><div class="sf-detail" id="s5b-detail">VoyageAI</div></div>
    <div class="sf-arrow">→</div>
    <div class="sf-step" id="s5c"><div class="sf-icon">🔍</div><div class="sf-label">$vectorSearch</div><div class="sf-detail">top-10</div></div>
    <div class="sf-arrow">→</div>
    <div class="sf-step" id="s5r"><div class="sf-icon">🎯</div><div class="sf-label">Rerank</div><div class="sf-detail">rerank-2</div></div>
    <div class="sf-arrow">→</div>
    <div class="sf-step" id="s5d"><div class="sf-icon">🕸</div><div class="sf-label">$graphLookup</div></div>
    <div class="sf-arrow">→</div>
    <div class="sf-step" id="s5e"><div class="sf-icon">🤖</div><div class="sf-label">Claude</div><div class="sf-detail">Grounded answer</div></div>
  </div>
  <div class="sf-step-timer" id="sf5Timer"></div>

  <div id="ch5AnswerWrap" style="display:none">
    <div class="answer-box" id="ch5Answer"></div>
  </div>
  <div id="ch5Placeholder" class="result-panel">
    <span style="color:var(--text3)">Pick a scenario or write your own question, then hit Ask.</span>
  </div>

  <button class="btn-unlock" id="ch5Unlock" onclick="unlockChapter(6)" disabled style="display:none;margin-top:20px">
    See the full picture →
  </button>
</div>

<!-- ══════════════════════════════════════════════════════════════════════ -->
<!-- CHAPTER 6: THE FULL PICTURE -->
<!-- ══════════════════════════════════════════════════════════════════════ -->
<div class="chapter-page" id="ch6Page">
  <div class="ch-header">
    <div class="ch-eyebrow"><span class="ch-label">Chapter 6</span> · The Full Picture</div>
    <div class="ch-title">One MongoDB cluster. Three capabilities.</div>
    <div class="ch-subtitle">You just used all three layers. Here's how they fit together — and why this matters for enterprise IT.</div>
  </div>

  <div class="arch-row">
    <div class="arch-box" style="border-color:rgba(88,166,255,.3)">
      <div class="arch-icon">🕸</div>
      <div class="arch-label">Graph Store</div>
      <div class="arch-desc">$graphLookup follows BOM edges within graph_nodes. No Neo4j. No separate graph DB.</div>
    </div>
    <div class="arch-box" style="border-color:rgba(188,140,255,.3)">
      <div class="arch-icon">🔍</div>
      <div class="arch-label">Vector Store</div>
      <div class="arch-desc">$vectorSearch on VoyageAI embeddings. No Pinecone. No Elasticsearch.</div>
    </div>
    <div class="arch-box" style="border-color:rgba(63,185,80,.3)">
      <div class="arch-icon">📄</div>
      <div class="arch-label">Document Store</div>
      <div class="arch-desc">Each node is a rich document. Schema-flexible. One read returns everything.</div>
    </div>
  </div>

  <div class="card-dark" style="margin-top:8px">
    <div class="card-head">The infrastructure comparison</div>
    <div class="card-body-p">
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:16px">
        <div>
          <div style="font-size:11px;font-weight:700;color:var(--red);text-transform:uppercase;letter-spacing:0.5px;margin-bottom:10px">Without MongoDB Atlas</div>
          <div style="font-size:12px;color:var(--text2);line-height:2">
            ✦ Relational DB (PartVault)<br>
            ✦ Separate graph DB (Neo4j)<br>
            ✦ Separate vector DB (Pinecone)<br>
            ✦ ETL pipelines between each<br>
            ✦ 3 ops teams, 3 billing accounts<br>
            ✦ Data sync lag at every boundary
          </div>
        </div>
        <div>
          <div style="font-size:11px;font-weight:700;color:var(--green);text-transform:uppercase;letter-spacing:0.5px;margin-bottom:10px">With MongoDB Atlas</div>
          <div style="font-size:12px;color:var(--text2);line-height:2">
            ✅ One cluster<br>
            ✅ $graphLookup replaces Neo4j<br>
            ✅ $vectorSearch replaces Pinecone<br>
            ✅ No ETL — data lives in one place<br>
            ✅ 1 ops team, 1 billing account<br>
            ✅ Zero sync lag — same collection
          </div>
        </div>
      </div>
    </div>
  </div>

  <div class="card-dark" style="margin-top:16px">
    <div class="card-head">What you just did</div>
    <div class="card-body-p">
      <div style="display:flex;flex-direction:column;gap:10px">
        <div style="display:flex;align-items:flex-start;gap:12px">
          <div style="width:24px;height:24px;border-radius:50%;background:var(--accent);color:#fff;font-size:11px;font-weight:700;display:flex;align-items:center;justify-content:center;flex-shrink:0">1</div>
          <div style="font-size:12px;color:var(--text2);line-height:1.5"><strong style="color:var(--text)">Saw the problem.</strong> Relational schemas break under graph-shaped PLM data.</div>
        </div>
        <div style="display:flex;align-items:flex-start;gap:12px">
          <div style="width:24px;height:24px;border-radius:50%;background:var(--accent);color:#fff;font-size:11px;font-weight:700;display:flex;align-items:center;justify-content:center;flex-shrink:0">2</div>
          <div style="font-size:12px;color:var(--text2);line-height:1.5"><strong style="color:var(--text)">Loaded the graph.</strong> RDF from KGS → MongoDB documents in seconds, idempotent upserts.</div>
        </div>
        <div style="display:flex;align-items:flex-start;gap:12px">
          <div style="width:24px;height:24px;border-radius:50%;background:var(--accent);color:#fff;font-size:11px;font-weight:700;display:flex;align-items:center;justify-content:center;flex-shrink:0">3</div>
          <div style="font-size:12px;color:var(--text2);line-height:1.5"><strong style="color:var(--text)">Traversed BOM.</strong> $graphLookup followed Wing Spar → Forward Wing Box without a graph DB.</div>
        </div>
        <div style="display:flex;align-items:flex-start;gap:12px">
          <div style="width:24px;height:24px;border-radius:50%;background:var(--accent);color:#fff;font-size:11px;font-weight:700;display:flex;align-items:center;justify-content:center;flex-shrink:0">4</div>
          <div style="font-size:12px;color:var(--text2);line-height:1.5"><strong style="color:var(--text)">Searched semantically.</strong> Voyage AI + $vectorSearch found relevant parts without exact keywords.</div>
        </div>
        <div style="display:flex;align-items:flex-start;gap:12px">
          <div style="width:24px;height:24px;border-radius:50%;background:var(--accent);color:#fff;font-size:11px;font-weight:700;display:flex;align-items:center;justify-content:center;flex-shrink:0">5</div>
          <div style="font-size:12px;color:var(--text2);line-height:1.5"><strong style="color:var(--text)">Got a grounded answer.</strong> Claude read the MongoDB context and answered with evidence — no hallucination.</div>
        </div>
      </div>
    </div>
  </div>

  <div style="text-align:center;margin-top:28px;padding:24px;background:var(--bg2);border:1px solid var(--border);border-radius:10px">
    <div style="font-size:15px;font-weight:700;color:var(--text);margin-bottom:8px">Want to go deeper?</div>
    <div style="font-size:12px;color:var(--text2);margin-bottom:16px">The full demo has persistence, change streams, an AI agent with tool use, and a load benchmark.</div>
    <a href="/" class="btn-primary-dark" style="display:inline-block;text-decoration:none">Open the full demo →</a>
  </div>
</div>

<!-- ══════════════════════════════════════════════════════════════════════ -->
<!-- JAVASCRIPT -->
<!-- ══════════════════════════════════════════════════════════════════════ -->
<script>
// ── State ──────────────────────────────────────────────────────────── //
const CHAPTER_LABELS = {
  1: 'The Problem',
  2: 'Store It',
  3: 'Traverse It',
  4: 'Search It',
  5: 'Ask It',
  6: 'Full Picture',
};

const STORAGE_KEY = 'story_unlocked_v1';

function getUnlocked() {
  try {
    return JSON.parse(localStorage.getItem(STORAGE_KEY) || '[1]');
  } catch(e) { return [1]; }
}

function saveUnlocked(arr) {
  localStorage.setItem(STORAGE_KEY, JSON.stringify(arr));
}

let activeChapter = 1;
let storyCy = null;

// ── Nav rendering (fog of war) ─────────────────────────────────────── //
function renderNav(newlyUnlocked) {
  const unlocked = getUnlocked();
  const nav = document.getElementById('chapterNav');
  nav.innerHTML = '';
  unlocked.forEach(n => {
    const btn = document.createElement('button');
    btn.className = 'ch-tab visible' +
      (n === activeChapter ? ' active' : '') +
      (n < activeChapter || (n !== activeChapter && unlocked.includes(n)) ? ' done' : '') +
      (n === newlyUnlocked ? ' new-unlock' : '');
    // Override: only mark done if actually completed (visited and moved past)
    if (n < activeChapter) btn.classList.add('done');
    if (n === activeChapter) { btn.classList.remove('done'); btn.classList.add('active'); }
    btn.innerHTML = `<span class="ch-num">${n < activeChapter ? '✓' : n}</span>${CHAPTER_LABELS[n]}`;
    btn.onclick = () => goToChapter(n);
    nav.appendChild(btn);
  });
}

function goToChapter(n) {
  document.querySelectorAll('.chapter-page').forEach(p => p.classList.remove('active'));
  document.getElementById('ch' + n + 'Page').classList.add('active');
  activeChapter = n;
  renderNav();
  if (n === 2) ch2Init();
  if (n === 3) ch3Init();
}

// ── Unlock gate ────────────────────────────────────────────────────── //
function unlockChapter(n) {
  const unlocked = getUnlocked();
  if (!unlocked.includes(n)) {
    unlocked.push(n);
    saveUnlocked(unlocked);
    showToast('Chapter ' + n + ' unlocked: ' + CHAPTER_LABELS[n]);
    renderNav(n);
  }
  goToChapter(n);
}

function showToast(msg) {
  const t = document.getElementById('unlockToast');
  t.textContent = '🔓 ' + msg;
  t.classList.add('show');
  setTimeout(() => t.classList.remove('show'), 2800);
}

// ── Chapter 1 ──────────────────────────────────────────────────────── //
function revealDoc() {
  const d = document.getElementById('revealDoc');
  const b = document.getElementById('revealBtn');
  d.classList.add('open');
  b.style.display = 'none';
  // Enable unlock button after reveal
  setTimeout(() => {
    document.getElementById('ch1Unlock').disabled = false;
  }, 700);
}

// ── Chapter 2 ──────────────────────────────────────────────────────── //

// Scenario definitions — each shapes Ch3 node, Ch4 question, Ch5 scenario
const STORY_SCENARIOS = [
  {
    id: 'aerocorp_nc',
    icon: '✈',
    industry: 'Aerospace · AeroCorp',
    title: 'Wing Spar NC Risk Assessment',
    desc: 'Trace a non-conformance on the A900X wing spar through the BOM to understand what assembly-level risk it creates.',
    tags: ['aerocorp-a900x-bom', 'NonConformance', 'FlightCritical'],
    graphId: 'aerocorp-a900x-bom',
    anchorUri: 'http://meridian.com/mfg/NC-DEMO-003',
    anchorLabel: 'Forward Wing Box Assembly – A900X',
    ch3Title: 'Follow the A900X wing assembly through the BOM.',
    ch3Tags: [
      {text:'FlightCritical', color:'var(--red)', bg:'rgba(248,81,73,.12)', border:'rgba(248,81,73,.3)'},
      {text:'AeroCorp A900X BOM', color:'var(--green)', bg:'rgba(63,185,80,.12)', border:'rgba(63,185,80,.3)'},
      {text:'Primary Structure', color:'var(--orange)', bg:'rgba(253,126,20,.12)', border:'rgba(253,126,20,.3)'},
    ],
    ch3BtnText: 'Follow up the BOM →',
    ch4Question: 'titanium structural parts with open non-conformances in the wing assembly',
    ch4Chips: [
      'titanium parts with open NCs',
      'flight critical fastener defects',
      'wing spar quality issues',
      'structural parts at risk of delamination',
    ],
    ch5Question: 'What are the safety risks in the AeroCorp A900X wing assembly? Identify all open non-conformances on the Forward Wing Box and explain how they cascade up the BOM.',
    ch5Chips: [
      'Safety risks in the A900X wing assembly',
      'Open NCs on the Forward Wing Box',
      'How do wing spar defects cascade up the BOM?',
      'Which flight-critical parts have the highest risk score?',
    ],
  },
  {
    id: 'aerocorp_release',
    icon: '🛫',
    industry: 'Aerospace · AeroCorp',
    title: 'Forward Wing Box Release Decision',
    desc: 'Is the Forward Wing Box safe to release to production? Check NCs, quality gate holds, and risk scores.',
    tags: ['aerocorp-a900x-bom', 'QualityGate', 'release'],
    graphId: 'aerocorp-a900x-bom',
    anchorUri: 'http://meridian.com/mfg/NC-DEMO-001',
    anchorLabel: 'Wing Spar Station 8 Panel – A900X Forward Wing Box',
    ch3Title: 'Trace the Wing Spar Station 8 Panel through the BOM.',
    ch3Tags: [
      {text:'QualityGate', color:'var(--blue)', bg:'rgba(88,166,255,.12)', border:'rgba(88,166,255,.3)'},
      {text:'AeroCorp A900X BOM', color:'var(--green)', bg:'rgba(63,185,80,.12)', border:'rgba(63,185,80,.3)'},
      {text:'Release Hold', color:'var(--red)', bg:'rgba(248,81,73,.12)', border:'rgba(248,81,73,.3)'},
    ],
    ch3BtnText: 'Traverse release graph →',
    ch4Question: 'quality gate holds blocking forward wing box shipment',
    ch4Chips: [
      'quality gate holds blocking shipment',
      'assemblies with HOLD status',
      'flight critical parts with open NCs',
      'risk score above 0.7 in AeroCorp BOM',
    ],
    ch5Question: 'Is the Forward Wing Box safe to release to production? Check all connected NCs, traverse the BOM for quality gate holds, and give me a go/no-go recommendation with evidence.',
    ch5Chips: [
      'Is the Forward Wing Box safe to ship?',
      'Which quality gates are currently on HOLD?',
      'What NCs are blocking the release decision?',
      'Go/no-go recommendation for Wing Spar Station 8',
    ],
  },
  {
    id: 'autoforce_powertrain',
    icon: '🔧',
    industry: 'Automotive · AutoForce',
    title: 'T-150 Powertrain Quality Investigation',
    desc: 'Investigate open NCs in the T-150 powertrain supply chain and identify which operations are at risk.',
    tags: ['autoforce-t150-powertrain', 'NonConformance', 'Operation'],
    graphId: 'autoforce-t150-powertrain',
    anchorUri: 'http://meridian.com/mfg/NC-DEMO-007',
    anchorLabel: '5.0L Falcon V8 Short Block Assembly',
    ch3Title: 'Trace the T-150 powertrain through the supply chain.',
    ch3Tags: [
      {text:'AutoForce T-150 Powertrain', color:'var(--blue)', bg:'rgba(88,166,255,.12)', border:'rgba(88,166,255,.3)'},
      {text:'NonConformance', color:'var(--red)', bg:'rgba(248,81,73,.12)', border:'rgba(248,81,73,.3)'},
      {text:'Engine Assembly', color:'var(--orange)', bg:'rgba(253,126,20,.12)', border:'rgba(253,126,20,.3)'},
    ],
    ch3BtnText: 'Traverse powertrain graph →',
    ch4Question: 'powertrain assembly defects and quality failures in AutoForce manufacturing',
    ch4Chips: [
      'powertrain assembly defects',
      'AutoForce supplier quality failures',
      'engine block NCs blocking production',
      'operations with quality holds in AutoForce plant',
    ],
    ch5Question: 'What open non-conformances exist in the T-150 Falcon V8 powertrain? Which operations at the Lakewood plant are at risk, and what is the downstream impact on assembly?',
    ch5Chips: [
      'Open NCs in the T-150 Falcon V8 powertrain',
      'Which AutoForce Lakewood operations are at risk?',
      'Root cause of cylinder bore out-of-round NC',
      'Downstream impact of engine block defects on assembly',
    ],
  },
  {
    id: 'gm_bom',
    icon: '🚗',
    industry: 'Automotive · MotoGroup',
    title: 'Ranger BOM Structural Analysis',
    desc: 'Explore the Ranger structural part graph and find components with material or quality issues.',
    tags: ['motogroup-ranger-bom', 'StructuralPart', 'Assembly'],
    graphId: 'motogroup-ranger-bom',
    anchorUri: 'http://meridian.com/mfg/NC-DEMO-004',
    anchorLabel: 'Ranger B-Pillar Inner Reinforcement – AHSS 980',
    ch3Title: 'Trace the Ranger B-Pillar through the structural BOM.',
    ch3Tags: [
      {text:'MotoGroup Ranger BOM', color:'var(--blue)', bg:'rgba(88,166,255,.12)', border:'rgba(88,166,255,.3)'},
      {text:'AHSS 980 Steel', color:'var(--orange)', bg:'rgba(253,126,20,.12)', border:'rgba(253,126,20,.3)'},
      {text:'Structural Part', color:'var(--green)', bg:'rgba(63,185,80,.12)', border:'rgba(63,185,80,.3)'},
    ],
    ch3BtnText: 'Traverse structural graph →',
    ch4Question: 'structural parts with defects or quality issues in the MotoGroup Ranger BOM',
    ch4Chips: [
      'Ranger structural parts with defects',
      'MotoGroup assembly quality issues',
      'chassis components with open NCs',
      'high-strength steel parts at risk',
    ],
    ch5Question: 'What structural quality issues exist in the Ranger BOM? Focus on the B-Pillar inner reinforcement — identify open NCs, weld defects, and explain the structural risk.',
    ch5Chips: [
      'Structural quality issues in the Ranger BOM',
      'B-Pillar weld defects and their risk',
      'Open NCs at MotoGroup Lakewood Assembly Complex',
      'E-coat adhesion failure impact on body structure',
    ],
  },
  {
    id: 'cross_program',
    icon: '🌐',
    industry: 'Cross-Program',
    title: 'NC Severity Comparison: AeroCorp vs MotoGroup vs AutoForce',
    desc: 'Compare non-conformance defect profiles across all three manufacturing graphs simultaneously.',
    tags: ['aerocorp-a900x-bom', 'autoforce-t150-powertrain', 'motogroup-ranger-bom'],
    graphId: 'aerocorp-a900x-bom',
    anchorUri: 'http://meridian.com/mfg/NC-DEMO-003',
    anchorLabel: 'Forward Wing Box Assembly',
    ch3Title: 'Start with AeroCorp — then compare across all programs.',
    ch3Tags: [
      {text:'Cross-Program', color:'var(--blue)', bg:'rgba(88,166,255,.12)', border:'rgba(88,166,255,.3)'},
      {text:'AeroCorp A900X', color:'var(--green)', bg:'rgba(63,185,80,.12)', border:'rgba(63,185,80,.3)'},
      {text:'AutoForce + MotoGroup', color:'var(--orange)', bg:'rgba(253,126,20,.12)', border:'rgba(253,126,20,.3)'},
    ],
    ch3BtnText: 'Traverse AeroCorp graph →',
    ch4Question: 'critical non-conformances across AeroCorp, MotoGroup and AutoForce manufacturing',
    ch4Chips: [
      'critical NCs across all programs',
      'cross-program quality failures',
      'suppliers shared across AeroCorp and MotoGroup',
      'highest risk score parts in any graph',
    ],
    ch5Question: 'Compare the severity of non-conformances across AeroCorp A900X, AutoForce T-150, and MotoGroup Ranger. Which program has the highest overall risk, and what common failure patterns exist?',
    ch5Chips: [
      'Which program has the highest NC severity?',
      'Common failure patterns across AeroCorp, AutoForce, MotoGroup',
      'Cross-program risk score comparison',
      'Which NCs are most likely to cause production stops?',
    ],
  },
];

let activeScenario = null;
let ch2Nodes = [];

function ch2Init() {
  document.getElementById('ch2Status').textContent = 'Checking what\'s loaded…';

  Promise.all([
    fetch('/api/stats').then(r => r.json()),
    fetch('/api/graph/nodes').then(r => r.json()),
  ])
  .then(([stats, nodes]) => {
    ch2Nodes = nodes;
    const nodeCount = stats.n_nodes || 0;
    const graphs = stats.graphs || [];
    const tripleCount = graphs.reduce((s, g) => s + (g.total || 0), 0);
    const graphCount = graphs.filter(g => !g.graphId.startsWith('bench') && !g.graphId.startsWith('qa')).length;
    const availableGraphIds = new Set(graphs.map(g => g.graphId));

    document.getElementById('ch2Status').textContent = '';

    if (nodeCount === 0) {
      document.getElementById('ch2EmptyPanel').style.display = 'block';
      document.getElementById('ch2HowItWorks').style.display = 'block';
      return;
    }

    // Show live stats
    document.getElementById('ch2LivePanel').style.display = 'block';
    document.getElementById('ch2NodeCount').textContent = nodeCount.toLocaleString();
    document.getElementById('ch2TripleCount').textContent = tripleCount.toLocaleString();
    document.getElementById('ch2GraphCount').textContent = graphCount;
    document.getElementById('ch2HowItWorks').style.display = 'block';

    // Update title since data is already there
    document.getElementById('ch2Title').textContent = 'The data is in MongoDB. Choose your investigation.';
    document.getElementById('ch2Subtitle').textContent = 'All three manufacturing graphs are loaded. Pick a scenario — it shapes the graph traversal, semantic search, and AI question you\'ll see in the next three chapters.';

    // Mark which scenarios have their graph loaded
    STORY_SCENARIOS.forEach(s => {
      s._available = availableGraphIds.has(s.graphId) || s.tags.some(t => availableGraphIds.has(t));
    });

    ch2RenderScenarios(STORY_SCENARIOS);
    document.getElementById('ch2ScenarioPicker').style.display = 'block';

    // Auto-select first available scenario
    const first = STORY_SCENARIOS.find(s => s._available !== false);
    if (first) ch2SelectScenario(first.id);
  })
  .catch(() => {
    document.getElementById('ch2Status').innerHTML = '<span style="color:var(--red)">Could not connect to the server.</span>';
  });
}

function ch2RenderScenarios(scenarios) {
  const container = document.getElementById('ch2ScenarioCards');
  container.innerHTML = '';
  scenarios.forEach(s => {
    const card = document.createElement('div');
    card.className = 'scenario-card';
    card.id = 'sc-' + s.id;
    card.innerHTML = `
      <div class="sc-icon">${s.icon}</div>
      <div class="sc-industry">${s.industry}</div>
      <div class="sc-title">${s.title}</div>
      <div class="sc-desc">${s.desc}</div>
      <div class="sc-tags">${s.tags.slice(0,3).map(t => `<span class="sc-tag">${t.split('-')[0]}</span>`).join('')}</div>`;
    card.addEventListener('click', () => ch2SelectScenario(s.id));
    container.appendChild(card);
  });
}

function ch2SelectScenario(id) {
  activeScenario = STORY_SCENARIOS.find(s => s.id === id);
  if (!activeScenario) return;
  // Update card selection state
  document.querySelectorAll('.scenario-card').forEach(c => c.classList.remove('selected'));
  const card = document.getElementById('sc-' + id);
  if (card) card.classList.add('selected');
  // Enable continue
  document.getElementById('ch2BtnText').textContent = activeScenario.title + ' — let\'s traverse the graph →';
  document.getElementById('ch2Unlock').disabled = false;
}

function ch2Randomize() {
  const available = STORY_SCENARIOS.filter(s => s._available !== false);
  const pick = available[Math.floor(Math.random() * available.length)];
  if (pick) {
    ch2SelectScenario(pick.id);
    // Scroll the card into view
    const card = document.getElementById('sc-' + pick.id);
    if (card) card.scrollIntoView({behavior:'smooth', block:'nearest'});
  }
}

function ch2Continue() {
  if (activeScenario) {
    // Push scenario into Ch3, Ch4, Ch5
    applyScenarioToStory(activeScenario);
  }
  unlockChapter(3);
}

function applyScenarioToStory(s) {
  // Ch3: update starting node
  window._storyCh3Uri   = s.anchorUri;
  window._storyCh3Label = s.anchorLabel || s.title;
  window._storyCh3Industry = s.industry;

  // Ch3: update all scenario-specific display elements
  const headEl = document.getElementById('ch3StartingNodeHead');
  if (headEl) headEl.textContent = 'Starting node: ' + (s.anchorLabel || s.title);
  const titleEl = document.getElementById('ch3Title');
  if (titleEl && s.ch3Title) titleEl.textContent = s.ch3Title;
  const nodeTitle = document.getElementById('ch3NodeTitle');
  const nodeUri   = document.getElementById('ch3NodeUri');
  if (nodeTitle) nodeTitle.textContent = s.anchorLabel || s.title;
  if (nodeUri)   nodeUri.textContent   = s.anchorUri || '';
  const nodeTagsEl = document.getElementById('ch3NodeTags');
  if (nodeTagsEl && s.ch3Tags) {
    nodeTagsEl.innerHTML = s.ch3Tags.map(t =>
      `<span style="background:${t.bg};color:${t.color};border:1px solid ${t.border};border-radius:4px;padding:2px 8px;font-size:10px;font-weight:600">${t.text}</span>`
    ).join('');
  }
  const btnTextEl = document.getElementById('ch3TraverseBtnText');
  if (btnTextEl && s.ch3BtnText) btnTextEl.textContent = s.ch3BtnText;
  const pipeUri = document.getElementById('ch3PipeUri');
  if (pipeUri)   pipeUri.textContent   = '"' + (s.anchorUri || '') + '"';

  // Reset Ch3 graph/tree if scenario changed after a prior traversal
  document.getElementById('ch3GraphView').querySelectorAll('#storyGraphCy,#ch3Legend').forEach(el => {
    if (el.id === 'storyGraphCy') { el.style.display = 'none'; el.innerHTML = ''; }
    if (el.id === 'ch3Legend') el.style.display = 'none';
  });
  document.getElementById('ch3Tree').innerHTML = '';
  document.getElementById('ch3TreeView').style.display = 'none';
  document.getElementById('ch3ViewTabs').style.display = 'none';
  document.getElementById('ch3Empty').style.display = 'block';
  document.getElementById('ch3PipelineCard').style.display = 'none';
  const traverseBtn = document.getElementById('ch3TraverseBtn');
  if (traverseBtn) { traverseBtn.disabled = false; }
  window._ch3Traversed = false;

  // Ch4: pre-fill question and update chips
  const q4 = document.getElementById('ch4Question');
  if (q4) q4.value = s.ch4Question;
  const chipsEl = document.getElementById('ch4Chips');
  if (chipsEl && s.ch4Chips) {
    chipsEl.innerHTML = s.ch4Chips.map(chip =>
      `<button class="btn-outline-dark" onclick="ch4SetQ('${chip.replace(/'/g,"&#39;")}')">${chip}</button>`
    ).join('');
  }
  // Update Ch4 context line
  const ch4Context = document.getElementById('ch4ScenarioContext');
  if (ch4Context) {
    ch4Context.innerHTML = `Scenario: <strong style="color:var(--blue)">${s.icon} ${s.title}</strong> — questions are pre-tuned for the ${s.industry} graph.`;
    ch4Context.style.display = 'block';
  }

  // Ch5: pre-fill question, chips, and context
  const q5 = document.getElementById('ch5Question');
  if (q5 && s.ch5Question) q5.value = s.ch5Question;
  const chips5 = document.getElementById('ch5Chips');
  if (chips5 && s.ch5Chips) {
    chips5.innerHTML = s.ch5Chips.map(chip =>
      `<button class="btn-outline-dark" onclick="ch5SetQ('${chip.replace(/'/g,"&#39;")}')">${chip}</button>`
    ).join('');
  }
  const ctx5 = document.getElementById('ch5ScenarioContext');
  if (ctx5) {
    ctx5.innerHTML = `Scenario: <strong style="color:var(--blue)">${s.icon} ${s.title}</strong> — Claude will reason over the ${s.industry} graph data retrieved in Chapters 3 & 4.`;
    ctx5.style.display = 'block';
  }
  // Reset prior answer
  document.getElementById('ch5AnswerWrap').style.display = 'none';
  document.getElementById('ch5Answer').innerHTML = '';
  document.getElementById('ch5Placeholder').style.display = 'block';
}

// ── Chapter 3 ──────────────────────────────────────────────────────── //
const WING_SPAR_URI = 'http://meridian.com/mfg/NC-DEMO-003';

function ch3Init() {
  // nothing auto-runs; user triggers traversal
}

function ch3Traverse() {
  const btn = document.getElementById('ch3TraverseBtn');
  const btnTextEl = document.getElementById('ch3TraverseBtnText');
  btn.disabled = true;
  if (btnTextEl) btnTextEl.textContent = 'Traversing…';

  const targetUri = window._storyCh3Uri || WING_SPAR_URI;

  function doTraverse(uri) {
    return fetch('/api/graph/traverse', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({uri: uri, max_depth: 2})
    }).then(r => r.json());
  }

  doTraverse(targetUri)
  .then(d => {
    if ((d.node_count || 0) === 0 || d.error) {
      // Fall back to first node in the same graph as the scenario
      return fetch('/api/graph/nodes')
        .then(r => r.json())
        .then(nodes => {
          const scenarioGraphId = activeScenario ? activeScenario.graphId : null;
          const fallback = nodes.find(n => !scenarioGraphId || n.graphId === scenarioGraphId) || nodes[0];
          if (fallback) return doTraverse(fallback.uri);
          return d;
        });
    }
    return d;
  })
  .then(d => {
    if (btnTextEl) btnTextEl.textContent = 'Traversed ✓';
    window._ch3Traversed = true;
    renderCh3Graph(d);
  })
  .catch(err => {
    btn.disabled = false;
    if (btnTextEl) btnTextEl.textContent = 'Retry traversal';
    console.error('Ch3 traversal error:', err);
  });
}

function renderCh3Graph(d) {
  // /api/graph/traverse returns {cytoscape: {nodes:[...], edges:[...]}, node_count, edge_count}
  const cytoData = d.cytoscape || {};
  const cyNodes = cytoData.nodes || [];
  const cyEdges = cytoData.edges || [];
  const nodeCount = d.node_count || cyNodes.length;

  document.getElementById('ch3Empty').style.display = 'none';
  const cyEl = document.getElementById('storyGraphCy');
  cyEl.style.display = 'block';
  document.getElementById('ch3Legend').style.display = 'flex';
  document.getElementById('ch3ViewTabs').style.display = 'flex';
  const fitBtn = document.getElementById('ch3FitBtn');
  if (fitBtn) fitBtn.style.display = 'inline-block';

  // Merge into cytoscape elements array format
  const elements = [
    ...cyNodes.map(n => ({group:'nodes', data: n.data || n})),
    ...cyEdges.map(e => ({group:'edges', data: e.data || e})),
  ];

  if (storyCy) storyCy.destroy();
  storyCy = cytoscape({
    container: cyEl,
    elements: elements,
    style: buildCyStyle(),
    layout: {name: 'dagre', rankDir: 'TB', nodeSep: 40, rankSep: 60},
  });

  // ── Node hover tooltip (document model) ──────────────────────────── //
  storyCy.on('mouseover', 'node', function(evt) {
    const data = evt.target.data();
    const pos  = evt.originalEvent;
    showStoryTooltip(data, pos.clientX, pos.clientY);
  });
  storyCy.on('mouseout', 'node', hideStoryTooltip);
  storyCy.on('drag pan zoom', hideStoryTooltip);

  document.getElementById('ch3PipelineCard').style.display = 'block';
  document.getElementById('ch3NodeCount').textContent =
    nodeCount + ' nodes returned, ' + (d.edge_count || cyEdges.length) + ' edges traversed';

  // Build the tree view from the same data
  buildTreeView(cyNodes, cyEdges);

  const unlockBtn = document.getElementById('ch3Unlock');
  unlockBtn.style.display = 'flex';
  setTimeout(() => { unlockBtn.disabled = false; }, 600);
}

// ── Chapter 3 view toggle ─────────────────────────────────────────── //
function ch3SwitchView(view) {
  const isGraph = view === 'graph';
  document.getElementById('ch3GraphView').style.display = isGraph ? 'block' : 'none';
  document.getElementById('ch3TreeView').style.display  = isGraph ? 'none'  : 'block';
  const tgBtn = document.getElementById('ch3TabGraph');
  const ttBtn = document.getElementById('ch3TabTree');
  const fitBtn = document.getElementById('ch3FitBtn');
  tgBtn.style.borderBottomColor = isGraph ? 'var(--blue)' : 'transparent';
  tgBtn.style.color = isGraph ? 'var(--blue)' : 'var(--text2)';
  ttBtn.style.borderBottomColor = isGraph ? 'transparent' : 'var(--blue)';
  ttBtn.style.color = isGraph ? 'var(--text2)' : 'var(--blue)';
  if (fitBtn) fitBtn.style.display = isGraph ? 'inline-block' : 'none';
  if (isGraph && storyCy) setTimeout(() => storyCy.fit(undefined, 20), 50);
}

function buildTreeView(cyNodes, cyEdges) {
  const adj = {};
  cyNodes.forEach(n => { adj[(n.data||n).id] = []; });
  cyEdges.forEach(e => {
    const ed = e.data || e;
    if (adj[ed.source]) adj[ed.source].push({pred: ed.label || ed.predicate || '', target: ed.target});
  });

  const hasIncoming = new Set(cyEdges.map(e => (e.data||e).target));
  const nodeMap = {};
  cyNodes.forEach(n => { const d = n.data||n; nodeMap[d.id] = d; });
  const roots = cyNodes.map(n => (n.data||n).id).filter(id => !hasIncoming.has(id));
  const root = roots[0] || (cyNodes[0] && (cyNodes[0].data||cyNodes[0]).id);

  const TYPE_COLORS = {
    StructuralPart:'#4a90d9', Assembly:'#28a745', NonConformance:'#dc3545',
    Operation:'#fd7e14', Plant:'#6c757d', FlightCriticalPart:'#ff0055',
    SafetyCriticalAssembly:'#ff0055', QualityGate:'#9c6a00',
  };

  function typeColor(types) {
    for (const t of (types||[])) {
      const k = t.split('/').pop().split('#').pop();
      if (TYPE_COLORS[k]) return TYPE_COLORS[k];
    }
    return '#8b949e';
  }

  function shortPred(pred) {
    return (pred || '').split('/').pop().split('#').pop().replace('mfg:','');
  }

  function buildNode(nodeId, visited) {
    if (visited.has(nodeId)) return null;
    visited.add(nodeId);
    const nd = nodeMap[nodeId];
    if (!nd) return null;

    const children = adj[nodeId] || [];
    const hasChildren = children.length > 0;
    const color = typeColor(nd.types);
    const label = (nd.label || nd.short || nodeId).substring(0, 60);
    const typeLabels = (nd.types||[]).map(t => t.split('/').pop().split('#').pop()).join(', ');
    const props = Object.entries(nd.properties||{}).slice(0,5);

    const li = document.createElement('li');
    li.className = 'tree-li';

    // Row
    const nodeDiv = document.createElement('div');
    nodeDiv.className = 'tree-node';

    // Toggle button or spacer
    const toggle = document.createElement('span');
    if (hasChildren || props.length > 0) {
      toggle.className = 'tree-toggle open';
      toggle.textContent = '−';
    } else {
      toggle.className = 'tree-toggle';
      toggle.style.visibility = 'hidden';
    }

    // Color dot
    const dot = document.createElement('span');
    dot.className = 'tree-dot';
    dot.style.background = color;

    // Label
    const labelEl = document.createElement('span');
    labelEl.className = 'tree-label';
    labelEl.textContent = label;
    if (typeLabels) {
      const typeBadge = document.createElement('span');
      typeBadge.className = 'tree-types';
      typeBadge.textContent = typeLabels;
      labelEl.appendChild(typeBadge);
    }

    nodeDiv.appendChild(toggle);
    nodeDiv.appendChild(dot);
    nodeDiv.appendChild(labelEl);
    li.appendChild(nodeDiv);

    // Properties block
    if (props.length > 0) {
      const propsDiv = document.createElement('div');
      propsDiv.className = 'tree-props open';
      props.forEach(([k, v]) => {
        const row = document.createElement('div');
        row.className = 'tree-prop-row';
        row.innerHTML = `<span class="tree-prop-key">${k.split('/').pop()}</span>: <span class="tree-prop-val">${String(v).substring(0,50)}</span>`;
        propsDiv.appendChild(row);
      });
      li.appendChild(propsDiv);
    }

    // Children
    let childUl = null;
    if (hasChildren) {
      childUl = document.createElement('ul');
      childUl.className = 'tree-ul';
      children.forEach(({pred, target}) => {
        const childLi = buildNode(target, visited);
        if (childLi) {
          if (pred) {
            const edgeLabel = document.createElement('span');
            edgeLabel.className = 'tree-edge-label';
            edgeLabel.textContent = shortPred(pred);
            childLi.insertBefore(edgeLabel, childLi.firstChild);
          }
          childUl.appendChild(childLi);
        }
      });
      if (childUl.children.length > 0) li.appendChild(childUl);
    }

    // Toggle click — collapses props + children
    if (hasChildren || props.length > 0) {
      nodeDiv.addEventListener('click', () => {
        const isOpen = toggle.classList.contains('open');
        toggle.classList.toggle('open', !isOpen);
        toggle.textContent = isOpen ? '+' : '−';
        if (childUl) childUl.style.display = isOpen ? 'none' : '';
        if (li.querySelector('.tree-props')) {
          li.querySelector('.tree-props').classList.toggle('open', !isOpen);
        }
      });
    }

    return li;
  }

  const container = document.getElementById('ch3Tree');
  container.innerHTML = '';
  const ul = document.createElement('ul');
  ul.className = 'tree-ul';

  const visited = new Set();
  if (root) {
    const rootLi = buildNode(root, visited);
    if (rootLi) ul.appendChild(rootLi);
  }
  // Disconnected nodes
  cyNodes.forEach(n => {
    const id = (n.data||n).id;
    if (!visited.has(id)) {
      const li = buildNode(id, visited);
      if (li) ul.appendChild(li);
    }
  });

  if (ul.children.length === 0) {
    container.innerHTML = '<span style="color:var(--text3);font-size:12px">No tree data available.</span>';
  } else {
    container.appendChild(ul);
  }
}

// ── Chapter 4 ──────────────────────────────────────────────────────── //
function ch4SetQ(q) {
  document.getElementById('ch4Question').value = q;
}

let _sf4TimerInt = null;
function setSf4Step(step) {
  const ids    = ['s4a','s4b','s4c','s4r','s4d'];
  const labels = ['Question','Embed','$vectorSearch','Rerank','Results'];
  ids.forEach((id, i) => {
    const el = document.getElementById(id);
    if (!el) return;
    el.classList.remove('active','done');
    if (i + 1 < step) el.classList.add('done');
    if (i + 1 === step) el.classList.add('active');
  });
  clearInterval(_sf4TimerInt);
  const timerEl = document.getElementById('sf4Timer');
  if (step >= 1 && step <= ids.length) {
    const start = Date.now();
    const label = labels[step - 1];
    _sf4TimerInt = setInterval(() => {
      if (timerEl) timerEl.textContent = '⏱ ' + label + ' — ' + ((Date.now()-start)/1000).toFixed(1) + 's';
    }, 100);
  } else {
    if (timerEl) timerEl.textContent = '';
  }
}

function ch4Search() {
  const q = document.getElementById('ch4Question').value.trim();
  if (!q) return;
  const btn = document.getElementById('ch4SearchBtn');
  btn.disabled = true;
  btn.textContent = 'Searching…';

  const bar      = document.getElementById('ch4StatusBar');
  const barFill  = document.getElementById('ch4ProgressBar');
  const barText  = document.getElementById('ch4StatusText');
  const barTime  = document.getElementById('ch4StatusTime');
  const stepTimes = document.getElementById('ch4StepTimes');
  bar.style.display = 'block';
  barFill.style.width = '0%';
  barFill.style.background = 'linear-gradient(90deg,var(--blue),var(--purple))';
  barText.textContent = 'Starting…';
  barTime.textContent = '';
  stepTimes.innerHTML = '';
  document.getElementById('ch4Results').classList.remove('has-result');
  document.getElementById('ch4Results').innerHTML = '';

  const t0 = Date.now();
  function tick() { barTime.textContent = ((Date.now() - t0) / 1000).toFixed(1) + 's'; }
  const tickInterval = setInterval(tick, 100);
  function setStatus(text, pct) { barText.textContent = text; barFill.style.width = pct + '%'; }

  setSf4Step(1);
  setStatus('Question ready — sending to VoyageAI…', 10);

  setTimeout(() => {
    setSf4Step(2);
    setStatus('Embedding with VoyageAI voyage-3 (1024 dims)…', 25);
  }, 80);

  fetch('/api/graphrag/query', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({question: q, max_depth: 0})
  })
  .then(r => r.json())
  .then(d => {
    clearInterval(tickInterval);
    const cache  = d.cache_info || {};
    const timings = d.timings || {};
    const total   = ((Date.now() - t0) / 1000).toFixed(2) + 's';

    // Animate through remaining steps
    setSf4Step(3);
    setStatus('$vectorSearch — cosine similarity across graph_nodes…', 50);

    setTimeout(() => {
      setSf4Step(4);
      setStatus('Reranking with Voyage AI rerank-2…', 75);

      setTimeout(() => {
        setSf4Step(5);
        setStatus('Done.', 100);
        barTime.textContent = total + ' total';

        // ── Cache badge on embed step ────────────────────────────────── //
        const embedDetail = document.getElementById('s4b-detail');
        if (embedDetail) {
          if (cache.hit) {
            const cacheLabel = cache.type === 'exact' ? '⚡ exact cache hit' : `⚡ ~${Math.round((cache.similarity||0)*100)}% match`;
            embedDetail.innerHTML = `<span style="color:var(--green);font-weight:700">${cacheLabel}</span>`;
          } else {
            embedDetail.textContent = timings.embed_ms ? `${timings.embed_ms}ms` : 'VoyageAI 1024d';
          }
        }

        // ── Timing row ───────────────────────────────────────────────── //
        const parts = [];
        if (cache.hit) {
          const label = cache.type === 'exact'
            ? `⚡ embed cached (exact match)`
            : `⚡ embed cached — matched "${cache.matched_query}" (${Math.round((cache.similarity||0)*100)}% similar)`;
          parts.push(`<span style="color:var(--green);font-weight:600">${label}</span>`);
        } else if (timings.embed_ms) {
          parts.push(`<span>🧠 embed: <strong style="color:var(--blue)">${timings.embed_ms}ms</strong></span>`);
        }
        if (timings.vector_search_ms) parts.push(`<span>🔍 $vectorSearch: <strong style="color:var(--purple)">${timings.vector_search_ms}ms</strong></span>`);
        if (timings.rerank_ms)        parts.push(`<span>🎯 rerank: <strong style="color:var(--orange)">${timings.rerank_ms}ms</strong></span>`);
        parts.push(`<span>⏱ total: <strong style="color:var(--text)">${total}</strong></span>`);
        stepTimes.innerHTML = parts.join('');

        clearInterval(_sf4TimerInt);
        const sf4TimerEl = document.getElementById('sf4Timer');
        if (sf4TimerEl) { sf4TimerEl.textContent = '✓ Done — ' + total; sf4TimerEl.style.color='var(--green)'; setTimeout(()=>{sf4TimerEl.textContent='';sf4TimerEl.style.color='';},3000); }
        btn.disabled = false;
        btn.textContent = 'Search again →';

        const results = document.getElementById('ch4Results');
        const semanticNodes = d.semantic_nodes || [];

        if (!d.embed_ok) {
          results.innerHTML = '<span style="color:var(--yellow)">⚠ VoyageAI not configured. Semantic search unavailable.</span>';
          return;
        }
        if (semanticNodes.length === 0) {
          results.innerHTML = '<span style="color:var(--text2)">No results found. Try a different question.</span>';
          return;
        }

        const headerLabel = d.reranked
          ? `Top ${semanticNodes.length} results after Voyage AI reranking — ordered by cross-encoder relevance:`
          : `${semanticNodes.length} semantically similar nodes — no keyword matching, just vector similarity:`;

        results.classList.add('has-result');
        results.innerHTML =
          `<div style="font-size:11px;color:var(--text3);margin-bottom:10px">${headerLabel}</div>` +
          semanticNodes.map((n, idx) => {
            const vsScore     = n.score        ? (n.score * 100).toFixed(0) + '%'         : '';
            const rerankScore = n.rerank_score != null ? n.rerank_score.toFixed(3)         : '';
            const types       = (n.types || []).slice(0, 2).map(t => t.split('/').pop().split('#').pop()).join(', ');
            const rankBadge   = d.reranked ? `<span style="color:var(--text3);font-size:9px;min-width:14px;text-align:right">#${idx+1}</span>` : '';
            const scoreBadge  = rerankScore
              ? `<span class="score" title="rerank score">${rerankScore}</span>`
              : (vsScore ? `<span class="score">${vsScore}</span>` : '');
            return `<span class="node-pill">
              ${rankBadge}
              <span>${n.label || n.uri}</span>
              ${types ? `<span style="color:var(--text3);font-size:10px">${types}</span>` : ''}
              ${scoreBadge}
            </span>`;
          }).join('');

        const unlockBtn = document.getElementById('ch4Unlock');
        unlockBtn.style.display = 'flex';
        setTimeout(() => { unlockBtn.disabled = false; }, 400);
      }, 250);
    }, 200);
  })
  .catch(() => {
    clearInterval(tickInterval);
    setSf4Step(1);
    setStatus('Request failed.', 0);
    barFill.style.background = 'var(--red)';
    btn.disabled = false;
    btn.textContent = 'Search again →';
    document.getElementById('ch4Results').innerHTML = '<span style="color:var(--red)">Request failed. Is the server running?</span>';
  });
}

// ── Chapter 5 ──────────────────────────────────────────────────────── //
function ch5SetQ(text) {
  document.getElementById('ch5Question').value = text;
}

let _sf5TimerInt = null;
function setSf5Step(step) {
  const ids    = ['s5a','s5b','s5c','s5r','s5d','s5e'];
  const labels = ['Question','Embed','$vectorSearch','Rerank','$graphLookup','Claude'];
  ids.forEach((id, i) => {
    const el = document.getElementById(id);
    if (!el) return;
    el.classList.remove('active','done');
    if (i + 1 < step) el.classList.add('done');
    if (i + 1 === step) el.classList.add('active');
  });
  clearInterval(_sf5TimerInt);
  const timerEl = document.getElementById('sf5Timer');
  if (step >= 1 && step <= ids.length) {
    const start = Date.now();
    const label = labels[step - 1];
    _sf5TimerInt = setInterval(() => {
      if (timerEl) timerEl.textContent = '⏱ ' + label + ' — ' + ((Date.now()-start)/1000).toFixed(1) + 's';
    }, 100);
  } else {
    if (timerEl) timerEl.textContent = '';
  }
}

function ch5Ask() {
  const q = document.getElementById('ch5Question').value.trim();
  if (!q) return;
  const btn = document.getElementById('ch5AskBtn');
  btn.disabled = true;
  btn.textContent = 'Thinking…';
  setSf5Step(2);

  document.getElementById('ch5Placeholder').style.display = 'none';
  document.getElementById('ch5AnswerWrap').style.display = 'block';
  document.getElementById('ch5Answer').innerHTML = '<span class="spin"></span> Querying MongoDB and building context…';

  // Stream via fetch (POST) + ReadableStream
  let answer = '';
  fetch('/api/graphrag/stream', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({question: q, max_depth: 2}),
  }).then(resp => {
    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buf = '';

    function pump() {
      return reader.read().then(({done, value}) => {
        if (done) {
          btn.disabled = false;
          btn.textContent = 'Ask →';
          return;
        }
        buf += decoder.decode(value, {stream: true});
        const lines = buf.split('\n');
        buf = lines.pop();
        lines.forEach(line => {
          if (!line.startsWith('data: ')) return;
          try {
            const ev = JSON.parse(line.slice(6));
            if (ev.type === 'progress') {
              // embed(2) vector(3) rerank(4) graph(5) llm(6)
              const stepMap = {embed:2, vector:3, rerank:4, graph:5, llm:6};
              if (stepMap[ev.step]) setSf5Step(stepMap[ev.step]);
              // Cache badge on embed step
              if (ev.step === 'embed' && ev.cache_info && ev.cache_info.hit) {
                const ci = ev.cache_info;
                const label = ci.type === 'exact'
                  ? '⚡ cache hit'
                  : `⚡ ~${Math.round((ci.similarity||0)*100)}% match`;
                const embedDetail = document.getElementById('s5b-detail');
                if (embedDetail) embedDetail.innerHTML = `<span style="color:var(--green);font-weight:700">${label}</span>`;
              }
              document.getElementById('ch5Answer').innerHTML =
                '<span style="color:var(--text3);font-size:12px"><span class="spin"></span> ' + (ev.detail || ev.step) + '</span>';
            } else if (ev.type === 'meta') {
              // Update embed detail from meta if not already set by cache badge
              const embedDetail = document.getElementById('s5b-detail');
              if (embedDetail && !embedDetail.querySelector('span[style]')) {
                const ci = ev.cache_info || {};
                if (ci.hit) {
                  const label = ci.type === 'exact' ? '⚡ cache hit' : `⚡ ~${Math.round((ci.similarity||0)*100)}% match`;
                  embedDetail.innerHTML = `<span style="color:var(--green);font-weight:700">${label}</span>`;
                }
              }
            } else if (ev.type === 'token') {
              answer += ev.text || '';
              document.getElementById('ch5Answer').innerHTML = marked.parse(answer);
            } else if (ev.type === 'done') {
              setSf5Step(7);
              clearInterval(_sf5TimerInt);
              const sf5TimerEl = document.getElementById('sf5Timer');
              if (sf5TimerEl) { sf5TimerEl.textContent = '✓ Answer ready'; sf5TimerEl.style.color='var(--green)'; setTimeout(()=>{sf5TimerEl.textContent='';sf5TimerEl.style.color='';},3000); }
              if (ev.answer) {
                answer = ev.answer;
                document.getElementById('ch5Answer').innerHTML = marked.parse(answer);
              }
              btn.disabled = false;
              btn.textContent = 'Ask →';
              const unlockBtn = document.getElementById('ch5Unlock');
              unlockBtn.style.display = 'flex';
              setTimeout(() => { unlockBtn.disabled = false; }, 400);
            } else if (ev.type === 'error') {
              clearInterval(_sf5TimerInt);
              const sf5TimerEl = document.getElementById('sf5Timer');
              if (sf5TimerEl) { sf5TimerEl.textContent = ''; }
              document.getElementById('ch5Answer').innerHTML = '<span style="color:var(--red)">' + (ev.error || ev.message || 'Error') + '</span>';
              btn.disabled = false;
              btn.textContent = 'Ask →';
            }
          } catch(err) {}
        });
        return pump();
      });
    }
    return pump();
  }).catch(() => {
    btn.disabled = false;
    btn.textContent = 'Ask →';
    if (!answer) {
      document.getElementById('ch5Answer').innerHTML = '<span style="color:var(--red)">Stream error. Is the server running?</span>';
    }
  });
}

// ── Theme toggle ──────────────────────────────────────────────────── //
function getTheme() {
  return localStorage.getItem('story_theme') || 'dark';
}

function applyTheme(t) {
  document.documentElement.setAttribute('data-theme', t);
  document.getElementById('themeToggle').textContent = t === 'dark' ? '☀️' : '🌙';
  // Re-render graph with updated colors if visible
  if (storyCy) {
    storyCy.style(buildCyStyle());
    const bg = getComputedStyle(document.documentElement).getPropertyValue('--cy-bg').trim();
    document.getElementById('storyGraphCy').style.background = bg;
  }
}

function toggleTheme() {
  const next = getTheme() === 'dark' ? 'light' : 'dark';
  localStorage.setItem('story_theme', next);
  applyTheme(next);
}

function resetStory() {
  if (!confirm('Start from Chapter 1? Your progress will be cleared.')) return;
  localStorage.removeItem(STORAGE_KEY);
  activeChapter = 1;
  if (storyCy) { storyCy.destroy(); storyCy = null; }
  // Reset Chapter 1 UI
  document.getElementById('revealDoc').classList.remove('open');
  document.getElementById('revealBtn').style.display = '';
  document.getElementById('ch1Unlock').disabled = true;
  renderNav();
  goToChapter(1);
}

// ── Story node tooltip ─────────────────────────────────────────────── //
var _stip = null;
function getStip() { return _stip || (_stip = document.getElementById('storyNodeTooltip')); }

function showStoryTooltip(data, x, y) {
  var tip = getStip(); if (!tip) return;
  var types = (data.types || []).join(', ') || '—';
  var props = Object.entries(data.properties || {}).slice(0, 5).map(function(e) {
    return '<div style="margin-top:2px"><span style="color:var(--purple);font-size:10px">' +
      e[0].split('/').pop() + '</span>: <span style="color:var(--text)">' +
      String(e[1]).substring(0, 50) + '</span></div>';
  }).join('');
  var score = data.score ? '<div style="margin-top:4px;font-size:10px;color:var(--purple)">similarity ' + (data.score * 100).toFixed(0) + '%</div>' : '';
  var hop = data.hop != null ? '<div style="font-size:10px;color:var(--orange);margin-top:2px">hop ' + data.hop + ' from root</div>' : '';

  tip.innerHTML =
    '<div style="font-weight:700;color:var(--blue);margin-bottom:3px">' + (data.label || data.short || '—') + '</div>' +
    '<div style="color:var(--text3);font-size:10px;margin-bottom:6px">' + types + '</div>' +
    '<div style="font-size:10px;color:var(--text3);text-transform:uppercase;letter-spacing:.4px;font-weight:600;margin-bottom:3px">Document shape</div>' +
    '<div style="background:var(--bg3);border:1px solid var(--border);border-radius:4px;padding:6px 8px;font-family:monospace;font-size:10px;line-height:1.7">' +
    '<span style="color:var(--text3)">uri:</span> <span style="color:var(--blue)">"' + (data.short || data.uri || '—') + '"</span><br>' +
    '<span style="color:var(--text3)">types:</span> <span style="color:var(--green)">[' + (data.types || []).map(function(t){return '"'+t+'"';}).join(', ') + ']</span>' +
    (props ? '<br><span style="color:var(--text3)">properties:</span><br>' + props : '') +
    '</div>' +
    hop + score;

  var tw = 300, th = tip.offsetHeight || 160;
  var px = x + 16, py = y - 10;
  if (px + tw > window.innerWidth - 12) px = x - tw - 12;
  if (py + th > window.innerHeight - 12) py = window.innerHeight - th - 12;
  tip.style.left = px + 'px';
  tip.style.top  = py + 'px';
  tip.style.display = 'block';
}

function hideStoryTooltip() { var t = getStip(); if (t) t.style.display = 'none'; }

// ── Cytoscape style builder (theme-aware) ─────────────────────────── //
function buildCyStyle() {
  const isDark = getTheme() === 'dark';
  const edgeColor  = isDark ? '#30363d' : '#c8d1da';
  const arrowColor = isDark ? '#58a6ff' : '#0969da';
  const labelColor = isDark ? '#8b949e' : '#52606d';
  const textBg     = isDark ? '#0d1117' : '#f6f8fa';
  return [
    {selector: 'node', style: {
      'background-color': 'data(color)',
      'label':            'data(label)',
      'color':            labelColor,
      'font-size':        '9px',
      'text-valign':      'bottom',
      'text-margin-y':    '4px',
      'width':            '28px',
      'height':           '28px',
      'border-width':     '1px',
      'border-color':     edgeColor,
      'text-background-color': textBg,
      'text-background-opacity': 0.7,
      'text-background-padding': '2px',
    }},
    {selector: 'node:selected', style: {
      'border-color': arrowColor,
      'border-width': '3px',
    }},
    {selector: 'edge', style: {
      'width':                 1,
      'line-color':            edgeColor,
      'target-arrow-color':    arrowColor,
      'target-arrow-shape':    'triangle',
      'curve-style':           'bezier',
      'font-size':             '8px',
      'label':                 'data(label)',
      'color':                 labelColor,
      'text-background-color': textBg,
      'text-background-opacity': 0.6,
      'text-background-padding': '1px',
    }},
  ];
}
(function init() {
  // Apply saved theme before anything renders
  applyTheme(getTheme());

  renderNav();
  goToChapter(1);

  // Ch1: if doc already revealed (returning user), re-enable button
  const unlocked = getUnlocked();
  if (unlocked.length > 1) {
    document.getElementById('ch1Unlock').disabled = false;
    document.getElementById('revealDoc').classList.add('open');
    document.getElementById('revealBtn').style.display = 'none';
  }

  // Start on highest unlocked chapter
  const highest = Math.max(...unlocked);
  if (highest > 1) goToChapter(highest);
})();

// ── Autoplay Controller (/story?autoplay=1) ───────────────────────────── //
(function() {
  const params = new URLSearchParams(window.location.search);
  if (!params.has('autoplay')) return;

  // ── Helpers ────────────────────────────────────────────────────────── //
  const AP_BAR_HTML = `
    <div id="apBar" style="display:none;position:fixed;bottom:24px;left:50%;transform:translateX(-50%);
      z-index:99999;background:#131920;border:1.5px solid #4fc08d;border-radius:12px;
      padding:11px 18px;box-shadow:0 10px 40px rgba(0,0,0,.65);font-size:12px;
      color:#e2e8f0;min-width:380px;max-width:600px;display:flex;gap:12px;align-items:center">
      <span id="apDot" style="width:8px;height:8px;border-radius:50%;background:#4fc08d;
        flex-shrink:0;animation:apPulse 1.2s ease-in-out infinite"></span>
      <div style="flex:1;min-width:0">
        <div style="font-size:10px;font-weight:700;color:#4fc08d;text-transform:uppercase;
          letter-spacing:.06em;margin-bottom:2px" id="apPhase">Story Mode</div>
        <div id="apMsg" style="white-space:nowrap;overflow:hidden;text-overflow:ellipsis">
          Starting autoplay…</div>
      </div>
      <div style="display:flex;gap:6px;flex-shrink:0">
        <button id="apPauseBtn" onclick="apTogglePause()"
          style="background:rgba(255,255,255,.08);border:1px solid rgba(255,255,255,.18);
          border-radius:5px;padding:2px 10px;font-size:11px;color:#e2e8f0;cursor:pointer">⏸</button>
        <button onclick="apStop()"
          style="background:rgba(248,81,73,.12);border:1px solid rgba(248,81,73,.35);
          border-radius:5px;padding:2px 10px;font-size:11px;color:#f07070;cursor:pointer">✕ Stop</button>
      </div>
    </div>
    <style>
      @keyframes apPulse{0%,100%{opacity:1;transform:scale(1)}50%{opacity:.4;transform:scale(.7)}}
    </style>`;

  document.body.insertAdjacentHTML('beforeend', AP_BAR_HTML);

  let _apRunning = false;
  let _apPaused  = false;

  window.apStop = function() {
    _apRunning = false;
    const b = document.getElementById('apBar');
    if (b) b.style.display = 'none';
  };
  window.apTogglePause = function() {
    _apPaused = !_apPaused;
    const btn = document.getElementById('apPauseBtn');
    if (btn) btn.textContent = _apPaused ? '▶' : '⏸';
    const dot = document.getElementById('apDot');
    if (dot) dot.style.animationPlayState = _apPaused ? 'paused' : 'running';
  };

  function apPhase(p) { const el = document.getElementById('apPhase'); if (el) el.textContent = p; }
  function apMsg(m)   { const el = document.getElementById('apMsg');   if (el) el.textContent = m; }

  function apDelay(ms) {
    return new Promise(resolve => {
      const start = Date.now();
      function tick() {
        if (!_apRunning) { resolve(); return; }
        if (_apPaused)   { setTimeout(tick, 200); return; }
        const elapsed = Date.now() - start;
        if (elapsed >= ms) resolve();
        else setTimeout(tick, Math.min(200, ms - elapsed));
      }
      tick();
    });
  }

  // Typewriter effect — looks human, adds natural variance
  function apType(el, text, speed=42) {
    return new Promise(resolve => {
      if (!el) { resolve(); return; }
      el.value = '';
      el.focus();
      let i = 0;
      function next() {
        if (!_apRunning) { resolve(); return; }
        if (_apPaused) { setTimeout(next, 200); return; }
        if (i >= text.length) { resolve(); return; }
        el.value += text[i++];
        el.dispatchEvent(new Event('input', {bubbles:true}));
        // Occasional pause at punctuation for realism
        const char = text[i - 1];
        const pause = (char === ',' || char === '.') ? speed * 4 : speed + Math.random() * 25;
        setTimeout(next, pause);
      }
      next();
    });
  }

  function apPollUntil(check, maxMs=35000, interval=500) {
    return new Promise(resolve => {
      const start = Date.now();
      function tick() {
        if (!_apRunning)                    { resolve(); return; }
        if (_apPaused)                      { setTimeout(tick, 200); return; }
        if (check())                        { resolve(); return; }
        if (Date.now() - start > maxMs)     { resolve(); return; }
        setTimeout(tick, interval);
      }
      tick();
    });
  }

  function apScrollTo(el) {
    if (el) el.scrollIntoView({ behavior: 'smooth', block: 'center' });
  }

  function apClick(el) {
    if (el && !el.disabled) {
      apScrollTo(el);
      el.click();
    }
  }

  // ── Story Mode autoplay sequence ──────────────────────────────────── //
  async function runStoryAutoplay() {
    _apRunning = true;
    document.getElementById('apBar').style.display = 'flex';
    await apDelay(1200);

    // ── Chapter 1: The Problem ─────────────────────────────────────── //
    apPhase('Chapter 1 / 5 — The Problem');
    apMsg('Showing the document model…');
    goToChapter(1);
    await apDelay(1500);

    const revBtn = document.getElementById('revealBtn');
    if (revBtn && revBtn.style.display !== 'none') {
      apScrollTo(revBtn);
      await apDelay(700);
      revealDoc();
    }
    await apDelay(3000);
    if (!_apRunning) return;

    apMsg('Continuing to Chapter 2…');
    const ch1Unlock = document.getElementById('ch1Unlock');
    apClick(ch1Unlock);
    await apDelay(1000);

    // ── Chapter 2: Store It ────────────────────────────────────────── //
    apPhase('Chapter 2 / 5 — Store It');
    apMsg('Waiting for graph data to load…');

    await apPollUntil(() => {
      const p = document.getElementById('ch2ScenarioPicker');
      return p && p.style.display !== 'none';
    }, 12000);
    await apDelay(1800);
    if (!_apRunning) return;

    // Pick the first scenario card
    apMsg('Selecting a scenario…');
    const firstCard = document.querySelector('.scenario-card');
    if (firstCard) {
      apScrollTo(firstCard);
      await apDelay(700);
      firstCard.click();
    }
    await apDelay(1500);

    // Continue to Chapter 3
    apMsg('Continuing to Chapter 3…');
    const ch2Unlock = document.getElementById('ch2Unlock');
    apClick(ch2Unlock);
    await apDelay(1200);

    // ── Chapter 3: Traverse It ────────────────────────────────────── //
    apPhase('Chapter 3 / 5 — Traverse It');
    apMsg('Running $graphLookup on the BOM…');

    await apPollUntil(() => {
      const p = document.getElementById('ch3Page');
      return p && p.classList.contains('active');
    }, 6000);
    await apDelay(1200);
    if (!_apRunning) return;

    const traverseBtn = document.getElementById('ch3TraverseBtn');
    apScrollTo(traverseBtn);
    await apDelay(600);
    ch3Traverse();

    apMsg('Waiting for graph results…');
    await apPollUntil(() => window._ch3Traversed === true, 25000);
    await apDelay(2800);
    if (!_apRunning) return;

    // Show tree view briefly, then back to graph
    apMsg('Switching to tree view…');
    ch3SwitchView('tree');
    await apDelay(3000);
    apMsg('Back to graph view…');
    ch3SwitchView('graph');
    await apDelay(2000);

    // Unlock Chapter 4
    apMsg('Continuing to Chapter 4…');
    const ch3Unlock = document.getElementById('ch3Unlock');
    if (ch3Unlock) {
      ch3Unlock.style.display = 'block';
      ch3Unlock.disabled = false;
      apScrollTo(ch3Unlock);
      await apDelay(600);
      ch3Unlock.click();
    } else {
      unlockChapter(4);
    }
    await apDelay(1200);

    // ── Chapter 4: Search It ──────────────────────────────────────── //
    apPhase('Chapter 4 / 5 — Search It');
    apMsg('Running semantic search with VoyageAI…');

    await apPollUntil(() => {
      const p = document.getElementById('ch4Page');
      return p && p.classList.contains('active');
    }, 6000);
    await apDelay(1200);
    if (!_apRunning) return;

    // Click the first chip to pick a quick question
    const chips4 = document.querySelectorAll('#ch4Chips .btn-outline-dark');
    if (chips4.length > 0) {
      apScrollTo(chips4[0]);
      await apDelay(500);
      chips4[0].click();
      await apDelay(600);
    }

    // Overwrite the textarea with the full scenario question (typewriter)
    const q4El = document.getElementById('ch4Question');
    if (q4El && activeScenario && activeScenario.ch4Question) {
      q4El.value = '';
      await apDelay(400);
      await apType(q4El, activeScenario.ch4Question, 38);
      await apDelay(700);
    }

    apMsg('Sending to VoyageAI + $vectorSearch + rerank…');
    const search4Btn = document.getElementById('ch4SearchBtn');
    apScrollTo(search4Btn);
    await apDelay(500);
    ch4Search();

    await apPollUntil(() => {
      const btn = document.getElementById('ch4SearchBtn');
      return btn && !btn.disabled && btn.textContent.includes('again');
    }, 35000);
    await apDelay(3500);
    if (!_apRunning) return;

    apMsg('Continuing to Chapter 5…');
    const ch4Unlock = document.getElementById('ch4Unlock');
    if (ch4Unlock) {
      ch4Unlock.style.display = 'block';
      ch4Unlock.disabled = false;
      apScrollTo(ch4Unlock);
      await apDelay(600);
      ch4Unlock.click();
    } else {
      unlockChapter(5);
    }
    await apDelay(1200);

    // ── Chapter 5: Ask It ─────────────────────────────────────────── //
    apPhase('Chapter 5 / 5 — Ask It');
    apMsg('Asking Claude about the graph…');

    await apPollUntil(() => {
      const p = document.getElementById('ch5Page');
      return p && p.classList.contains('active');
    }, 6000);
    await apDelay(1400);
    if (!_apRunning) return;

    // Click first chip
    const chips5 = document.querySelectorAll('#ch5Chips .btn-outline-dark');
    if (chips5.length > 0) {
      apScrollTo(chips5[0]);
      await apDelay(500);
      chips5[0].click();
      await apDelay(700);
    }

    // Type the full scenario question
    const q5El = document.getElementById('ch5Question');
    if (q5El && activeScenario && activeScenario.ch5Question) {
      q5El.value = '';
      await apDelay(400);
      await apType(q5El, activeScenario.ch5Question, 35);
      await apDelay(800);
    }

    apMsg('Claude is reasoning over the graph — this takes a moment…');
    const ask5Btn = document.getElementById('ch5AskBtn');
    apScrollTo(ask5Btn);
    await apDelay(500);
    ch5Ask();

    await apPollUntil(() => {
      const btn = document.getElementById('ch5AskBtn');
      return btn && !btn.disabled;
    }, 75000);
    await apDelay(5000);
    if (!_apRunning) return;

    // ── Transition to full demo ────────────────────────────────────── //
    apPhase('Story Mode complete');
    apMsg('Story done! Launching guided tour of full demo…');
    await apDelay(2500);

    window.location.href = '/?autoplay=tour';
  }

  window.addEventListener('load', () => setTimeout(runStoryAutoplay, 1000));
})();
</script>
</body>
</html>
"""


@app.route("/story")
def story():
    return render_template_string(STORY_HTML)


# ── Startup ─────────────────────────────────────────────────────────────── #

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=5090)
    parser.add_argument("--host", default="0.0.0.0")
    args = parser.parse_args()

    db = get_db()
    if db is None:
        print("ERROR: MONGODB_URI not set. Configure .env or export MONGODB_URI=...")
        sys.exit(1)

    ensure_indexes(db)
    start_cs()

    # Pre-warm the LLM connection in background so first demo query is fast
    def _warmup():
        time.sleep(3)  # let Flask finish starting
        ac = get_anthropic()
        if not ac:
            return
        model = os.environ.get("ANTHROPIC_MODEL", "claude-3-5-sonnet-20241022")
        try:
            ac.messages.create(model=model, max_tokens=5,
                               messages=[{"role": "user", "content": "hi"}])
            print("[demo] LLM warm-up complete")
        except Exception as e:
            print(f"[demo] LLM warm-up failed (non-fatal): {e}")
    threading.Thread(target=_warmup, daemon=True).start()

    print(f"\n[demo] KGStudio × MongoDB")
    print(f"[demo] Connected → {db.name}")
    print(f"[demo] VoyageAI: {'configured' if get_voyage() else 'NOT configured (VOYAGE_API_KEY missing)'}")
    print(f"[demo] Claude:   {'configured' if get_anthropic() else 'NOT configured (ANTHROPIC_API_KEY missing)'}")
    print(f"\n[demo] Open: http://localhost:{args.port}\n")
    app.run(host=args.host, port=args.port, debug=False, threaded=True)
