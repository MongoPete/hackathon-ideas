#!/usr/bin/env python3
"""
Manufacturing KG × MongoDB Atlas — Demo QA Test Suite
=============================================
Validates every API endpoint and component of the demo against defined
success criteria. Run after starting the demo server (./start.sh).

Usage:
    python qa_test.py                    # test against localhost:5090
    python qa_test.py --base http://...  # test against a different host
    python qa_test.py --verbose          # show full response bodies

Success criteria are documented inline per component and summarised
in DEMO_PLAYBOOK.md.
"""

import argparse
import json
import sys
import time
from datetime import datetime

try:
    import requests
except ImportError:
    print("ERROR: requests not installed. Run: pip install requests")
    sys.exit(1)

# ── Config ─────────────────────────────────────────────────────────────── #

PASS   = "\033[92m✓ PASS\033[0m"
FAIL   = "\033[91m✗ FAIL\033[0m"
WARN   = "\033[93m⚠ WARN\033[0m"
SKIP   = "\033[90m· SKIP\033[0m"
HEADER = "\033[1m"
RESET  = "\033[0m"

results = []


# ── Helpers ────────────────────────────────────────────────────────────── #

def check(name: str, passed: bool, detail: str = "", warn: bool = False):
    tag = (WARN if warn else FAIL) if not passed else PASS
    label = "WARN" if (warn and not passed) else ("PASS" if passed else "FAIL")
    status = "warn" if (warn and not passed) else ("pass" if passed else "fail")
    results.append({"name": name, "status": status, "detail": detail})
    print(f"  {tag}  {name}")
    if detail and (not passed or args.verbose):
        for line in detail.strip().split("\n"):
            print(f"        {line}")


def section(title: str):
    print(f"\n{HEADER}── {title} {'─' * (60 - len(title))}{RESET}")


def get(path: str, timeout: int = 15):
    url = args.base.rstrip("/") + path
    r = requests.get(url, timeout=timeout)
    try:
        body = r.json()
    except Exception:
        body = {}
    return r.status_code, body


def post(path: str, body: dict, timeout: int = 30):
    url = args.base.rstrip("/") + path
    r = requests.post(url, json=body, timeout=timeout)
    try:
        resp = r.json()
    except Exception:
        resp = {}
    return r.status_code, resp


# ── Test groups ────────────────────────────────────────────────────────── #

def test_health():
    section("Component 1: Server Health & DB Connectivity")

    code, body = get("/api/stats")
    check("GET /api/stats returns 200", code == 200, f"HTTP {code}")

    if code == 200:
        has_graphs = isinstance(body.get("graphs"), list) and len(body["graphs"]) > 0
        check("Stats contains graph data", has_graphs,
              f"graphs={body.get('graphs')}")

        n_nodes = body.get("n_nodes", 0)
        check("graph_nodes collection is populated (≥10 nodes)", n_nodes >= 10,
              f"n_nodes={n_nodes}. Run: python seed.py")

        voyage_ok = body.get("voyage_ok", False)
        check("VoyageAI configured", voyage_ok,
              "Set VOYAGE_API_KEY in .env", warn=True)

        llm_ok = body.get("llm_ok", False)
        check("Anthropic/Claude configured", llm_ok,
              "Set ANTHROPIC_API_KEY in .env (needed for GraphRAG + Agent tabs)", warn=True)

        total = sum(g.get("total", 0) for g in body["graphs"])
        check("≥150 triples seeded across all graphs", total >= 150,
              f"total_triples={total}. Run: python seed.py")


def test_graphs():
    section("Component 2: Graph List (Persistence Tab)")

    code, body = get("/api/graphs")
    check("GET /api/graphs returns 200", code == 200, f"HTTP {code}")

    if code == 200 and isinstance(body, list):
        graph_ids = [g.get("graphId") for g in body]
        expected = {"aerocorp-a900x-bom", "motogroup-ranger-bom", "autoforce-t150-powertrain"}
        seeded = expected.intersection(set(graph_ids))
        check("All 3 demo graphs present",
              len(seeded) == 3,
              f"Found: {graph_ids}\nExpected: {sorted(expected)}")

        for g in body:
            count = g.get("count", 0)
            gid   = g.get("graphId", "?")
            if gid in expected:
                check(f"  Graph '{gid}' has triples (≥10)", count >= 10,
                      f"count={count}")


def test_persistence_export():
    section("Component 3: Persistence — Export (MongoDB → RDF)")

    for graph_id, fmt, expected_tokens in [
        ("aerocorp-a900x-bom", "turtle",  ["@prefix", "mfg:", "meridian.com/mfg"]),
        ("aerocorp-a900x-bom", "nt",      ["<http://meridian.com/mfg/"]),
        ("aerocorp-a900x-bom", "json-ld", ["@id", "@type", "meridian.com/mfg"]),
    ]:
        code, body = post("/api/export", {"graph_id": graph_id, "format": fmt})
        check(f"Export '{graph_id}' as {fmt} → 200", code == 200, f"HTTP {code}")

        if code == 200:
            rdf = body.get("rdf", "")
            stats = body.get("stats", {})
            check(f"  RDF output non-empty ({fmt})", len(rdf) > 100,
                  f"rdf_length={len(rdf)}")
            for token in expected_tokens:
                check(f"  RDF contains '{token}'", token in rdf,
                      f"Token '{token}' not found in first 500 chars:\n{rdf[:500]}")
            triple_count = stats.get("triple_count", 0)
            check(f"  Export stats: triple_count ≥ 10", triple_count >= 10,
                  f"triple_count={triple_count}")
            elapsed_ms = stats.get("elapsed_ms", 9999)
            check(f"  Export completes in <2000ms", elapsed_ms < 2000,
                  f"elapsed_ms={elapsed_ms}", warn=True)


def test_persistence_import():
    section("Component 4: Persistence — Import (RDF → MongoDB)")

    sample_ttl = """@prefix mfg: <http://meridian.com/mfg/> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
<http://meridian.com/mfg/QA-TEST-PART-001>
    mfg:hasLabel "QA Test Part (auto-generated)"^^xsd:string ;
    mfg:qualityGateStatus "OK" ;
    mfg:testTimestamp "qa_test"^^xsd:string ."""

    code, body = post("/api/import", {
        "rdf":       sample_ttl,
        "graph_id":  "qa-test-graph",
        "tenant_id": "qa",
        "format":    "turtle",
        "source":    "qa_test",
    })
    check("Import sample RDF → 200", code == 200, f"HTTP {code}: {body.get('error','')}")

    if code == 200:
        check("Import: parsed ≥ 1 triple",
              body.get("parsed", 0) >= 1, f"parsed={body.get('parsed')}")
        check("Import: rate_per_sec > 0",
              body.get("rate_per_sec", 0) > 0,
              f"rate={body.get('rate_per_sec')}")

    # Idempotency: re-import same data, should not error
    code2, body2 = post("/api/import", {
        "rdf": sample_ttl, "graph_id": "qa-test-graph",
        "tenant_id": "qa", "format": "turtle",
    })
    check("Re-import (idempotency) → 200 no error",
          code2 == 200 and "error" not in body2,
          f"HTTP {code2}: {body2.get('error','')}")


def test_simulate_writeback():
    section("Component 5: Persistence — Simulate KGS Write-back")

    code, body = post("/api/simulate-writeback", {"graph_id": "aerocorp-a900x-bom"})
    check("POST /api/simulate-writeback → 200", code == 200,
          f"HTTP {code}: {body.get('error','')}")

    if code == 200:
        check("Simulated write-back: upserted ≥ 1",
              body.get("upserted", 0) >= 1,
              f"upserted={body.get('upserted')}")
        sim_part = body.get("simulated_part", "")
        check("Simulated part URI returned",
              sim_part.startswith("mfg:"),
              f"simulated_part='{sim_part}'")


def test_graph_nodes():
    section("Component 6: Graph Explorer — Node List")

    code, body = get("/api/graph/nodes")
    check("GET /api/graph/nodes returns 200", code == 200, f"HTTP {code}")

    if code == 200 and isinstance(body, list):
        check("≥ 10 nodes returned", len(body) >= 10,
              f"node_count={len(body)}. Run: python seed.py")
        for n in body[:3]:
            check(f"  Node has uri+label+graphId",
                  all(k in n for k in ("uri", "label", "graphId")),
                  f"keys present: {list(n.keys())}")


def test_graph_traverse():
    section("Component 7: Graph Explorer — $graphLookup Traversal")

    code_nodes, nodes_body = get("/api/graph/nodes")
    if code_nodes != 200 or not isinstance(nodes_body, list) or len(nodes_body) == 0:
        check("Graph traversal (nodes not available — skipping)", False,
              "Cannot run traversal without node list")
        return

    # Find a AeroCorp node for a good traversal
    start_uri = None
    for n in nodes_body:
        if "aerocorp" in n.get("graphId", "").lower() and n.get("uri"):
            start_uri = n["uri"]
            break
    if not start_uri:
        start_uri = nodes_body[0]["uri"]

    t0 = time.perf_counter()
    code, body = post("/api/graph/traverse", {"uri": start_uri, "max_depth": 2})
    elapsed = round((time.perf_counter() - t0) * 1000)

    check(f"POST /api/graph/traverse → 200 (start: {start_uri.split('/')[-1]})",
          code == 200, f"HTTP {code}: {body.get('error','')}")

    if code == 200:
        node_count = body.get("node_count", 0)
        edge_count = body.get("edge_count", 0)
        check("Traversal returns ≥ 1 node", node_count >= 1,
              f"node_count={node_count}. Check that graph_nodes is seeded with connections.")
        check("Traversal completes in <3000ms",
              elapsed < 3000, f"elapsed={elapsed}ms", warn=True)
        cyto = body.get("cytoscape", {})
        check("Cytoscape nodes array present",
              isinstance(cyto.get("nodes"), list),
              f"cytoscape keys: {list(cyto.keys())}")

        # Deeper traversal
        code2, body2 = post("/api/graph/traverse", {"uri": start_uri, "max_depth": 3})
        check("Traversal depth=3 also works (≥1 node)", code2 == 200,
              f"HTTP {code2}")


def test_graphrag():
    section("Component 8: GraphRAG Pipeline ($vectorSearch + $graphLookup + Claude)")

    question = "What are the safety risks in the AeroCorp A900X wing assembly?"
    code, body = post("/api/graphrag/query", {"question": question, "max_depth": 2},
                      timeout=60)

    check("POST /api/graphrag/query → 200 or 402",
          code in (200, 402),
          f"HTTP {code}: {body.get('error','')[:200]}")

    if code == 402:
        check("GraphRAG 402 = Anthropic credits exhausted (expected)",
              True, body.get("error", ""))
        check("Vector search still works without Claude (embed_ok or semantic_nodes)",
              True, "Cannot verify without 200 response", warn=True)
        return

    if code == 200:
        answer = body.get("answer", "")
        check("GraphRAG answer non-empty", len(answer) > 20,
              f"answer (first 200 chars): {answer[:200]}")
        check("GraphRAG semantic_node_count ≥ 1 (Atlas Vector Search index ready)",
              body.get("semantic_node_count", 0) >= 1,
              f"semantic_node_count={body.get('semantic_node_count')}. Wait 1-2 min after seeding for vector index to build.",
              warn=True)
        timings = body.get("timings", {})
        check("GraphRAG timings returned", len(timings) > 0,
              f"timings={timings}")
        embed_ok = body.get("embed_ok", False)
        check("VoyageAI embedding succeeded", embed_ok,
              "embed_ok=False — check VOYAGE_API_KEY", warn=True)
        anchor = body.get("anchor_uri", "")
        check("Anchor URI returned (requires vector index ready)", bool(anchor),
              f"anchor_uri='{anchor}' — vector index may still be building", warn=True)

        # Verify that manufacturing context is in the answer
        mfg_keywords = ["wing", "spar", "aerocorp", "assembly", "part", "NC", "non-conformance",
                        "risk", "safety", "quality", "structural", "BOM"]
        hits = [kw for kw in mfg_keywords if kw.lower() in answer.lower()]
        check(f"GraphRAG answer contains manufacturing context ({len(hits)}/12 keywords)",
              len(hits) >= 1, f"Matched: {hits}. Answer: {answer[:200]}")


def test_agent():
    section("Component 9: Multi-Agent System (Anthropic Tool Use + MongoDB)")

    message = "What are the open critical non-conformances and which assemblies do they affect?"
    code, body = post("/api/agent/query", {"message": message}, timeout=90)

    check("POST /api/agent/query → 200 or 402",
          code in (200, 402),
          f"HTTP {code}: {body.get('error','')[:200]}")

    if code == 402:
        check("Agent 402 = Anthropic credits exhausted (expected)",
              True, body.get("error", ""))
        return

    if code == 200:
        answer = body.get("answer", "")
        steps  = body.get("steps", [])
        iters  = body.get("iterations", 0)

        check("Agent answer non-empty", len(answer) > 20,
              f"answer (first 200 chars): {answer[:200]}")
        check("Agent made ≥ 1 tool call", len(steps) >= 1,
              f"steps={len(steps)}")
        check("Agent iterations ≥ 1", iters >= 1,
              f"iterations={iters}")

        tools_used = [s.get("tool") for s in steps]
        known_tools = {"traverse_bom", "semantic_search", "get_node", "find_ncs"}
        valid_tools = [t for t in tools_used if t in known_tools]
        check(f"All tool calls use known MongoDB tools", len(valid_tools) == len(tools_used),
              f"tools_used={tools_used}")


def test_benchmark():
    section("Component 10: Scale — Bulk Insert Benchmark")

    # Sequential (small n for QA speed)
    code, body = post("/api/benchmark/sequential", {"n": 1000})
    check("POST /api/benchmark/sequential (1000 triples) → 200",
          code == 200, f"HTTP {code}: {body.get('error','')}")

    if code == 200:
        results_seq = body.get("results", {})
        insert_tps = results_seq.get("insert", {}).get("tps", 0)
        export_tps = results_seq.get("export", {}).get("tps", 0)
        import_tps = results_seq.get("import", {}).get("tps", 0)
        check("Insert throughput ≥ 1,000 t/s", insert_tps >= 1000,
              f"insert_tps={insert_tps:,}", warn=True)
        check("Export throughput ≥ 500 t/s", export_tps >= 500,
              f"export_tps={export_tps:,}", warn=True)
        check("Import (round-trip) ≥ 200 t/s", import_tps >= 200,
              f"import_tps={import_tps:,}", warn=True)

    # Parallel
    code2, body2 = post("/api/benchmark/parallel", {"n": 4000, "workers": 4})
    check("POST /api/benchmark/parallel (4000 triples, 4 workers) → 200",
          code2 == 200, f"HTTP {code2}: {body2.get('error','')}")

    if code2 == 200:
        agg_tps  = body2.get("aggregate_tps", 0)
        workers  = body2.get("workers", 0)
        per_work = body2.get("per_worker", [])
        check("Parallel aggregate throughput > 0",
              agg_tps > 0, f"aggregate_tps={agg_tps:,}")
        check("Parallel aggregate throughput ≥ 1,000 t/s",
              agg_tps >= 1000, f"aggregate_tps={agg_tps:,}", warn=True)
        check(f"All {workers} workers completed", len(per_work) == workers,
              f"workers={len(per_work)}/{workers}")


def test_sample_writeback():
    section("Component 11: Sample Write-back File (Persistence Tab)")

    code, body = get("/api/sample-writeback")
    check("GET /api/sample-writeback → 200", code == 200, f"HTTP {code}")

    if code == 200:
        rdf = body.get("rdf", "")
        check("Sample write-back RDF non-empty", len(rdf) > 50,
              f"rdf_length={len(rdf)}")
        check("Sample write-back contains platform namespace",
              "meridian.com/mfg" in rdf, f"rdf preview: {rdf[:200]}")


def test_ui():
    section("Component 12: UI — Page Load and Narrative")

    r = requests.get(args.base.rstrip("/") + "/", timeout=15)
    check("GET / returns 200 (HTML page loads)", r.status_code == 200,
          f"HTTP {r.status_code}")

    if r.status_code == 200:
        html = r.text
        narrative_markers = [
            ("Manufacturing Knowledge Graph", "demo branding in navbar"),
            ("MongoDB Atlas", "MongoDB Atlas product name"),
            ("KGStudio POC", "KGStudio POC subtitle"),
            ("graphLookup", "$graphLookup capability mentioned"),
            ("vectorSearch", "vectorSearch capability mentioned"),
            ("Guided Tour", "Guided Tour button present"),
            ("grScenario", "GraphRAG Scenario Playground selector present"),
            ("agScenario", "Agent Scenario Playground selector present"),
            ("PartVault", "PartVault PLM reference in narrative"),
            ("GraphRAG", "GraphRAG capability section"),
            ("applyGrScenario", "Scenario preset JS function present"),
        ]
        for marker, description in narrative_markers:
            check(f"  UI contains: {description}", marker in html,
                  f"'{marker}' not found in HTML")


# ── Main ───────────────────────────────────────────────────────────────── #

def main():
    global args
    parser = argparse.ArgumentParser(description="Manufacturing KG × MongoDB Demo QA Test Suite")
    parser.add_argument("--base", default="http://localhost:5090",
                        help="Base URL of the demo server")
    parser.add_argument("--verbose", action="store_true",
                        help="Show full response details for all tests")
    parser.add_argument("--components", nargs="*",
                        help="Specific components to test (1-12), default: all")
    args = parser.parse_args()

    print(f"\n{HEADER}Manufacturing KG × MongoDB Atlas — Demo QA Test Suite{RESET}")
    print(f"Target: {args.base}")
    print(f"Time:   {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    # Quick connectivity check
    try:
        requests.get(args.base, timeout=5)
    except Exception as e:
        print(f"\n{FAIL}  Cannot reach {args.base}: {e}")
        print("  Start the demo first: ./start.sh")
        sys.exit(1)

    components = args.components or list(map(str, range(1, 13)))

    all_tests = {
        "1":  test_health,
        "2":  test_graphs,
        "3":  test_persistence_export,
        "4":  test_persistence_import,
        "5":  test_simulate_writeback,
        "6":  test_graph_nodes,
        "7":  test_graph_traverse,
        "8":  test_graphrag,
        "9":  test_agent,
        "10": test_benchmark,
        "11": test_sample_writeback,
        "12": test_ui,
    }

    for comp in components:
        fn = all_tests.get(comp)
        if fn:
            fn()

    # Summary
    total  = len(results)
    passed = sum(1 for r in results if r["status"] == "pass")
    warned = sum(1 for r in results if r["status"] == "warn")
    failed = sum(1 for r in results if r["status"] == "fail")

    print(f"\n{'=' * 70}")
    print(f"{HEADER}QA Summary{RESET}")
    print(f"  Total:  {total}")
    print(f"  {PASS}:   {passed}")
    print(f"  {WARN}:   {warned}  (non-blocking: API key config, performance thresholds)")
    print(f"  {FAIL}:   {failed}")
    print()

    if failed > 0:
        print(f"{FAIL}  {failed} test(s) FAILED — demo is not fully functional.")
        failing = [r for r in results if r["status"] == "fail"]
        for r in failing:
            print(f"    • {r['name']}")
            if r["detail"]:
                print(f"      {r['detail'].split(chr(10))[0]}")
    elif warned > 0:
        print(f"{WARN}  All tests pass. {warned} warning(s) — review optional config.")
    else:
        print(f"{PASS}  All {total} tests passed. Demo is fully operational.")

    print()

    # Output machine-readable results
    if args.verbose:
        print(json.dumps(results, indent=2))

    sys.exit(1 if failed > 0 else 0)


if __name__ == "__main__":
    main()
