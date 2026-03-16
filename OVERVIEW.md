# KGStudio × MongoDB — Unified POC

## What This Project Does

This is a demo showing how **MongoDB Atlas** serves as the enterprise data layer alongside **KGStudio**. Graph Studio is a **comprehensive knowledge graph tool** that integrates data from structured and unstructured sources and provides tools to **create ontologies**, **map data**, and **generate dashboards** — with powerful in-memory OWL reasoning and SHACL validation at its core. This POC demonstrates how MongoDB Atlas complements Graph Studio with scalable triple storage, native graph traversal (`$graphLookup`), and vector search — all in a single, operationally mature platform.

### Core Positioning: MongoDB + Graph Studio

One MongoDB collection replaces what would otherwise require three separate databases:

| Concern | Without MongoDB | With MongoDB |
|---|---|---|
| Triple Store (RDF/KGS interop) | Separate RDF store | `graph_triples` collection |
| Graph Traversal | Neo4j or custom engine | `$graphLookup` on `graph_nodes` |
| Vector/Semantic Search | Pinecone / Elasticsearch | `$vectorSearch` on `graph_nodes.embedding` |
| Reranking | Separate reranker service | Voyage AI `rerank-2` in the GraphRAG pipeline |

---

## Architecture

### Two Collections

**`graph_triples`** — RDF triple store for KGStudio interop
```json
{
  "s": "http://meridian.com/mfg/WING-SPAR-001",
  "p": "http://meridian.com/mfg/hasParent",
  "o": "http://meridian.com/mfg/FWD-WING-BOX",
  "graphId": "aerocorp-a900x-bom",
  "tenant_id": "aerocorp"
}
```

**`graph_nodes`** — Materialised document graph (aggregated from triples via `$merge`)
```json
{
  "uri": "http://meridian.com/mfg/WING-SPAR-001",
  "label": "Wing Spar Assembly",
  "types": ["StructuralPart", "FlightCriticalPart"],
  "properties": {"material": "Ti-6Al-4V", "weight_kg": "142.5"},
  "connections": [
    {"predicate": "http://meridian.com/mfg/hasParent", "object": "http://meridian.com/mfg/FWD-WING-BOX"}
  ],
  "embedding": [0.038, -0.015, ...],
  "graphId": "aerocorp-a900x-bom"
}
```

### Seeding Flow

```
seed triples  →  materialise nodes ($merge)  →  embed with VoyageAI voyage-3  →  create Atlas Vector Search index
```

---

## GraphRAG Pipeline

```
1. embed_query_cached()   — VoyageAI voyage-3, 1024 dims
                            Level 1: exact string match (no API call, embed_ms=0)
                            Level 2: Jaccard fuzzy match ≥55% (no API call, ⚡ badge in UI)
                            Level 3: cache miss → call Voyage AI, store result
2. $vectorSearch          — top-10 candidates by cosine similarity
3. rerank_nodes()         — Voyage AI rerank-2 cross-encoder → top-5 by relevance score
4. $graphLookup           — BOM subgraph from anchor node, max_depth=2
5. build_context_string() — combines semantic nodes + graph nodes for LLM
6. Claude Sonnet          — grounded answer, grounded in retrieved structure
```

The two-level cache means chip questions clicked a second time in Chapter 4/5 return instantly. The reranker improves result quality over raw cosine similarity — especially for queries that use industry jargon or abbreviations.

---

## Agent System

The multi-step agent uses Anthropic tool use with 4 tools, each mapping to a MongoDB operation:

| Tool | MongoDB Operation | Purpose |
|---|---|---|
| `traverse_bom` | `$graphLookup` | Walk BOM hierarchy from a starting node |
| `semantic_search` | `$vectorSearch` | Find semantically relevant nodes by meaning |
| `get_node` | `findOne` | Look up a specific node by URI |
| `find_ncs` | `find` with filter | Find non-conformances by severity/status |

The agent runs up to **10 iterations**. If the cap is reached, it makes one final synthesis call to Claude with all gathered tool results rather than returning an empty error.

---

## Project Files

| File | Purpose |
|---|---|
| `demo.py` | Flask app (port 5090) — main demo + Story Mode, all routes, inline HTML/CSS/JS |
| `embed.py` | VoyageAI: `embed_texts()`, `embed_query_cached()` (two-level cache), `node_to_text()`, `create_vector_index()` |
| `graphrag.py` | GraphRAG engine: `rerank_nodes()`, `run_graphrag()`, `run_graphrag_stream()` |
| `agent.py` | Multi-step agent: Anthropic tool use, 4 MongoDB tools, graceful cap fallback |
| `adapter.py` | KGS ↔ MongoDB: `export_graph()`, `import_rdf()`, `watch_changes()` |
| `seed.py` | Seeds 3 manufacturing graphs + materialises nodes + embeds with VoyageAI |
| `.env.example` | Template for env vars |
| `requirements.txt` | Python dependencies |

---

## Demo Entry Points

| URL | What it is |
|-----|-----------|
| `http://localhost:5090/` | Main demo — 6-tab UI with guided tour and dark mode |
| `http://localhost:5090/story` | Story Mode — progressive chapter-by-chapter walkthrough |

### Story Mode Chapters

| Chapter | Content |
|---------|---------|
| **1 – The Problem** | Frame the infrastructure challenge |
| **2 – Store It** | Live data stats + scenario picker (AeroCorp, AutoForce, MotoGroup, Cross-Program) |
| **3 – Traverse It** | `$graphLookup` from the scenario's anchor node; Graph + Tree views |
| **4 – Search It** | Semantic search with VoyageAI; shows embed → $vectorSearch → rerank → results with cache badge |
| **5 – Ask It** | Claude answers a grounded question using the full GraphRAG pipeline |
| **6 – Full Picture** | Complete architecture in one view |

Choosing a scenario in Chapter 2 propagates through all subsequent chapters: traversal URI, suggested questions, and Claude's framing are all scenario-specific.

### Easter Egg

Triple-click **"Manufacturing Knowledge Graph × MongoDB Atlas"** in the main demo navbar to open the **MongoDB Remembers** panel. It shows live session memory persisted in MongoDB:
- Hot traversal paths (most-traversed edges with counts)
- Top anchor nodes (most-queried starting points)
- Recent question history with timings

This is a live demo point: MongoDB isn't just storing the graph — it's also logging how the graph is being used, in real time.

---

## Data

Three manufacturing graphs seeded:

| Graph ID | Tenant | Description |
|---|---|---|
| `aerocorp-a900x-bom` | aerocorp | Wing spar BOM + NC annotations (78 triples) |
| `motogroup-ranger-bom` | gm | Body-in-white BOM (39 triples) |
| `autoforce-t150-powertrain` | autoforce | Powertrain BOM (39 triples) |

Total: 156 triples → 30 materialised nodes → 30 VoyageAI embeddings

---

## Key Technical Decisions

1. **Dual representation** — Same graph stored as triples (RDF/OWL interop) AND as documents (native MongoDB queries). `graph_nodes` is materialised from `graph_triples` via `$merge`.

2. **`_id` = URI** — `graph_nodes` uses the URI as `_id` so `$merge` can upsert without a separate unique index.

3. **`connections.object` → `uri`** — The edge traversal path for `$graphLookup`. Each node's `connections` array contains `{predicate, object}` pairs where `object` is a URI pointing to another node's `_id`/`uri`.

4. **Two-level embedding cache** — `embed_query_cached()` in `embed.py` checks exact match first, then Jaccard token similarity (≥55% threshold) before calling Voyage AI. Cache lives in-process; resets on server restart.

5. **Reranking as a demo hook** — `rerank-2` is a cross-encoder: it reads both the query and each document together, making it more accurate than embedding cosine similarity alone. This is a concrete showcase of Voyage AI's full retrieval stack beyond just embeddings.

6. **Agent graceful cap** — When the agent hits `max_iterations=10`, it sends all gathered tool results back to Claude with a prompt to synthesise the best possible answer rather than returning an empty error.

7. **Idempotent upserts** — `seed.py` and `adapter.py` use `$set`/`$setOnInsert` to safely re-run without duplicates. `created_at` is excluded from `$set` to avoid conflict with `$setOnInsert`.

---

## Known Issues / Notes

- **ANTHROPIC_API_KEY** — Must be set in `.env` for GraphRAG AI answers and Agent tab. Without it, those features show placeholder messages.
- **Vector search index** — After seeding, the Atlas Vector Search index takes 1–2 minutes to build. Semantic search returns empty results until it's ready.
- **Graph traversal returns 0 nodes** — The URI must exist in `graph_nodes`. Use the dropdown (populated from `/api/graph/nodes`) to select valid nodes.
- **Python version** — Requires Python 3.9+. Type annotations in `embed.py` use `Optional[str]` / `Tuple` for 3.9 compatibility.
