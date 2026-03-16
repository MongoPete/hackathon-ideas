# Manufacturing Knowledge Graph × MongoDB Atlas

A hackathon demo showing how **MongoDB Atlas** can be the single database behind a full manufacturing knowledge graph: triple storage, graph traversal, vector search, and AI-powered querying in one place — no separate graph DB or vector DB needed.

The demo uses three fictional manufacturing programs (AeroCorp aerospace, AutoForce automotive, MotoGroup trucks) as sample data, but the architecture applies to any industrial domain.

---

## Quick start

```bash
cd hackathon-idea

# 1. Configure (once)
cp .env.example .env
# Edit .env: set MONGODB_URI, VOYAGE_API_KEY, and ANTHROPIC_API_KEY

# 2. Run
./start.sh
```

Open **http://localhost:5090**. The script installs dependencies, seeds the database if empty, and starts the server.

### Commands

| Command | What it does |
|---------|----------------|
| `./start.sh` or `make start` | Install deps, seed if DB empty, start demo |
| `make seed` | Full re-seed (resets data) |
| `make run` | Run without re-seeding |

---

## What's in the demo

### Main demo (`/`)
A 6-tab UI covering the full story:

| Tab | What it shows |
|-----|--------------|
| **Overview** | Architecture diagram, document model, positioning |
| **Persistence** | Export/import RDF, live change stream sync |
| **Graph Explorer** | `$graphLookup` BOM traversal + Cytoscape.js |
| **GraphRAG** | Semantic search → graph context → Claude answer |
| **Agent** | Claude autonomously calls MongoDB tools to investigate |
| **Scale** | Bulk insert benchmarks |

A **guided tour** and **dark mode toggle** are available from the navbar.

> **Easter egg:** Triple-click "Manufacturing Knowledge Graph × MongoDB Atlas" in the navbar to open the **MongoDB Remembers** panel — shows live session memory: hot traversal paths, most-queried nodes, and recent question history stored in MongoDB.

### Story Mode (`/story`)
A progressive, chapter-by-chapter walkthrough designed for live demos. Each chapter unlocks only after the previous one is complete ("fog of war" UX).

| Chapter | What happens |
|---------|-------------|
| **1 – The Problem** | Frame the infrastructure challenge |
| **2 – Store It** | See live data stats, pick an investigation scenario |
| **3 – Traverse It** | Run `$graphLookup` from the scenario's anchor node, view graph or collapsible tree |
| **4 – Search It** | Semantic search with VoyageAI — watch embed → rerank → results |
| **5 – Ask It** | Claude answers a grounded question from the graph context |
| **6 – Full Picture** | The complete pipeline in one view |

Choosing a scenario in Chapter 2 (AeroCorp, AutoForce, MotoGroup, or Cross-Program) shapes everything that follows: the traversal node, the suggested questions, and Claude's framing.

---

## VoyageAI — what it's doing

Two capabilities are active:

**Embeddings (`voyage-3`, 1024 dims)**
Every query is embedded at search time and compared against pre-embedded graph nodes via `$vectorSearch`. Repeated queries are served from an in-memory cache (exact match → instant; fuzzy token match at ≥55% similarity → also instant with a `⚡` badge in the UI).

**Reranking (`rerank-2`)**
After `$vectorSearch` retrieves the top 10 candidates, Voyage AI's cross-encoder reranker re-scores them and returns the top 5 by true relevance — more accurate than cosine similarity alone. The rerank score is shown on each result node.

---

## How the pipeline works

```
Browser  →  Flask (demo.py)  →  graphrag / agent / embed  →  MongoDB + VoyageAI + Anthropic
```

### GraphRAG (Chapter 4 + 5 / GraphRAG tab)
```
1. embed_query_cached()    — VoyageAI voyage-3 (cached: exact → fuzzy → miss)
2. $vectorSearch           — top-10 candidates by cosine similarity
3. rerank_nodes()          — Voyage AI rerank-2 → top-5 by cross-encoder score
4. $graphLookup            — BOM subgraph from anchor node
5. build_context_string()  — assemble context for LLM
6. Claude Sonnet           — grounded answer
```

### Agent (Agent tab)
Claude runs a tool-use loop (up to 10 iterations) calling four MongoDB tools: `traverse_bom`, `semantic_search`, `get_node`, `find_ncs`. If the iteration cap is reached, it synthesises a best-effort answer from whatever it gathered.

---

## Project layout

| File | Role |
|------|------|
| `demo.py` | Flask app, all routes, single-page HTML/CSS/JS |
| `embed.py` | VoyageAI: embed, cache (`embed_query_cached`), `node_to_text`, vector index |
| `graphrag.py` | GraphRAG pipeline: embed → $vectorSearch → rerank → $graphLookup → Claude |
| `agent.py` | Multi-step agent: Anthropic tool use + four MongoDB tools |
| `adapter.py` | KGS ↔ MongoDB: export/import RDF, change stream watch |
| `seed.py` | Seeds triples, materialises nodes, embeds, creates vector index |
| `Makefile` | Shortcuts: `make start`, `make run`, `make seed` |
| `start.sh` | One-command startup |
| `.env` | Your secrets (from `.env.example`). Not committed. |
| `OVERVIEW.md` | Architecture, collections, and design notes |
| `DEMO_PLAYBOOK.md` | Step-by-step live demo script |

---

## Data model

- **`graph_triples`** — RDF triples (s, p, o, graphId, tenant_id) for KGStudio interop
- **`graph_nodes`** — One doc per node: uri, label, types, properties, connections (edges), embedding (VoyageAI 1024d)

Nodes are materialised from triples via `$merge`. Embeddings are written by `seed.py` and used by GraphRAG and the agent's `semantic_search` tool.

Three manufacturing graphs are seeded:

| Graph ID | Description |
|----------|-------------|
| `aerocorp-a900x-bom` | A900X wing spar BOM + NC annotations |
| `autoforce-t150-powertrain` | T-150 Falcon V8 powertrain BOM |
| `motogroup-ranger-bom` | Ranger body-in-white BOM |

---

## Prerequisites

- **Python 3.9+**
- **MongoDB Atlas** cluster
- **VoyageAI** API key (required — embeddings + reranking)
- **Anthropic** API key (optional — enables GraphRAG answers and Agent tab)

---

## Troubleshooting

- **"DB not connected"** — Check `MONGODB_URI` and Atlas cluster status
- **Semantic search returns nothing** — Run `python seed.py` and wait 1–2 min for the vector index to build
- **GraphRAG / Agent show "API key not configured"** — Set `ANTHROPIC_API_KEY` in `.env`
- **Graph traversal shows 0 nodes** — Use the dropdown to pick a URI that exists in `graph_nodes`

For architecture detail see **OVERVIEW.md**. For a live demo script see **DEMO_PLAYBOOK.md**.
