# Manufacturing Knowledge Graph × MongoDB Atlas — Demo Playbook

## Purpose & Audience

This is the single source of truth for running the **Manufacturing KG × MongoDB Atlas** demo. It defines:
- The **story arc** and narrative framing from the platform's perspective
- **Success criteria** per component (used by both humans and `qa_test.py`)
- **Step-by-step demo script** for live presentation
- **Feedback loop** instructions for iterating the demo

**Primary audience:** MongoDB SEs, solution engineers, and industrial software teams evaluating MongoDB Atlas as an enterprise data layer for knowledge graph deployments.

---

## The Story in One Sentence

> **MongoDB Atlas is the enterprise data layer that enables KGStudio at scale — one Atlas cluster replaces a triple store, a graph database, and a vector store, while adding AI-ready GraphRAG, reranking, and multi-agent capabilities.**

---

## Two Ways to Run the Demo

### Option A: Story Mode (`/story`) — recommended for live demos
A progressive chapter-by-chapter walkthrough. Each chapter unlocks only after completing the previous one. Designed to reveal complexity gradually so the audience is never overwhelmed.

Use this when: presenting to executives or stakeholders for the first time.

### Option B: Main Demo (`/`) — recommended for technical deep-dives
Full 6-tab UI with guided tour, all features accessible at once.

Use this when: presenting to engineers, doing a technical exploration, or demoing specific components.

---

## Story Arc

### Story Mode chapters (Option A)

| Chapter | What it covers | Unlock condition |
|---------|----------------|-----------------|
| **1 – The Problem** | Frame the infrastructure challenge | Read and continue |
| **2 – Store It** | Live data stats + pick an investigation scenario | Choose a scenario |
| **3 – Traverse It** | `$graphLookup` from the scenario's anchor node; Graph + Tree views | Run the traversal |
| **4 – Search It** | Semantic search: embed → $vectorSearch → rerank → results | Run a search |
| **5 – Ask It** | Claude answers a grounded question using the full pipeline | Get an answer |
| **6 – Full Picture** | Complete architecture overview | — |

Choosing a scenario in Chapter 2 propagates to all subsequent chapters: the traversal starting node, suggested questions, and Claude's framing are all scenario-specific.

**Available scenarios:**
- ✈ AeroCorp A900X — Wing Spar NC Risk Assessment
- 🛫 AeroCorp A900X — Forward Wing Box Release Decision
- 🔧 AutoForce T-150 — Powertrain Quality Investigation
- 🚗 MotoGroup Ranger — BOM Structural Analysis
- 🌐 Cross-Program — NC Severity Comparison

### Main demo beats (Option B)

**Beat 1 — The Problem:** The platform needs a persistence and AI layer that matches Graph Studio's ambition — without adding three more databases to manage.

**Beat 2 — One Cluster:** `graph_triples` + `graph_nodes` + `embedding` — triple store, graph traversal, and vector search in one collection.

**Beat 3 — Persistence:** Bidirectional RDF sync. MongoDB exports Turtle for KGS startup; KGS write-backs flow back via idempotent upserts. Change Streams push real-time delta sync.

**Beat 4 — Graph Traversal:** `$graphLookup` traverses the AeroCorp A900X BOM in milliseconds. No Neo4j. The pipeline viewer shows the exact aggregation stages.

**Beat 5 — GraphRAG:** A natural language question is embedded with VoyageAI, used for `$vectorSearch` to find semantically relevant nodes, those nodes' BOM neighbours are retrieved via `$graphLookup`, the Voyage AI reranker re-scores candidates by cross-encoder relevance, and Claude synthesises a grounded answer. *AI that understands part hierarchies — not just keywords.*

**Beat 6 — Agent:** Claude autonomously decides which MongoDB operations to run. Watch the tool call trace. This is the path to AI-assisted PLM without engineering a custom query pipeline.

**Beat 7 — Scale:** Parallel bulk inserts benchmarking data fabric loading rates.

---

## Demo Prerequisites

```bash
# 1. Verify .env is configured
cat .env
# Must have: MONGODB_URI, VOYAGE_API_KEY, ANTHROPIC_API_KEY

# 2. Ensure data is seeded
python seed.py   # safe to re-run (idempotent)

# 3. Start the demo
./start.sh
# Open: http://localhost:5090  (main demo)
# Open: http://localhost:5090/story  (story mode)

# 4. Run QA before presenting
python qa_test.py
```

**Wait 1–2 minutes after seeding** for the Atlas Vector Search index to build before demonstrating GraphRAG or Story Mode Chapter 4.

---

## Per-Component Success Criteria

### Component 1: Server Health
| Check | Success Criteria |
|-------|-----------------|
| Main demo loads at http://localhost:5090 | HTTP 200, page renders without errors |
| Story Mode loads at http://localhost:5090/story | HTTP 200, chapter nav visible |
| DB connected indicator | Green dot in navbar |
| VoyageAI configured | Green dot next to "VoyageAI" |
| Claude configured | Green dot next to "Claude" |
| Graph stats in navbar | Shows "3 graphs · N triples · M nodes" |
| Data present | ≥ 150 triples, ≥ 10 nodes |

### Component 2: Persistence — Export
| Check | Success Criteria |
|-------|-----------------|
| Export AeroCorp A900X as Turtle | Returns valid RDF/Turtle with `@prefix mfg:` declarations |
| Export stats | triple_count ≥ 10, elapsed_ms < 2000 |
| All 3 formats work | turtle, nt, json-ld each return non-empty output |

### Component 3: Persistence — Import
| Check | Success Criteria |
|-------|-----------------|
| Import sample KGS write-back | Returns `parsed ≥ 1`, `upserted ≥ 1`, no error |
| Idempotency | Re-importing same RDF returns 200 without error or duplicates |
| Change Stream fires | Import triggers Change Stream event visible in Live Sync feed |

### Component 4: Graph Explorer — $graphLookup
| Check | Success Criteria |
|-------|-----------------|
| Node list loads | Dropdown populated with ≥ 10 nodes from all 3 graphs |
| Traversal returns nodes | node_count ≥ 2 for any AeroCorp node at depth 2 |
| Cytoscape renders | Graph visualization appears with nodes and edges |
| Fit-to-screen button works | Graph re-centres when clicked |
| Traversal speed | elapsed_ms < 3000 |

### Component 5: GraphRAG Pipeline
| Check | Success Criteria |
|-------|-----------------|
| $vectorSearch finds anchor nodes | semantic_node_count ≥ 1 |
| Reranking runs | `reranked: true` in API response, rerank_ms present |
| Cache hit on repeat query | `cache_info.hit: true`, embed_ms: 0 on second call |
| Fuzzy cache hit | Similar query returns `cache_info.type: "fuzzy"` |
| Flow diagram animates | Steps light up sequentially (including Rerank step) |
| AI answer is grounded | Answer mentions specific part names/NCs from graph data |

### Component 6: Multi-Agent
| Check | Success Criteria |
|-------|-----------------|
| Agent makes ≥ 1 tool call | Tool trace shows at least one MongoDB operation |
| Tool calls use known tools | traverse_bom, semantic_search, get_node, or find_ncs |
| Agent completes complex queries | Cross-graph queries finish with a real answer (not "max iterations" error) |
| Agent completes in < 90s | Wall time under 90 seconds for a complex multi-graph query |
| Fallback synthesis works | If cap hit, answer references gathered data rather than blank error |

### Component 7: Story Mode
| Check | Success Criteria |
|-------|-----------------|
| Chapter 1 renders | Header, narrative text visible |
| Chapter 2 unlocks after Ch1 | Chapter 2 tab becomes active after clicking Continue |
| Scenario picker loads live data | Cards show real node counts from `/api/stats` |
| Scenario selection updates Ch3 | Tags, title, URI, button text all match chosen scenario |
| Ch3 traversal works for all 5 scenarios | All return ≥ 2 nodes |
| Ch3 graph/tree tab toggle works | Both views render; Fit button visible on Graph tab |
| Ch4 chips match scenario | Chip questions are scenario-specific, not generic AeroCorp questions |
| Ch4 search shows rerank step | 5-step flow: Question → Embed → $vectorSearch → Rerank → Results |
| Cache badge shows on repeat | ⚡ badge appears on Embed step after second search |
| Ch5 question matches scenario | Pre-filled question is scenario-specific |
| Dark mode toggle works | Theme persists across chapters |
| Start over resets progress | All chapters collapse back to Ch1 |

### Component 8: Scale Benchmark
| Check | Success Criteria |
|-------|-----------------|
| Sequential 5,000 triples inserts | insert_tps ≥ 5,000 |
| Parallel 4-worker 10,000 triples | aggregate_tps > sequential single-worker |
| No errors | No error field in response |

---

## Demo Script: Story Mode (15 minutes)

### Setup (before entering the room)
- Open `http://localhost:5090/story` in browser
- Confirm Chapter 1 is showing (not "Start over" state from a prior session)
- Have the main demo open in a second tab as backup

### Chapter 1 — The Problem (2 min)
> "Rather than throw everything at you at once, I want to walk you through this step by step. Chapter 1 frames the problem."

**Action:** Read through Chapter 1. Click Continue.

### Chapter 2 — Store It (2 min)
> "MongoDB Atlas is already loaded with manufacturing data — three graphs: AeroCorp A900X, AutoForce T-150, MotoGroup Ranger. 30 nodes, 156 triples. Pick the investigation you want to follow."

**Action:** Pick a scenario — recommend **Wing Spar NC Risk Assessment** for a first run. Note how the card describes exactly what the next three chapters will do.

### Chapter 3 — Traverse It (3 min)
> "Let's start with the graph. MongoDB's `$graphLookup` recursively follows edges within a single collection — no Neo4j required."

**Actions:**
1. Click "Follow up the BOM →" — watch the graph render
2. Point out the node colors (legend at bottom): Part, Assembly, NC, Operation, Plant
3. Hover a node — show the document model tooltip
4. Switch to Tree view — collapsible hierarchy
5. Scroll down to the pipeline code — *"This is the exact aggregation that ran"*

> "One aggregation stage. That's it. What would take Neo4j Cypher + a graph DB license is one MongoDB pipeline."

### Chapter 4 — Search It (3 min)
> "Now let's find semantically relevant nodes. No keyword matching — pure vector similarity."

**Actions:**
1. Click a chip question or use the pre-filled one
2. Hit "Search with Voyage AI →"
3. Watch the 5-step flow animate: Question → Embed → $vectorSearch → **Rerank** → Results
4. Point to the Rerank step: *"VoyageAI doesn't just embed — it also reranks. The cross-encoder reads the query and each document together, more accurate than cosine similarity alone."*
5. Run the same search again — point to the ⚡ badge: *"Second time: instant. MongoDB + Voyage AI embedded cache. No API call."*
6. Point to the rerank scores on result nodes

### Chapter 5 — Ask It (3 min)
> "Now we combine everything: the graph context from Chapter 3 + the semantic matches from Chapter 4 → Claude gives a grounded answer."

**Actions:**
1. Use pre-filled question or pick a chip
2. Hit "Ask →" — watch the 6-step pipeline animate
3. Read the answer — *"Claude mentions specific NCs, risk scores, part numbers — because MongoDB gave it the graph structure, not a flat text chunk"*

### Chapter 6 — Full Picture (1 min)
> "And that's the full picture: one MongoDB Atlas cluster. Triple store for KGS interop. `$graphLookup` replaces Neo4j. `$vectorSearch` + reranking replaces Pinecone + a separate reranker. Claude on top for grounded AI answers."

**Close:** *"One cluster. Three capabilities. And if you want to explore further..."* → click "Skip to full demo →" in the nav

---

## Demo Script: Main Demo Technical Deep-Dive (20 minutes)

### Opening (2 min)
**Action:** Click "Guided Tour". Walk through Step 1. Expand "Why This Matters."

### Architecture (3 min)
**Action:** Tour Step 2 — expand Document Model comparison. *"3 tables + 2 JOINs → 1 document, 0 JOINs."*

### Persistence (3 min)
1. Export `aerocorp-a900x-bom` as Turtle
2. Import sample write-back → *"Idempotent: safe to replay"*
3. Simulate KGS Write-back → watch Change Stream feed

### Graph Explorer (3 min)
1. Select a AeroCorp node → Traverse → let graph render
2. Click a node → properties panel
3. Open pipeline strip

### GraphRAG (5 min)
1. Select "AeroCorp A900X: Wing Spar NC Risk Assessment"
2. Run — narrate each step of the flow diagram
3. Point to rerank step and scores on result nodes
4. Run again → show ⚡ cache badge
5. Read the answer

### Agent (3 min)
1. Select "Release Decision" scenario
2. Run Agent — watch tool call trace (up to 10 iterations)
3. Read recommendation

### Scale (1 min)
Parallel benchmark, 4 workers, 10,000 triples.

---

## Easter Egg: MongoDB Remembers

Triple-click **"Manufacturing Knowledge Graph × MongoDB Atlas"** in the main demo navbar.

This opens a live panel showing session memory stored in MongoDB:
- **Hot traversal paths** — which edges are traversed most often
- **Top anchor nodes** — most-queried starting points
- **Recent question history** — last 10 questions with timings

Demo line: *"MongoDB isn't just storing the graph — it's also learning how the graph is being used. Every query, every traversal. In real time."*

---

## Scenario Playground

After the scripted demo, invite the audience to explore:

**For Quality Engineering:**
- Story Mode → 🔧 AutoForce: "T-150 Powertrain Quality Investigation"
- Agent: "Quality Hold Investigation: Which plants are blocked and why?"

**For PLM / PartVault Teams:**
- Story Mode → ✈ AeroCorp: "Wing Spar NC Risk Assessment"
- Agent: "Impact Assessment: Quarantine Wing Spar — what breaks?"

**For IT / Infrastructure:**
- Scale tab: parallel benchmark at 50,000 triples, 8 workers
- Story Mode → 🌐 Cross-Program: compare NC severity across all three graphs

---

## QA Feedback Loop

```bash
# Full QA
python qa_test.py

# Quick check (health + core)
python qa_test.py --components 1 2 6 7 12

# Verbose (show full response on failures)
python qa_test.py --verbose
```

### Common failure modes

| Failure | Cause | Fix |
|---------|-------|-----|
| `graph_nodes` empty | seed.py not run | `python seed.py` |
| GraphRAG returns 0 semantic matches | Vector index building | Wait 1–2 min after seeding |
| Agent/GraphRAG returns 402 | Anthropic credits exhausted | Add credits at console.anthropic.com |
| MongoDB connection timeout | Atlas network/IP issue | Check Atlas IP allowlist |
| Ch3 traversal returns 1 node | Wrong anchor URI | Verify scenario `anchorUri` exists in `graph_nodes` |
| Ch4 chips show AeroCorp questions for AutoForce | Stale `activeScenario` | Click "↺ Start over" to reset |
| Cache badge not showing | First run per server session | Run same query twice |

---

## Architecture Notes (technical deep-dives)

### Why `_id` = URI?
Using the URI as `_id` in `graph_nodes` means `$merge` can upsert without a separate unique index, and `$graphLookup` uses `connectToField: "uri"` matching `_id`. Zero secondary indexes needed for traversal.

### Why two-level embedding cache?
Chip questions in Chapters 4 and 5 are fixed strings — users click the same ones repeatedly. An exact-match cache makes the second click instant. The Jaccard fuzzy cache catches common variations (e.g. "NCs" vs "non-conformances") without requiring a Voyage AI call for slightly rephrased queries.

### Why reranking after $vectorSearch?
`$vectorSearch` uses cosine similarity on 1024-dim embeddings — fast, but approximate. The `rerank-2` cross-encoder reads query + document together, understanding context more deeply. For manufacturing terminology with abbreviations and domain-specific jargon, reranking noticeably improves result ordering. The two-step pattern (retrieve many → rerank to few) is also the standard production pattern for RAG pipelines.

### Why Change Streams (not polling)?
Change Streams with resume tokens guarantee exactly-once delivery even across server restarts. Polling would miss events during downtime. This ensures real-time sync between KGS and MongoDB.

### Why 10 agent iterations?
Complex cross-graph investigations (e.g. "Compare NC severity across AeroCorp, AutoForce, and MotoGroup") need multiple rounds of semantic search + node lookups before Claude has enough context to synthesise an answer. 4 iterations (the old default) was too low for these queries. If the cap is still hit, the agent makes a final synthesis call rather than returning a blank error.

---

## Session Reset

```bash
# Re-seed (clears and re-populates all demo data)
make seed

# Restart server (keeps data)
./start.sh

# Reset story mode progress
# Click "↺ Start over" in the story mode navbar
# (stored in browser localStorage — no server restart needed)
```

---

*This playbook is maintained alongside the demo code. Update success criteria when the demo is changed.*
