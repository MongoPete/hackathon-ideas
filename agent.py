"""
Manufacturing Knowledge Agent — Anthropic Tool Use + MongoDB
=============================================================
A multi-step agent that reasons over the manufacturing knowledge graph
by calling MongoDB operations as tools.

Claude decides which tools to call and in what order. Each tool maps to
a MongoDB operation:

  traverse_bom      → $graphLookup on graph_nodes
  semantic_search   → $vectorSearch on graph_nodes.embedding (VoyageAI)
  get_node          → point lookup on graph_nodes by URI
  find_ncs          → find NonConformance nodes affecting a given part

This is the architecture for a MongoDB-backed multi-agent system:
  MongoDB graph_nodes = persistent knowledge base (graph + vectors)
  Anthropic tool use  = agent reasoning loop
  Agent can be composed with other agents (planner, reviewer, reporter)
"""

import json
import logging
import os
from typing import Optional

logger = logging.getLogger(__name__)

NODES_COLL   = "graph_nodes"
TRIPLES_COLL = "graph_triples"
MFG_NS       = "http://meridian.com/mfg/"

AGENT_SYSTEM_PROMPT = """\
You are a manufacturing knowledge agent for industrial systems.
You have access to a live MongoDB knowledge graph containing parts, assemblies,
operations, plants, and non-conformances across AeroCorp, MotoGroup, and AutoForce programmes.

Your tools query this graph directly:
  - traverse_bom: follows BOM edges ($graphLookup) to find connected nodes
  - semantic_search: finds relevant nodes by meaning ($vectorSearch)
  - get_node: retrieves all properties of a specific node
  - find_ncs: lists all non-conformances affecting a part or assembly

Strategy:
  1. Start with semantic_search to find relevant starting nodes
  2. Use traverse_bom to expand context around critical nodes
  3. Use find_ncs for any assembly with quality concerns
  4. Synthesise findings into a clear, structured answer

Always ground your answer in the graph data. Highlight:
  - Safety-critical or flight-critical classifications
  - Open non-conformances and their severity
  - Quality gate statuses (HOLD = production stopped)
  - Regulatory flags (FAA_REPORTABLE, AERO-REG-25 scope)
"""

# ── Tool definitions ──────────────────────────────────────────────────── #

TOOLS = [
    {
        "name": "traverse_bom",
        "description": (
            "Traverse the manufacturing BOM graph from a starting node using MongoDB $graphLookup. "
            "Returns the node and all connected parts, assemblies, operations, plants, and NCs "
            "within max_depth hops. Use this to explore the structural neighbourhood of a part."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "uri": {
                    "type": "string",
                    "description": "Full URI of the starting node (e.g. http://meridian.com/mfg/NC-DEMO-003)",
                },
                "max_depth": {
                    "type": "integer",
                    "description": "Maximum traversal depth (1–3). Default 2.",
                    "default": 2,
                },
            },
            "required": ["uri"],
        },
    },
    {
        "name": "semantic_search",
        "description": (
            "Search the manufacturing knowledge graph for nodes semantically related to a query "
            "using Atlas $vectorSearch on VoyageAI embeddings. Returns the most relevant nodes "
            "with similarity scores. Use this first to find relevant starting nodes."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural language query (e.g. 'critical fastener defects in wing assembly')",
                },
                "k": {
                    "type": "integer",
                    "description": "Number of results to return (1–10). Default 5.",
                    "default": 5,
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "get_node",
        "description": (
            "Retrieve all properties of a specific graph node by its URI. "
            "Returns label, types, properties, and outgoing connections. "
            "Use when you need full details of a specific part or entity."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "uri": {
                    "type": "string",
                    "description": "Full URI of the node to retrieve",
                },
            },
            "required": ["uri"],
        },
    },
    {
        "name": "find_ncs",
        "description": (
            "Find all NonConformance nodes that affect a given part or assembly URI. "
            "Returns NC title, severity, status, and regulatory flags. "
            "Use this for any part where you need to assess quality or compliance risk."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "uri": {
                    "type": "string",
                    "description": "Full URI of the part/assembly to check for non-conformances",
                },
            },
            "required": ["uri"],
        },
    },
]


# ── Tool implementations ──────────────────────────────────────────────── #

def _shorten(uri: str) -> str:
    return uri.replace(MFG_NS, "mfg:").split("/")[-1].split("#")[-1]

def _clean_node(node: dict) -> dict:
    """Strip embedding vector (too large for tool results)."""
    return {k: v for k, v in node.items() if k not in ("embedding", "_id", "embedded_at")}


def tool_traverse_bom(db, uri: str, max_depth: int = 2) -> dict:
    from graphrag import traverse_from
    nodes = traverse_from(db, uri, max_depth=min(max_depth, 3))
    return {
        "root":       uri,
        "node_count": len(nodes),
        "nodes": [
            {
                "uri":         n.get("uri"),
                "short":       _shorten(n.get("uri", "")),
                "label":       n.get("label"),
                "hop":         n.get("hop", 0),
                "types":       [_shorten(t) for t in (n.get("types") or [])],
                "properties":  n.get("properties") or {},
                "connections": [
                    {"predicate": _shorten(c["predicate"]), "object": _shorten(c["object"])}
                    for c in (n.get("connections") or [])
                ],
            }
            for n in nodes
        ],
    }


def tool_semantic_search(db, voyage_client, query: str, k: int = 5) -> dict:
    if voyage_client is None:
        return {"error": "VoyageAI not configured (VOYAGE_API_KEY missing)", "nodes": []}
    from embed import embed_query
    from graphrag import semantic_search
    try:
        q_emb = embed_query(query, client=voyage_client)
        nodes = semantic_search(db, q_emb, k=min(k, 10))
        return {
            "query":      query,
            "result_count": len(nodes),
            "nodes": [
                {
                    "uri":        n.get("uri"),
                    "short":      _shorten(n.get("uri", "")),
                    "label":      n.get("label"),
                    "score":      round(n.get("score", 0), 4),
                    "types":      [_shorten(t) for t in (n.get("types") or [])],
                    "properties": n.get("properties") or {},
                }
                for n in nodes
            ],
        }
    except Exception as e:
        return {"error": str(e), "nodes": []}


def tool_get_node(db, uri: str) -> dict:
    node = db[NODES_COLL].find_one({"uri": uri}, {"embedding": 0, "_id": 0})
    if not node:
        # Try fuzzy: match on local name
        local = uri.split("/")[-1]
        node  = db[NODES_COLL].find_one(
            {"uri": {"$regex": local + "$"}}, {"embedding": 0, "_id": 0}
        )
    if not node:
        return {"error": f"Node not found: {uri}"}
    return _clean_node(node)


def tool_find_ncs(db, uri: str) -> dict:
    # NCs in graph_nodes that have a connection with predicate 'affects' pointing to uri
    ncs = list(db[NODES_COLL].find(
        {
            "types": {"$regex": "NonConformance$"},
            "connections": {"$elemMatch": {
                "predicate": {"$regex": "affects$"},
                "object":    uri,
            }},
        },
        {"embedding": 0, "_id": 0},
    ))
    return {
        "part_uri":   uri,
        "nc_count":   len(ncs),
        "ncs": [
            {
                "uri":        n.get("uri"),
                "short":      _shorten(n.get("uri", "")),
                "label":      n.get("label"),
                "properties": n.get("properties") or {},
            }
            for n in ncs
        ],
    }


def call_tool(db, voyage_client, tool_name: str, tool_input: dict) -> dict:
    """Dispatch a tool call to the appropriate MongoDB operation."""
    if tool_name == "traverse_bom":
        return tool_traverse_bom(db, tool_input["uri"],
                                 tool_input.get("max_depth", 2))
    if tool_name == "semantic_search":
        return tool_semantic_search(db, voyage_client,
                                    tool_input["query"],
                                    tool_input.get("k", 5))
    if tool_name == "get_node":
        return tool_get_node(db, tool_input["uri"])
    if tool_name == "find_ncs":
        return tool_find_ncs(db, tool_input["uri"])
    return {"error": f"Unknown tool: {tool_name}"}


# ── Agent loop ────────────────────────────────────────────────────────── #

def run_agent(
    db,
    user_message: str,
    voyage_client,
    anthropic_client,
    model: str = os.environ.get("ANTHROPIC_MODEL", "claude-3-5-sonnet-20241022"),
    max_iterations: int = 8,
) -> dict:
    """
    Multi-step agent loop using Anthropic tool use.

    Returns:
      {
        "answer":   str,           # final text answer
        "steps":    list[dict],    # each tool call + result
        "messages": list[dict],    # full message trace
        "iterations": int,
      }
    """
    if anthropic_client is None:
        return {
            "answer": "[ANTHROPIC_API_KEY not configured]",
            "steps": [], "messages": [], "iterations": 0,
        }

    messages  = [{"role": "user", "content": user_message}]
    steps: list[dict] = []
    iterations = 0

    while iterations < max_iterations:
        iterations += 1

        response = anthropic_client.messages.create(
            model       = model,
            max_tokens  = 4096,
            system      = AGENT_SYSTEM_PROMPT,
            tools       = TOOLS,
            messages    = messages,
        )

        # Collect assistant message content
        messages.append({"role": "assistant", "content": response.content})

        # Final answer — no more tool calls
        if response.stop_reason == "end_turn":
            answer = ""
            for block in response.content:
                if hasattr(block, "text"):
                    answer += block.text
            return {
                "answer":     answer,
                "steps":      steps,
                "iterations": iterations,
            }

        # Process tool calls
        if response.stop_reason == "tool_use":
            tool_results = []
            for block in response.content:
                if block.type != "tool_use":
                    continue

                result = call_tool(db, voyage_client, block.name, block.input)
                step   = {
                    "tool":   block.name,
                    "input":  block.input,
                    "result": result,
                    "tool_use_id": block.id,
                }
                steps.append(step)
                logger.info("Tool call: %s(%s) → %d keys",
                            block.name, block.input,
                            len(result) if isinstance(result, dict) else 0)

                tool_results.append({
                    "type":        "tool_result",
                    "tool_use_id": block.id,
                    "content":     json.dumps(result, default=str),
                })

            messages.append({"role": "user", "content": tool_results})
            continue

        # Unexpected stop reason
        break

    # Hit iteration cap — ask Claude to summarise whatever it gathered so far
    messages.append({
        "role": "user",
        "content": "You have reached the maximum number of tool-call iterations. "
                   "Based on everything you have gathered so far, provide the best "
                   "answer you can. Be clear about any gaps if the investigation was incomplete.",
    })
    try:
        fallback = anthropic_client.messages.create(
            model=model, max_tokens=1024,
            system=AGENT_SYSTEM_PROMPT,
            messages=messages,
        )
        answer = "".join(b.text for b in fallback.content if hasattr(b, "text"))
    except Exception:
        answer = "[Agent reached max iterations — no summary available]"

    return {
        "answer":     answer or "[Agent reached max iterations without a final answer]",
        "steps":      steps,
        "iterations": iterations,
    }


# ── Streaming agent loop ───────────────────────────────────────────────── #

def run_agent_stream(
    db,
    user_message: str,
    voyage_client,
    anthropic_client,
    model: str = os.environ.get("ANTHROPIC_MODEL", "claude-3-5-sonnet-20241022"),
    max_iterations: int = 10,
):
    """
    Streaming variant of run_agent.
    Yields newline-delimited JSON strings (SSE data payloads).

    Event types:
      {"type": "status",    "text": "..."}          — status line (planning, calling tool…)
      {"type": "tool_call", "tool": ..., "input": ..., "result": ..., "step": N}
      {"type": "token",     "text": "..."}           — final answer tokens
      {"type": "done",      "answer": ..., "iterations": N, "steps": N}
      {"type": "error",     "message": "..."}
    """
    import json as _json

    def ev(obj):
        return _json.dumps(obj, default=str)

    if anthropic_client is None:
        yield ev({"type": "error", "message": "ANTHROPIC_API_KEY not configured"})
        return

    messages  = [{"role": "user", "content": user_message}]
    steps: list[dict] = []
    iterations = 0

    yield ev({"type": "status", "text": "Agent initialised — planning tool calls…"})

    while iterations < max_iterations:
        iterations += 1
        yield ev({"type": "status", "text": f"Iteration {iterations}: calling Claude to plan next step…"})

        try:
            response = anthropic_client.messages.create(
                model      = model,
                max_tokens = 1024,
                system     = AGENT_SYSTEM_PROMPT,
                tools      = TOOLS,
                messages   = messages,
            )
        except Exception as e:
            yield ev({"type": "error", "message": str(e)})
            return

        messages.append({"role": "assistant", "content": response.content})

        # Final answer — stream it token by token
        if response.stop_reason == "end_turn":
            answer_parts = []
            # Collect any plain text blocks first
            plain = "".join(b.text for b in response.content if hasattr(b, "text"))
            if plain:
                # Re-stream it character by character for visual effect (it's already received)
                # Actually just emit tokens in ~5-char chunks so it feels streamed
                chunk_size = 6
                for i in range(0, len(plain), chunk_size):
                    chunk = plain[i:i+chunk_size]
                    answer_parts.append(chunk)
                    yield ev({"type": "token", "text": chunk})
            answer = "".join(answer_parts) or plain
            yield ev({"type": "done", "answer": answer,
                      "iterations": iterations, "steps": len(steps)})
            return

        # Tool use — execute each tool and stream the result immediately
        if response.stop_reason == "tool_use":
            tool_results = []
            for block in response.content:
                if block.type != "tool_use":
                    continue
                yield ev({"type": "status",
                          "text": f"Calling MongoDB tool: {block.name}({list(block.input.keys())})"})
                result = call_tool(db, voyage_client, block.name, block.input)

                # Trim large node lists for the wire
                r_trimmed = result
                if isinstance(result, dict) and "nodes" in result and isinstance(result["nodes"], list):
                    if len(result["nodes"]) > 5:
                        r_trimmed = {**result, "nodes": result["nodes"][:5],
                                     "_truncated": f"showing 5 of {len(result['nodes'])}"}

                step = {"tool": block.name, "input": block.input,
                        "result": r_trimmed, "step": len(steps) + 1}
                steps.append(step)
                yield ev({"type": "tool_call", **step})

                tool_results.append({
                    "type":        "tool_result",
                    "tool_use_id": block.id,
                    "content":     _json.dumps(result, default=str),
                })
            messages.append({"role": "user", "content": tool_results})
            continue

        break

    # Hit iteration cap — ask Claude to summarise whatever it gathered
    yield ev({"type": "status", "text": "Iteration limit reached — synthesising answer from gathered data…"})
    messages.append({
        "role": "user",
        "content": "You have reached the maximum number of tool-call iterations. "
                   "Based on everything you have gathered so far, provide the best "
                   "answer you can. Be clear about any gaps if the investigation was incomplete.",
    })
    try:
        fallback = anthropic_client.messages.create(
            model=model, max_tokens=1024,
            system=AGENT_SYSTEM_PROMPT,
            messages=messages,
        )
        answer = "".join(b.text for b in fallback.content if hasattr(b, "text"))
        for token in answer:
            yield ev({"type": "token", "text": token})
    except Exception as e:
        answer = f"[Agent reached max iterations — summary failed: {e}]"

    yield ev({"type": "done",
              "answer": answer or "[Agent reached max iterations without a final answer]",
              "iterations": iterations, "steps": len(steps)})
