# Cytoscape.js — Best-fit repos for this POC

The [Graph Explorer](https://js.cytoscape.org/) and GraphRAG tabs use **Cytoscape.js** for interactive graph rendering. Below are the GitHub repos that best fit this POC: BOM/traversal graphs and learner-friendly UX.

## Reference

- **Docs:** [https://js.cytoscape.org/](https://js.cytoscape.org/)
- **Extensions list:** [https://js.cytoscape.org/#extensions](https://js.cytoscape.org/#extensions)

## Recommended repos

| Repo | Purpose | Why it fits |
|------|---------|-------------|
| **[cytoscape/cytoscape.js](https://github.com/cytoscape/cytoscape.js)** | Core library | Reference, issues, releases. The POC uses the core via CDN (no build). |
| **[cytoscape/cytoscape.js-dagre](https://github.com/cytoscape/cytoscape.js-dagre)** | Dagre layout | **Best layout fit.** BOM/traversal is tree-like; Dagre draws clear top‑down or left‑right hierarchies (DAG/tree). Use instead of or alongside `cose` for clearer “what the learner is seeing.” |
| **[cytoscape/cytoscape.js-navigator](https://github.com/cytoscape/cytoscape.js-navigator)** | Minimap | Bird’s‑eye pan/zoom (like KGStudio’s graph overview). Helps learners orient in larger graphs. |
| **[cytoscape/cytoscape.js-popper](https://github.com/cytoscape/cytoscape.js-popper)** | Popper / tooltips | Position tooltips (e.g. with [Tippy.js](https://atomiks.github.io/tippyjs/)) relative to nodes/edges. Hover = quick label/type without clicking the Node Detail panel. |

All of the above are first‑party (Cytoscape Consortium), MIT-licensed. **The POC now uses cytoscape-dagre** for the Graph Explorer and GraphRAG tabs: traversal results are laid out with Dagre (hierarchy, top‑down) by default, with a fallback to Cose if Dagre is unavailable. Layout options live in `GRAPH_LAYOUT_CONFIG` in `demo.py` for easy tuning and debugging.
