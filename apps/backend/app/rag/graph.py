"""
rag/graph.py
------------
LangGraph StateGraph definition.

Wires all nodes and conditional edges.
The graph is compiled once at startup and reused for every query.

Graph topology:
                    ┌─────────────────┐
                    │  memory_loader  │
                    └────────┬────────┘
                             │
                    ┌────────▼────────┐
                    │   classifier    │
                    └────────┬────────┘
               ──────────────┼──────────────
              │              │              │
    ┌─────────▼──┐  ┌────────▼───┐  ┌──────▼──────────┐
    │ sql_lookup │  │ ts_filter  │  │ hybrid_retriever │
    └─────────┬──┘  └────────┬───┘  └──────┬──────────┘
               └──────────────┼─────────────┘
                              │
                    ┌─────────▼────────┐
                    │  context_fusion  │
                    └─────────┬────────┘
                              │
                    ┌─────────▼────────┐
                    │    generator     │  (streaming — invoked directly)
                    └──────────────────┘

Note: the generator node is NOT in the compiled graph.
It is called directly by the API route as an async generator
to enable per-token SSE streaming. LangGraph's built-in streaming
support is still limited for custom async generators.
"""

from __future__ import annotations

from langgraph.graph import StateGraph, END

from app.rag.state import GraphState
from app.rag.nodes.memory_loader import memory_loader_node
from app.rag.nodes.classifier import classifier_node, route_by_intent
from app.rag.nodes.sql_lookup import sql_lookup_node
from app.rag.nodes.timestamp_filter import timestamp_filter_node
from app.rag.nodes.hybrid_retriever import hybrid_retriever_node
from app.rag.nodes.context_fusion import context_fusion_node


def build_graph() -> StateGraph:
    """
    Constructs and compiles the LangGraph StateGraph.
    Called once at application startup.
    """
    graph = StateGraph(GraphState)

    # ── Register nodes ────────────────────────────────────────────────────
    graph.add_node("memory_loader",    memory_loader_node)
    graph.add_node("classifier",       classifier_node)
    graph.add_node("sql_lookup",       sql_lookup_node)
    graph.add_node("timestamp_filter", timestamp_filter_node)
    graph.add_node("hybrid_retriever", hybrid_retriever_node)
    graph.add_node("context_fusion",   context_fusion_node)

    # ── Entry point ───────────────────────────────────────────────────────
    graph.set_entry_point("memory_loader")

    # ── Linear edges ──────────────────────────────────────────────────────
    graph.add_edge("memory_loader", "classifier")

    # ── Conditional routing from classifier ──────────────────────────────
    graph.add_conditional_edges(
        "classifier",
        route_by_intent,
        {
            "sql_lookup":       "sql_lookup",
            "timestamp_filter": "timestamp_filter",
            "hybrid_retriever": "hybrid_retriever",
        },
    )

    # ── All retrieval branches converge at context_fusion ─────────────────
    graph.add_edge("sql_lookup",       "context_fusion")
    graph.add_edge("timestamp_filter", "context_fusion")
    graph.add_edge("hybrid_retriever", "context_fusion")

    # ── Context fusion → END (generator called externally) ───────────────
    graph.add_edge("context_fusion", END)

    return graph.compile()


# Singleton — compiled once, reused across all requests
compiled_graph = build_graph()