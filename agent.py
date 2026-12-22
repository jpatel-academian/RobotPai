"""Backward-compatible imports for the RobotPai agent."""

from robotpai.agent import (
    add,
    arxiv_search,
    divide,
    modulus,
    multiply,
    subtract,
    wiki_search,
    web_search,
    build_graph,
)

arvix_search = arxiv_search

__all__ = [
    "add",
    "arxiv_search",
    "arvix_search",
    "build_graph",
    "divide",
    "modulus",
    "multiply",
    "subtract",
    "web_search",
    "wiki_search",
]
