"""LangGraph agent and its tools."""

import json
import os
from typing import Any

from dotenv import load_dotenv
from langchain_community.document_loaders import ArxivLoader, WikipediaLoader
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_community.vectorstores import SupabaseVectorStore
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langchain_huggingface import HuggingFaceEmbeddings
from langgraph.graph import START, MessagesState, StateGraph
from supabase.client import Client, create_client

load_dotenv()

EMBEDDING_MODEL = "sentence-transformers/all-mpnet-base-v2"


def _format_documents(documents: list[Any], *, max_content_length: int | None = None) -> str:
    """Format retrieved documents into a compact, readable tool result."""
    formatted_documents = []
    for document in documents:
        content = document.page_content
        if max_content_length is not None:
            content = content[:max_content_length]
        source = document.metadata.get("source", "unknown")
        page = document.metadata.get("page", "")
        formatted_documents.append(
            f'<Document source="{source}" page="{page}">\n{content}\n</Document>'
        )
    return "\n\n---\n\n".join(formatted_documents)


@tool
def multiply(a: int, b: int) -> int:
    """Multiply two integers."""
    return a * b


@tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


@tool
def subtract(a: int, b: int) -> int:
    """Subtract the second integer from the first."""
    return a - b


@tool
def divide(a: int, b: int) -> float:
    """Divide the first integer by the second."""
    if b == 0:
        raise ValueError("Cannot divide by zero.")
    return a / b


@tool
def modulus(a: int, b: int) -> int:
    """Return the remainder after dividing the first integer by the second."""
    if b == 0:
        raise ValueError("Cannot calculate a modulus with a zero divisor.")
    return a % b


@tool
def wiki_search(query: str) -> str:
    """Search Wikipedia and return up to two results."""
    documents = WikipediaLoader(query=query, load_max_docs=2).load()
    return _format_documents(documents)


@tool
def web_search(query: str) -> str:
    """Search the web with Tavily and return up to three results."""
    results = TavilySearchResults(max_results=3).invoke(query)
    return json.dumps(results, ensure_ascii=False, default=str)


@tool
def arxiv_search(query: str) -> str:
    """Search arXiv and return up to three results."""
    documents = ArxivLoader(query=query, load_max_docs=3).load()
    return _format_documents(documents, max_content_length=1000)


def _create_vector_store() -> SupabaseVectorStore:
    supabase_url = os.getenv("SUPABASE_URL")
    supabase_service_key = os.getenv("SUPABASE_SERVICE_KEY")
    if not supabase_url or not supabase_service_key:
        raise ValueError(
            "SUPABASE_URL and SUPABASE_SERVICE_KEY must be configured to use question search."
        )

    supabase_client: Client = create_client(supabase_url, supabase_service_key)
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    return SupabaseVectorStore(
        client=supabase_client,
        embedding=embeddings,
        table_name="documents",
        query_name="match_documents_langchain",
    )


def build_graph(provider: str = "google"):
    """Build the question-retrieval graph used by the original agent."""
    if provider not in {"google", "groq", "huggingface"}:
        raise ValueError("Invalid provider. Choose 'google', 'groq' or 'huggingface'.")

    vector_store = _create_vector_store()

    def retrieve_answer(state: MessagesState) -> dict[str, list[AIMessage]]:
        query = state["messages"][-1].content
        if not isinstance(query, str):
            raise TypeError("The question must be plain text.")

        documents = vector_store.similarity_search(query, k=1)
        if not documents:
            raise ValueError("Question search returned no matching documents.")

        content = documents[0].page_content
        answer = (
            content.split("Final answer :")[-1].strip()
            if "Final answer :" in content
            else content.strip()
        )
        return {"messages": [AIMessage(content=answer)]}

    graph_builder = StateGraph(MessagesState)
    graph_builder.add_node("retriever", retrieve_answer)
    graph_builder.add_edge(START, "retriever")
    graph_builder.set_finish_point("retriever")
    return graph_builder.compile()
