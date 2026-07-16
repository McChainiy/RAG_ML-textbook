"""Interactive command-line chat over the indexed D2L knowledge base."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from rag_bot.graph import KnowledgeGraph
from rag_bot.llm import (
    DEFAULT_CHAT_MODEL,
    DEFAULT_EMBEDDING_MODEL,
    OpenAIEmbeddingClient,
    OpenAIGroundedLLMClient,
)
from rag_bot.retrieval import DEFAULT_COLLECTION, DEFAULT_QDRANT_PATH, QdrantRetriever
from rag_bot.retrieval.contracts import RetrievedChunk
from rag_bot.settings import first_env, load_env_file


def parse_args() -> argparse.Namespace:
    load_env_file()
    parser = argparse.ArgumentParser(description="Chat with the indexed D2L RAG base.")
    parser.add_argument(
        "--qdrant-path",
        type=Path,
        default=Path(os.environ.get("VECTOR_STORE_PATH", DEFAULT_QDRANT_PATH)),
    )
    parser.add_argument("--qdrant-url", default=None)
    parser.add_argument(
        "--collection",
        default=os.environ.get("VECTOR_STORE_COLLECTION", DEFAULT_COLLECTION),
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--score-threshold", type=float, default=0.2)
    parser.add_argument(
        "--embedding-model",
        default=os.environ.get("EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL,
    )
    parser.add_argument(
        "--llm-model",
        default=os.environ.get("LLM_MODEL") or DEFAULT_CHAT_MODEL,
    )
    return parser.parse_args()


def build_graph(args: argparse.Namespace) -> KnowledgeGraph:
    api_key = first_env("API_KEY", "OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing API_KEY or OPENAI_API_KEY in environment or .env")

    qdrant_path = None if args.qdrant_url else args.qdrant_path
    embedding_client = OpenAIEmbeddingClient(
        api_key=api_key,
        model=args.embedding_model,
    )
    retriever = QdrantRetriever(
        embedding_client=embedding_client,
        collection=args.collection,
        path=qdrant_path,
        url=args.qdrant_url,
        api_key=first_env("QDRANT_API_KEY"),
        top_k=args.top_k,
        score_threshold=args.score_threshold,
    )
    llm_client = OpenAIGroundedLLMClient(
        api_key=api_key,
        model=args.llm_model,
    )
    return KnowledgeGraph(retriever=retriever, llm_client=llm_client)


def print_result(
    answer: str,
    has_answer: bool,
    context: list[RetrievedChunk],
    citations: list[str],
) -> None:
    print()
    print(answer)
    if not has_answer:
        print()
        return

    sources = unique_sources(context, citations)
    if sources:
        print()
        print("Sources:")
        for index, source in enumerate(sources, start=1):
            print(f"{index}. {source}")
    print()


def unique_sources(context: list[RetrievedChunk], citations: list[str]) -> list[str]:
    sources: list[str] = []
    seen: set[str] = set()
    cited_chunk_ids = set(citations)
    for chunk in context:
        if cited_chunk_ids and chunk.chunk_id not in cited_chunk_ids:
            continue
        payload = chunk.payload
        label = format_source(chunk)
        key = str(payload.get("article_id") or chunk.chunk_id)
        if key in seen:
            continue
        seen.add(key)
        sources.append(label)
    return sources


def format_source(chunk: RetrievedChunk) -> str:
    payload = chunk.payload
    article_id = payload.get("article_id")
    title = payload.get("title") or "Untitled"
    source_url = payload.get("source_url") or ""
    page_start = payload.get("page_start")
    page_end = payload.get("page_end")
    score = f", score={chunk.score:.3f}" if chunk.score is not None else ""

    pages = ""
    if page_start and page_end:
        pages_value = str(page_start) if page_start == page_end else f"{page_start}-{page_end}"
        pages = f", pages {pages_value}"

    article = f"article {article_id}: " if article_id else ""
    url = f" ({source_url})" if source_url else ""
    return f"{article}{title}{pages}, chunk {chunk.chunk_id}{score}{url}"


def chat_loop(graph: KnowledgeGraph) -> None:
    print("D2L RAG chat. Type 'exit' or 'quit' to stop.")
    while True:
        try:
            question = input("> ").strip()
        except EOFError:
            print()
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit", ":q"}:
            break

        result = graph.run(question)
        print_result(
            answer=result.answer,
            has_answer=result.has_answer,
            context=result.context,
            citations=result.citations,
        )


def main() -> int:
    args = parse_args()
    graph = build_graph(args)
    chat_loop(graph)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
