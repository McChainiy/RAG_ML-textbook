"""Interactive terminal chat over the indexed D2L knowledge base."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv

from rag_bot.graph import RagGraph
from rag_bot.llm import OpenAIClient
from rag_bot.models import Chunk, RagAnswer
from rag_bot.retrieval import QdrantRetriever


DEFAULT_QDRANT_PATH = Path("data/vector/qdrant")
DEFAULT_COLLECTION = "rag_ml_textbook"
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
DEFAULT_CHAT_MODEL = "gpt-4o-mini"


def parse_args() -> argparse.Namespace:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Chat with the indexed D2L RAG base.")
    parser.add_argument(
        "--qdrant-path",
        type=Path,
        default=Path(os.getenv("VECTOR_STORE_PATH", DEFAULT_QDRANT_PATH)),
    )
    parser.add_argument("--qdrant-url", default=os.getenv("QDRANT_URL") or None)
    parser.add_argument(
        "--collection",
        default=os.getenv("VECTOR_STORE_COLLECTION", DEFAULT_COLLECTION),
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--min-score", type=float, default=0.2)
    parser.add_argument(
        "--embedding-model",
        default=os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
    )
    parser.add_argument(
        "--llm-model",
        default=os.getenv("LLM_MODEL", DEFAULT_CHAT_MODEL),
    )
    return parser.parse_args()


def build_graph(args: argparse.Namespace) -> RagGraph:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing OPENAI_API_KEY in environment or .env")

    llm = OpenAIClient(
        api_key=api_key,
        embedding_model=args.embedding_model,
        chat_model=args.llm_model,
    )
    retriever = QdrantRetriever(
        embedder=llm,
        collection=args.collection,
        path=None if args.qdrant_url else args.qdrant_path,
        url=args.qdrant_url,
        api_key=os.getenv("QDRANT_API_KEY"),
        top_k=args.top_k,
        min_score=args.min_score,
    )
    return RagGraph(retriever=retriever, llm=llm)


def print_answer(answer: RagAnswer) -> None:
    print()
    print(answer.text)

    if answer.has_answer and answer.chunks:
        print()
        print("Sources:")
        for index, chunk in enumerate(unique_chunks(answer.chunks), start=1):
            print(f"{index}. {chunk.source_line()}")
    print()


def unique_chunks(chunks: list[Chunk]) -> list[Chunk]:
    unique: list[Chunk] = []
    seen: set[str] = set()
    for chunk in chunks:
        key = chunk.article_id or chunk.id
        if key in seen:
            continue
        seen.add(key)
        unique.append(chunk)
    return unique


def chat_loop(graph: RagGraph) -> None:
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

        print_answer(graph.ask(question))


def main() -> int:
    args = parse_args()
    graph = build_graph(args)
    try:
        chat_loop(graph)
    finally:
        graph.retriever.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
