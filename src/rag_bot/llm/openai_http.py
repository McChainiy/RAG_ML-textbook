"""Minimal OpenAI HTTP clients used by the local RAG CLI."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from rag_bot.llm.contracts import GroundedAnswer, GroundedLLMClient
from rag_bot.retrieval.contracts import RetrievedChunk


DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
DEFAULT_CHAT_MODEL = "gpt-4o-mini"


@dataclass(frozen=True)
class OpenAIEmbeddingClient:
    """Small embedding client using OpenAI's HTTP API directly."""

    api_key: str
    model: str = DEFAULT_EMBEDDING_MODEL
    base_url: str = DEFAULT_OPENAI_BASE_URL

    def embed_query(self, text: str) -> list[float]:
        payload = {"model": self.model, "input": text}
        response = post_json(
            url=f"{self.base_url.rstrip('/')}/embeddings",
            api_key=self.api_key,
            payload=payload,
        )
        data = response.get("data") or []
        if not data:
            raise RuntimeError("OpenAI embeddings response did not contain data")
        embedding = data[0].get("embedding")
        if not isinstance(embedding, list):
            raise RuntimeError("OpenAI embeddings response did not contain a vector")
        return [float(value) for value in embedding]


@dataclass(frozen=True)
class OpenAIGroundedLLMClient(GroundedLLMClient):
    """Generate answers from retrieved chunks with explicit citation ids."""

    api_key: str
    model: str = DEFAULT_CHAT_MODEL
    base_url: str = DEFAULT_OPENAI_BASE_URL
    max_context_chars: int = 14_000

    def answer(
        self,
        *,
        question: str,
        context: list[RetrievedChunk],
    ) -> GroundedAnswer:
        context_text = render_context(context, max_chars=self.max_context_chars)
        allowed_citations = {chunk.chunk_id for chunk in context}
        payload = {
            "model": self.model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You answer questions only from the provided knowledge "
                        "base context. If the context does not contain enough "
                        "information, return has_answer=false. Return JSON with "
                        "keys: has_answer, answer, citations. Citations must be "
                        "chunk ids from the context."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Question:\n{question}\n\n"
                        f"Knowledge base context:\n{context_text}"
                    ),
                },
            ],
        }
        response = post_json(
            url=f"{self.base_url.rstrip('/')}/chat/completions",
            api_key=self.api_key,
            payload=payload,
        )
        content = extract_chat_content(response)
        parsed = parse_answer_json(content)
        citations = [
            citation
            for citation in parsed.citations
            if citation in allowed_citations
        ]
        return GroundedAnswer(
            answer=parsed.answer,
            has_answer=parsed.has_answer,
            citations=citations,
        )


def post_json(*, url: str, api_key: str, payload: dict[str, Any]) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    request = Request(
        url,
        data=data,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urlopen(request, timeout=60) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        body = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"OpenAI API request failed: {error.code} {body}") from error


def render_context(context: list[RetrievedChunk], *, max_chars: int) -> str:
    blocks: list[str] = []
    used_chars = 0
    for chunk in context:
        payload = chunk.payload
        source = citation_label(payload)
        block = (
            f"[{chunk.chunk_id}]\n"
            f"Source: {source}\n"
            f"Text:\n{chunk.text.strip()}"
        )
        if used_chars + len(block) > max_chars and blocks:
            break
        blocks.append(block)
        used_chars += len(block)
    return "\n\n---\n\n".join(blocks)


def citation_label(payload: dict[str, Any]) -> str:
    title = payload.get("title") or "Untitled"
    article_id = payload.get("article_id")
    page_start = payload.get("page_start")
    page_end = payload.get("page_end")

    parts = []
    if article_id:
        parts.append(f"article {article_id}")
    parts.append(str(title))
    if page_start and page_end:
        pages = str(page_start) if page_start == page_end else f"{page_start}-{page_end}"
        parts.append(f"pages {pages}")
    return ", ".join(parts)


def extract_chat_content(response: dict[str, Any]) -> str:
    choices = response.get("choices") or []
    if not choices:
        raise RuntimeError("OpenAI chat response did not contain choices")
    message = choices[0].get("message") or {}
    content = message.get("content")
    if not isinstance(content, str):
        raise RuntimeError("OpenAI chat response did not contain text content")
    return content


def parse_answer_json(content: str) -> GroundedAnswer:
    try:
        raw = json.loads(content)
    except json.JSONDecodeError:
        return GroundedAnswer(
            answer=content.strip(),
            has_answer=bool(content.strip()),
            citations=[],
        )

    citations = raw.get("citations") or []
    if not isinstance(citations, list):
        citations = []

    return GroundedAnswer(
        answer=str(raw.get("answer") or "").strip(),
        has_answer=bool(raw.get("has_answer")),
        citations=[str(item) for item in citations],
    )
