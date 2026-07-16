"""OpenAI adapter used by the RAG graph."""

from __future__ import annotations

import json

from openai import OpenAI

from rag_bot.models import Chunk, LlmAnswer


class OpenAIClient:
    """Creates query embeddings and grounded answers."""

    def __init__(
        self,
        api_key: str,
        *,
        embedding_model: str = "text-embedding-3-small",
        chat_model: str = "gpt-4o-mini",
    ) -> None:
        self.client = OpenAI(api_key=api_key)
        self.embedding_model = embedding_model
        self.chat_model = chat_model

    def embed(self, text: str) -> list[float]:
        response = self.client.embeddings.create(
            model=self.embedding_model,
            input=text,
        )
        return list(response.data[0].embedding)

    def answer(self, question: str, chunks: list[Chunk]) -> LlmAnswer:
        response = self.client.chat.completions.create(
            model=self.chat_model,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Answer only from the provided context. If the context "
                        "does not answer the question, return has_answer=false. "
                        "Return JSON: has_answer, answer, citations. Citations "
                        "must be chunk ids from the context."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Question:\n{question}\n\n"
                        f"Context:\n{format_context(chunks)}"
                    ),
                },
            ],
        )
        content = response.choices[0].message.content or "{}"
        return parse_llm_answer(content, allowed_ids={chunk.id for chunk in chunks})


def format_context(chunks: list[Chunk]) -> str:
    return "\n\n---\n\n".join(
        f"[{chunk.id}]\nSource: {chunk.source_line()}\nText:\n{chunk.text}"
        for chunk in chunks
    )


def parse_llm_answer(content: str, *, allowed_ids: set[str]) -> LlmAnswer:
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        return LlmAnswer(
            text=content.strip(),
            has_answer=bool(content.strip()),
            citations=[],
        )

    citations = data.get("citations") or []
    if not isinstance(citations, list):
        citations = []

    return LlmAnswer(
        text=str(data.get("answer") or "").strip(),
        has_answer=bool(data.get("has_answer")),
        citations=[str(item) for item in citations if str(item) in allowed_ids],
    )
