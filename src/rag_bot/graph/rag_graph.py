"""LangGraph workflow for retrieval and grounded answer generation."""

from __future__ import annotations

from functools import partial
from typing import Final, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from rag_bot.models import Chunk, LlmAnswer, RagAnswer


RetrievalRoute = Literal["context_found", "context_not_found"]
GenerationRoute = Literal["answer_found", "answer_not_found"]

NO_ANSWER: Final = "The knowledge base does not contain an answer to this question."

RETRIEVE_NODE: Final = "retrieve"
GENERATE_ANSWER_NODE: Final = "generate_answer"
FINALIZE_ANSWER_NODE: Final = "finalize_answer"
NO_ANSWER_NODE: Final = "no_answer"

CONTEXT_FOUND: Final[RetrievalRoute] = "context_found"
CONTEXT_NOT_FOUND: Final[RetrievalRoute] = "context_not_found"
ANSWER_FOUND: Final[GenerationRoute] = "answer_found"
ANSWER_NOT_FOUND: Final[GenerationRoute] = "answer_not_found"

RETRIEVAL_EDGES: Final = {
    CONTEXT_FOUND: GENERATE_ANSWER_NODE,
    CONTEXT_NOT_FOUND: NO_ANSWER_NODE,
}
GENERATION_EDGES: Final = {
    ANSWER_FOUND: FINALIZE_ANSWER_NODE,
    ANSWER_NOT_FOUND: NO_ANSWER_NODE,
}


class RagState(TypedDict, total=False):
    question: str
    chunks: list[Chunk]
    llm_answer: LlmAnswer
    result: RagAnswer


class RagGraph:
    """Public interface around the compiled RAG workflow."""

    def __init__(self, retriever, llm) -> None:
        self.retriever = retriever
        self.compiled = build_graph(retriever, llm)

    def ask(self, question: str) -> RagAnswer:
        question = question.strip()
        if not question:
            raise ValueError("Question must not be empty")

        state = self.compiled.invoke({"question": question})
        return state["result"]


def build_graph(retriever, llm):
    graph = StateGraph(RagState)
    graph.add_node(RETRIEVE_NODE, partial(retrieve_node, retriever=retriever))
    graph.add_node(
        GENERATE_ANSWER_NODE,
        partial(generate_answer_node, llm=llm),
    )
    graph.add_node(FINALIZE_ANSWER_NODE, finalize_answer_node)
    graph.add_node(NO_ANSWER_NODE, no_answer_node)

    graph.add_edge(START, RETRIEVE_NODE)
    graph.add_conditional_edges(
        RETRIEVE_NODE,
        route_after_retrieval,
        RETRIEVAL_EDGES,
    )
    graph.add_conditional_edges(
        GENERATE_ANSWER_NODE,
        route_after_generation,
        GENERATION_EDGES,
    )
    graph.add_edge(FINALIZE_ANSWER_NODE, END)
    graph.add_edge(NO_ANSWER_NODE, END)
    return graph.compile()


def retrieve_node(state: RagState, *, retriever) -> RagState:
    return {"chunks": retriever.search(state["question"])}


def route_after_retrieval(
    state: RagState,
) -> RetrievalRoute:
    return CONTEXT_FOUND if state["chunks"] else CONTEXT_NOT_FOUND


def generate_answer_node(state: RagState, *, llm) -> RagState:
    return {"llm_answer": llm.answer(state["question"], state["chunks"])}


def route_after_generation(
    state: RagState,
) -> GenerationRoute:
    answer = state["llm_answer"]
    return ANSWER_FOUND if answer.has_answer and answer.text else ANSWER_NOT_FOUND


def finalize_answer_node(state: RagState) -> RagState:
    answer = state["llm_answer"]
    return {
        "result": RagAnswer(
            text=answer.text,
            has_answer=True,
            chunks=cited_chunks(answer, state["chunks"]),
        )
    }


def no_answer_node(_state: RagState) -> RagState:
    return {"result": RagAnswer(text=NO_ANSWER, has_answer=False, chunks=[])}


def cited_chunks(answer: LlmAnswer, chunks: list[Chunk]) -> list[Chunk]:
    cited = set(answer.citations)
    return [chunk for chunk in chunks if not cited or chunk.id in cited]
