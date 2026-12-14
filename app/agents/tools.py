import ast
import operator

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from app.core.config import Settings
from app.models.domain import RetrievedChunk
from app.rag.vector_store import VectorStore
from app.services.memory_service import ConversationMemory
from app.services.retrieval_service import QueryEmbedder, retrieve_relevant_chunks


class AgentRunContext:
    """Accumulates ground-truth evidence gathered during one agent run.

    Tool functions write into this as a side effect. The agent loop reads it
    afterwards to build citations from real retrieval results — never from
    parsing the LLM's own text, which could invent or garble a source.
    """

    def __init__(self) -> None:
        self.retrieved_chunks: list[RetrievedChunk] = []
        self.tools_used: list[str] = []


class KnowledgeSearchInput(BaseModel):
    query: str = Field(description="The search query to find relevant information in the uploaded documents")


class DocumentLookupInput(BaseModel):
    document_id_or_filename: str = Field(
        description="A document_id or filename (or part of one) to look up in the knowledge base"
    )


class ConversationHistoryInput(BaseModel):
    """No inputs needed — this tool just returns recent conversation turns."""


class CalculatorInput(BaseModel):
    expression: str = Field(description="A basic arithmetic expression, e.g. '12 * 4' or '(10 + 5) / 3'")


_SAFE_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


def _safe_eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPERATORS:
        return _SAFE_OPERATORS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPERATORS:
        return _SAFE_OPERATORS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("only numbers and + - * / ** ( ) are allowed")


def evaluate_arithmetic(expression: str) -> float:
    """Parse and evaluate a purely arithmetic expression. Never uses eval()."""
    tree = ast.parse(expression, mode="eval")
    return _safe_eval(tree.body)


def build_agent_tools(
    settings: Settings,
    embedder: QueryEmbedder,
    vector_store: VectorStore,
    memory: ConversationMemory,
    conversation_id: str,
    run_context: AgentRunContext,
) -> list[StructuredTool]:
    """Build the tools available to the agent for one run.

    Tools are created fresh per request because they close over request-specific
    state (which vector store, which conversation) — the agent itself just sees
    a stateless list of callables with names and schemas.
    """

    def knowledge_base_search(query: str) -> str:
        chunks = retrieve_relevant_chunks(query, settings, embedder=embedder, vector_store=vector_store)
        run_context.retrieved_chunks.extend(chunks)
        if not chunks:
            return "No relevant information was found in the knowledge base for this query."
        return "\n".join(f"- [{c.filename}] {c.content}" for c in chunks)

    def document_lookup(document_id_or_filename: str) -> str:
        documents = vector_store.list_documents()
        needle = document_id_or_filename.lower()
        matches = [
            d
            for d in documents
            if needle in str(d.get("document_id", "")).lower()
            or needle in str(d.get("filename", "")).lower()
        ]
        if not matches:
            return f"No document matching '{document_id_or_filename}' was found in the knowledge base."
        return "\n".join(
            f"- document_id={d['document_id']} filename={d['filename']} chunks={d['chunk_count']}"
            for d in matches
        )

    def conversation_history_lookup() -> str:
        history = memory.get_history(conversation_id, max_messages=settings.max_history_messages)
        if not history:
            return "There is no prior conversation history."
        return "\n".join(f"{role}: {content}" for role, content in history)

    def calculator(expression: str) -> str:
        try:
            result = evaluate_arithmetic(expression)
        except (ValueError, SyntaxError, ZeroDivisionError, TypeError) as exc:
            return f"Could not calculate '{expression}': {exc}"
        return str(result)

    return [
        StructuredTool.from_function(
            func=knowledge_base_search,
            name="knowledge_base_search",
            description=(
                "Search the user's uploaded documents for information relevant to a query. Use "
                "this whenever the question could be answered from the knowledge base. If the "
                "first search doesn't help, call this again with a reformulated query."
            ),
            args_schema=KnowledgeSearchInput,
        ),
        StructuredTool.from_function(
            func=document_lookup,
            name="document_lookup",
            description=(
                "Look up whether a specific document exists in the knowledge base and how many "
                "chunks it has, by document_id or filename. Use this when the user asks about a "
                "specific document by name rather than asking a content question."
            ),
            args_schema=DocumentLookupInput,
        ),
        StructuredTool.from_function(
            func=conversation_history_lookup,
            name="conversation_history",
            description=(
                "Retrieve the recent conversation history for this conversation. Use this if you "
                "need to recall what was discussed earlier to understand a follow-up question."
            ),
            args_schema=ConversationHistoryInput,
        ),
        StructuredTool.from_function(
            func=calculator,
            name="calculator",
            description=(
                "Evaluate a basic arithmetic expression (+, -, *, /, **, parentheses). Use this "
                "for any numeric calculation instead of computing it yourself."
            ),
            args_schema=CalculatorInput,
        ),
    ]
