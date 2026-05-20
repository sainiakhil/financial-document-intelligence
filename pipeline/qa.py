"""Natural language QA over extracted document entities using LangChain."""

from __future__ import annotations
import json
from dataclasses import dataclass
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.language_models import BaseChatModel
from .extraction import DocumentEntities


_SYSTEM_PROMPT = """You are a financial document assistant. You have access to structured data \
extracted from one or more financial documents (invoices, receipts, bank statements).

Answer the user's question using ONLY the provided document data. Be concise and precise. \
If the answer is not present in the data, say so clearly — do not guess.

Document data:
{document_context}"""

_HUMAN_PROMPT = "{question}"


@dataclass
class QAResult:
    answer: str
    source_fields: list[str]  # which entity fields were relevant


def _entities_to_context(entities_list: list[DocumentEntities]) -> str:
    """Serialize extracted entities into a readable context string for the LLM."""
    docs = []
    for i, entities in enumerate(entities_list, 1):
        d = entities.to_dict()
        # Filter out null fields to keep context tight
        non_null = {k: v for k, v in d.items() if v is not None and v != []}
        docs.append(f"Document {i}:\n" + json.dumps(non_null, indent=2))
    return "\n\n".join(docs) if docs else "No extracted data available."


def build_qa_chain(llm: BaseChatModel):
    """Return a runnable chain: {'question': ..., 'document_context': ...} → str."""
    prompt = ChatPromptTemplate.from_messages([
        ("system", _SYSTEM_PROMPT),
        ("human", _HUMAN_PROMPT),
    ])
    return prompt | llm | StrOutputParser()


def answer_question(
    question: str,
    entities_list: list[DocumentEntities],
    llm: BaseChatModel,
) -> QAResult:
    """Answer a natural language question over extracted document entities."""
    chain = build_qa_chain(llm)
    context = _entities_to_context(entities_list)

    answer = chain.invoke({
        "question": question,
        "document_context": context,
    })

    # Simple heuristic: which entity fields appear in the question
    field_names = ["vendor_name", "invoice_number", "invoice_date",
                   "total_amount", "tax_amount", "gstin", "line_items"]
    q_lower = question.lower()
    relevant = [f for f in field_names if any(
        kw in q_lower for kw in [f.replace("_", " "), f.replace("_amount", ""), f]
    )]

    return QAResult(answer=answer, source_fields=relevant)
