"""Training-free baselines. Every one of these is a row in the results table.

A learned per-tenant adapter has to beat all of them, so make them strong. It
is embarrassingly common for a paper to lose to a well-tuned retrieval baseline
that the authors implemented in ten minutes.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from .schema import TenantSchema, json_schema_view, schema_cards


@dataclass
class PromptBudget:
    """Approximate token accounting so the table's token column is honest."""

    chars_per_token: float = 3.6

    def estimate(self, text: str) -> int:
        return int(math.ceil(len(text) / self.chars_per_token))


def full_schema_prompt(schema: TenantSchema, utterance: str, style: str = "cards") -> str:
    """Baseline 1: put everything in the context and hope.

    `style="json"` is the conventional OpenAI-style function definition;
    `style="cards"` is the compact rendering. Comparing the two is the
    canonicalization ablation.
    """
    view = schema_cards(schema) if style == "cards" else json_schema_view(schema)
    return (
        "You are a CRM assistant. Emit exactly one tool call as JSON.\n\n"
        f"Available objects and fields:\n{view}\n\n"
        f"Request: {utterance}\nTool call:"
    )


# --------------------------------------------------------------------------
# Baseline 2: retrieval over the tool inventory
# --------------------------------------------------------------------------

_TOKEN = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.replace("__c", " ").replace("_", " ").lower())


class BM25Retriever:
    """Small dependency-free BM25 over per-object documents.

    Deliberately simple. Upgrade to a dense retriever plus a hierarchy-aware
    reranker once the simple version is your measured floor, not before.
    """

    def __init__(self, schema: TenantSchema, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.names = [obj.name for obj in schema.objects]
        self.docs = [_tokens(schema_cards(schema, objects=[obj.name])) for obj in schema.objects]
        self.lengths = [len(doc) for doc in self.docs]
        self.avg_len = sum(self.lengths) / max(len(self.docs), 1)
        self.counters = [Counter(doc) for doc in self.docs]
        self.df: Counter[str] = Counter()
        for counter in self.counters:
            self.df.update(counter.keys())
        self.n_docs = len(self.docs)

    def _idf(self, term: str) -> float:
        df = self.df.get(term, 0)
        return math.log(1 + (self.n_docs - df + 0.5) / (df + 0.5))

    def search(self, query: str, top_k: int = 2) -> list[str]:
        scores = []
        query_terms = _tokens(query)
        for i, counter in enumerate(self.counters):
            score = 0.0
            for term in query_terms:
                tf = counter.get(term, 0)
                if tf == 0:
                    continue
                norm = 1 - self.b + self.b * self.lengths[i] / max(self.avg_len, 1e-9)
                score += self._idf(term) * tf * (self.k1 + 1) / (tf + self.k1 * norm)
            scores.append((score, self.names[i]))
        scores.sort(reverse=True)
        return [name for _, name in scores[:top_k]]


def retrieved_schema_prompt(
    schema: TenantSchema, utterance: str, retriever: BM25Retriever, top_k: int = 2
) -> str:
    """Baseline 2: retrieve the relevant objects, show only those."""
    selected = retriever.search(utterance, top_k=top_k)
    if not selected:
        selected = [schema.objects[0].name]
    view = schema_cards(schema, objects=selected)
    return (
        "You are a CRM assistant. Emit exactly one tool call as JSON.\n\n"
        f"Possibly relevant objects and fields:\n{view}\n\n"
        f"Request: {utterance}\nTool call:"
    )


# --------------------------------------------------------------------------
# Baseline 3: schema compression
# --------------------------------------------------------------------------


def compressed_schema_prompt(schema: TenantSchema, utterance: str, max_fields: int = 8) -> str:
    """Baseline 3: truncate every object's card to its first `max_fields`.

    This is the crude version. Swap in a real prompt compressor once the crude
    version has given you a number to beat.
    """
    view = schema_cards(schema, max_fields=max_fields)
    return (
        "You are a CRM assistant. Emit exactly one tool call as JSON.\n\n"
        f"Available objects and fields (truncated):\n{view}\n\n"
        f"Request: {utterance}\nTool call:"
    )


BASELINES = {
    "full_json": lambda schema, utterance: full_schema_prompt(schema, utterance, style="json"),
    "full_cards": lambda schema, utterance: full_schema_prompt(schema, utterance, style="cards"),
    "compressed": lambda schema, utterance: compressed_schema_prompt(schema, utterance),
}
