"""Prompts for every LLM role in the project.

HyDE prompts are copied verbatim from the official repository
(github.com/texttron/hyde, src/hyde/promptor.py; = Appendix A.1 of the paper).
NFCORPUS is ours: the paper has no NFCorpus prompt, so it follows the same style.
"""

from __future__ import annotations

# --- Role 1: generator of hypothetical documents (HyDE) -------------------------------

WEB_SEARCH = """Please write a passage to answer the question.
Question: {}
Passage:"""

SCIFACT = """Please write a scientific paper passage to support/refute the claim.
Claim: {}
Passage:"""

ARGUANA = """Please write a counter argument for the passage.
Passage: {}
Counter Argument:"""

TREC_COVID = """Please write a scientific paper passage to answer the question.
Question: {}
Passage:"""

FIQA = """Please write a financial article passage to answer the question.
Question: {}
Passage:"""

DBPEDIA_ENTITY = """Please write a passage to answer the question.
Question: {}
Passage:"""

TREC_NEWS = """Please write a news passage about the topic.
Topic: {}
Passage:"""

# Ours (not in the HyDE paper). NFCorpus queries are a mix of questions and article titles.
NFCORPUS = """Please write a medical or nutrition article passage about the query.
Query: {}
Passage:"""

HYDE_PROMPTS = {
    "web search": WEB_SEARCH,
    "scifact": SCIFACT,
    "arguana": ARGUANA,
    "trec-covid": TREC_COVID,
    "fiqa": FIQA,
    "dbpedia-entity": DBPEDIA_ENTITY,
    "trec-news": TREC_NEWS,
    "nfcorpus": NFCORPUS,
}


def hyde_prompt(task: str, query: str) -> str:
    return HYDE_PROMPTS[task].format(query)


# HyDE used a completion model that simply continued after "Passage:". Chat models tend to add a
# label ("**Passage:**") or a preamble ("Here is a passage..."), so a system message asks for the
# passage alone; the user message stays the paper's prompt verbatim.
HYDE_SYSTEM = "Reply with the passage text only: no title, label, preamble or closing remark."


def hyde_messages(task: str, query: str) -> list[dict]:
    return [{"role": "system", "content": HYDE_SYSTEM}, {"role": "user", "content": hyde_prompt(task, query)}]


# --- Role 2: relevance judge (one output token) ---------------------------------------
# Binary prompt in the spirit of UMBRELA / ReDE-RF, with a per-task notion of relevance.

RELEVANCE_DEFINITIONS = {
    "scifact": "contains scientific evidence that supports or refutes the claim",
    "trec-covid": "contains information that helps answer the question",
    "fiqa": "helps answer the financial question",
    "nfcorpus": "discusses the medical or nutrition topic of the query",
    "arguana": "is a counter-argument to the query argument",
}
DEFAULT_RELEVANCE = "answers the query or contains information that helps answer it"

JUDGE_SYSTEM = "You are a careful search quality rater who judges whether a passage is relevant to a query."

JUDGE_TEMPLATE = """A passage is relevant if it {definition}.

Query: {query}
Passage: {passage}

Is the passage relevant to the query? Answer with a single digit: 1 for relevant, 0 for not relevant."""


def judge_messages(task: str, query: str, passage: str) -> list[dict]:
    definition = RELEVANCE_DEFINITIONS.get(task, DEFAULT_RELEVANCE)
    return [
        {"role": "system", "content": JUDGE_SYSTEM},
        {"role": "user", "content": JUDGE_TEMPLATE.format(definition=definition, query=query, passage=passage)},
    ]


# Batched judging: all passages of a query in one request (one request instead of k under a rate
# limit). The answer is one digit per passage, space-separated, so each digit is its own token and
# its logprobs give a per-passage P(relevant), as in pointwise judging.
JUDGE_BATCH_TEMPLATE = """A passage is relevant if it {definition}.

Query: {query}

Passages:
{passages}

Judge each passage on its own: is it relevant to the query? Answer with exactly {n} digits separated by \
single spaces, one per passage in the order given: 1 for relevant, 0 for not relevant. Write nothing else."""


def judge_batch_messages(task: str, query: str, passages: list[str]) -> list[dict]:
    definition = RELEVANCE_DEFINITIONS.get(task, DEFAULT_RELEVANCE)
    listing = "\n".join(f"[{i}] {p}" for i, p in enumerate(passages, start=1))
    return [
        {"role": "system", "content": JUDGE_SYSTEM},
        {"role": "user", "content": JUDGE_BATCH_TEMPLATE.format(definition=definition, query=query,
                                                               passages=listing, n=len(passages))},
    ]


# --- Role 3: writer of near-miss negatives (add-on L3) --------------------------------

NEAR_MISS = """Please write a passage that is on the same topic as the query and uses similar words, \
but does NOT answer it. For example, it can discuss a related but different question.
Query: {}
Passage:"""

# Per task, the same wording as the HyDE prompt: (document type, what the query is called, what
# "answering" it means). Tasks not listed use NEAR_MISS's generic wording.
TASK_WORDING = {
    "scifact": ("scientific paper passage", "claim", "support or refute the claim"),
    "trec-covid": ("scientific paper passage", "question", "answer the question"),
    "fiqa": ("financial article passage", "question", "answer the question"),
    "nfcorpus": ("medical or nutrition article passage", "query", "address the query"),
}
DEFAULT_WORDING = ("passage", "query", "answer it")

NEAR_MISS_TASK = """Please write a {doc} that is on the same topic as the {kind} and uses similar words, \
but does NOT {answer}. For example, it can discuss a related but different question or finding.
{Kind}: {query}
Passage:"""


def near_miss_messages(task: str, query: str) -> list[dict]:
    """A near-miss (on-topic, non-answering) passage; the system message is HyDE's (passage text only)."""
    if task in TASK_WORDING:
        doc, kind, answer = TASK_WORDING[task]
        prompt = NEAR_MISS_TASK.format(doc=doc, kind=kind, Kind=kind.capitalize(), answer=answer, query=query)
    else:
        prompt = NEAR_MISS.format(query)
    return [{"role": "system", "content": HYDE_SYSTEM}, {"role": "user", "content": prompt}]


# --- Role 4: grounded rewriter (add-on L4) --------------------------------------------

REGENERATE = """Below are passages from the collection that were judged relevant to the query.

{evidence}

Using only facts consistent with these passages, write a passage that answers the query.
Query: {query}
Passage:"""

# regenerate_messages builds on REGENERATE with the task wording, says that the judge can be wrong, and
# asks for a passage in the model's own words: with REGENERATE's wording, Nemotron-3.5 Lightning returned
# one of the evidence passages verbatim in 50 of 80 rewrites (10-query SciFact pilot).
# The main L4 setting also gives the model its own earlier hypothetical document as a draft to rewrite.
_EVIDENCE = """Below are passages from the collection that a relevance judge marked as relevant to the {kind}. \
The judge makes mistakes: ignore any passage that is off-topic.

{evidence}

"""
_OWN_WORDS = """Write it in your own words: do not copy sentences from the passages, and do not just repeat \
one of them.
{Kind}: {query}
Passage:"""

REGENERATE_DRAFT = _EVIDENCE + """Here is a draft {doc} that you wrote for the {kind} before seeing these passages:
{draft}

Rewrite the draft as a new {doc} that would {answer}. Keep what the passages support, correct or drop \
what they contradict, and add the key facts they report. """ + _OWN_WORDS

REGENERATE_FRESH = _EVIDENCE + """Using only facts consistent with these passages, write a {doc} that would \
{answer}. """ + _OWN_WORDS


def regenerate_messages(task: str, query: str, evidence: list[str], draft: str | None = None) -> list[dict]:
    """Grounded regeneration: evidence passages (and optionally a draft to rewrite) -> one passage."""
    listing = "\n\n".join(f"[{i}] {p}" for i, p in enumerate(evidence, start=1))
    doc, kind, answer = TASK_WORDING.get(task, DEFAULT_WORDING)
    template = REGENERATE_FRESH if draft is None else REGENERATE_DRAFT
    prompt = template.format(evidence=listing, draft=draft, doc=doc, kind=kind, Kind=kind.capitalize(),
                             answer=answer, query=query)
    return [{"role": "system", "content": HYDE_SYSTEM}, {"role": "user", "content": prompt}]

# --- Role 5: router signal (add-on L5) ------------------------------------------------

FAMILIARITY = """How much do you know about the topic of this query? Answer with a single digit \
from 0 (nothing) to 3 (a lot).
Query: {}"""
