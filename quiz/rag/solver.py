"""Solvers for the RAG experiments: given a multiple-choice question, choose an option.

- LLMSolver ("vanilla"): the LLM sees only the question and the options.
- RAGSolver: first search with a SearchTool, put the passages into the prompt, then ask.
  The search query is either fixed (question + options) or written by the LLM itself.

Kept here, isolated from quiz/solver.py, until the solver design is agreed in the team.

A question is a dict in the quiz server's format: {"text": ..., "options": [{"id": 0, "text": ...}, ...]}.
Solvers never look at an "answer" field; the evaluation removes it anyway.
"""
from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from .query import question_with_options
from .tool import SearchTool, format_chunks

LETTERS = "ABCD"

SYSTEM_PROMPT = ("You are an expert quiz player. Answer multiple-choice questions correctly. "
                 "Reply with the letter of the correct option only.")

# How the LLM should write its own search query. Keywords suit BM25 (exact word matching);
# a natural sentence suits dense search (embedding models are trained on real questions).
QUERY_PROMPTS = {
    "keywords": ("Write a short search query (3 to 8 keywords) to find the Wikipedia passage that "
                 "answers this question. Use the most specific names and terms. "
                 "Reply with the query only."),
    "sentence": ("Write one short, natural search sentence or question (at most 20 words) to find the "
                 "Wikipedia passage that answers this question. Mention the most specific names and terms. "
                 "Reply with the sentence only."),
}


@dataclass
class Answer:
    option: int | None                # chosen option id (0-3), None if the output had no valid letter
    raw_output: str = ""              # what the model wrote
    query: str | None = None          # the search query (RAG only)
    chunk_ids: list[str] = field(default_factory=list)  # the passages it was given (RAG only)


# --- prompts and parsing -----------------------------------------------------

def format_question(question: dict) -> str:
    lines = [f"Question: {question['text']}"]
    for i, option in enumerate(question["options"]):
        lines.append(f"{LETTERS[i]}. {option['text']}")
    return "\n".join(lines)


def answer_messages(question: dict, context: str | None = None) -> list[dict]:
    """The chat messages that ask for the answer, with or without retrieved passages."""
    user = format_question(question) + "\nAnswer:"
    if context:
        user = ("Use the passages below if they are relevant; otherwise use your own knowledge.\n\n"
                f"Passages:\n{context}\n\n{user}")
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def query_messages(question: dict, style: str = "keywords") -> list[dict]:
    """The chat messages that ask the LLM to write a search query in the given style."""
    return [{"role": "user", "content": f"{QUERY_PROMPTS[style]}\n\n{format_question(question)}"}]


def strip_thinking(text: str) -> str:
    """Remove a <think>...</think> block that reasoning models may emit."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def parse_letter(text: str) -> int | None:
    """The first standalone A-D in the model's output, as an option id."""
    match = re.search(r"\b([ABCD])\b", strip_thinking(text))
    return LETTERS.index(match.group(1)) if match else None


def clean_query(text: str) -> str:
    """First line of the model's output, without quotes or a 'Query:' prefix, at most 200 chars."""
    lines = strip_thinking(text).splitlines() or [""]
    line = re.sub(r"^(search )?query:\s*", "", lines[0].strip(), flags=re.IGNORECASE)
    return line.strip("\"' ")[:200]


# --- talking to the model ----------------------------------------------------

def chat_batch(llm, conversations: list[list[dict]], max_tokens: int, temperature: float = 0.0) -> list[str]:
    """Run many chat prompts at once and return the generated texts.

    With our VLLM backend all prompts go to vLLM together (much faster than one by one), and
    "thinking" is switched off for models that have it (Qwen3.x), so they answer directly.
    TODO (team): move this into quiz.backend.VLLM as a batched chat method.
    Any other LLM (e.g. a fake for testing) is called one conversation at a time.
    """
    if not hasattr(llm, "engine"):
        return [llm.chat(llm.with_system_prompt(m), max_tokens=max_tokens)["content"] for m in conversations]

    from vllm import SamplingParams

    tokenizer = llm.engine.get_tokenizer()
    prompts = []
    for messages in conversations:
        try:
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                   enable_thinking=False)
        except TypeError:  # templates without a thinking switch
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prompts.append(prompt)
    params = SamplingParams(temperature=temperature, max_tokens=max_tokens)
    outputs = llm.engine.generate(prompts, params, use_tqdm=False)
    return [o.outputs[0].text for o in outputs]


# --- the solvers -------------------------------------------------------------

class Solver(ABC):
    """Given questions, choose options. solve_batch() is the main method: batching is
    what makes evaluating hundreds of questions on a GPU fast."""

    @abstractmethod
    def solve_batch(self, questions: list[dict]) -> list[Answer]:
        ...

    def solve(self, question: dict) -> Answer:
        return self.solve_batch([question])[0]


class LLMSolver(Solver):
    """Vanilla: the LLM answers from its own knowledge."""

    def __init__(self, llm):
        self.llm = llm

    def solve_batch(self, questions: list[dict]) -> list[Answer]:
        outputs = chat_batch(self.llm, [answer_messages(q) for q in questions], max_tokens=5)
        return [Answer(parse_letter(out), raw_output=out) for out in outputs]


class RAGSolver(Solver):
    """Search first, then answer with the passages in the prompt.

    query_mode:
      "question+options": search with the question followed by all options (best in our
                          retrieval evaluation)
      "llm":              the LLM first writes its own search query (the step a tool-calling
                          agent would take), then we search with it
    query_style (only for "llm"): "keywords" or "sentence", see QUERY_PROMPTS
    """

    def __init__(self, llm, tool: SearchTool, query_mode: str = "question+options",
                 query_style: str = "keywords"):
        if query_mode not in ("question+options", "llm"):
            raise ValueError(f"unknown query_mode {query_mode}")
        if query_style not in QUERY_PROMPTS:
            raise ValueError(f"unknown query_style {query_style}")
        self.llm = llm
        self.tool = tool
        self.query_mode = query_mode
        self.query_style = query_style

    def make_queries(self, questions: list[dict]) -> list[str]:
        if self.query_mode == "llm":
            outputs = chat_batch(self.llm, [query_messages(q, self.query_style) for q in questions],
                                 max_tokens=48)
            return [clean_query(out) or q["text"] for out, q in zip(outputs, questions)]
        return [question_with_options(q["text"], [o["text"] for o in q["options"]])[0] for q in questions]

    def solve_batch(self, questions: list[dict]) -> list[Answer]:
        queries = self.make_queries(questions)
        results = [self.tool.search(query) for query in queries]
        contexts = [format_chunks(chunks, self.tool.max_chars) for chunks in results]
        outputs = chat_batch(self.llm, [answer_messages(q, c) for q, c in zip(questions, contexts)],
                             max_tokens=5)
        return [Answer(parse_letter(out), raw_output=out, query=query, chunk_ids=[c.chunk_id for c in chunks])
                for out, query, chunks in zip(outputs, queries, results)]
