"""The solvers: given a question, decide which option to answer, or skip.

Each strategy (e.g. always skip, plain LLM, RAG, agent with tools) is its own class
with the same interface. Solvers use the LLM and tools but know nothing about the server.

This module holds what every solver shares:
- Answer: what a solver returns
- Solver: the interface (solve_batch / solve)
- the basic prompt (question + options, optionally with retrieved passages) and parsing of the letter
- chat_batch: running many prompts through the LLM at once
- LLMSolver: the plain ("vanilla") LLM

Specialised solvers live next to what they use, e.g. quiz.rag.solver.RAGSolver.

A question is a dict in the quiz server's format: {"text": ..., "options": [{"id": 0, "text": ...}, ...]}.
Solvers never look at an "answer" field; the evaluation removes it anyway.
"""
from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

LETTERS = "ABCD"

SYSTEM_PROMPT = ("You are an expert quiz player. Answer multiple-choice questions correctly. "
                 "Reply with the letter of the correct option only.")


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


def strip_thinking(text: str) -> str:
    """Remove a <think>...</think> block that reasoning models may emit."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def parse_letter(text: str) -> int | None:
    """The first standalone A-D in the model's output, as an option id."""
    match = re.search(r"\b([ABCD])\b", strip_thinking(text))
    return LETTERS.index(match.group(1)) if match else None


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
