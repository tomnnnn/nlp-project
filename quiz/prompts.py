"""Prompts for the LLM solvers, and reading the chosen option back out of the model's reply.

Each prompt variant is a small `Prompt` object, so variants can be compared side by side
on data/eval/dev.jsonl (see quiz/evaluate.py). Options are shown to the model as letters
A-D, the format models know from training, and the letter in the reply is mapped back
to the option id the server expects.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

LETTERS = "ABCD"

# Who the model should pretend to be, per quiz category (used by prompts with {expert})
CATEGORY_EXPERTS = {
    "high_school_science": "a great amazing all knowing science teacher with unbelievable deduction skills and knowledge of all science subjects as well as environmental science and biology",
    "university_level_knowledge": "a university professor with broad knowledge of academic subjects with unbelievable deduction skills as well as question understanding and reasoning",
    "philosophy_psychology": "an expert in philosophy and psychology including historical knowledge of the subject and modern day applications",
    "science_nature": "a scientist and naturalist with broad knowledge and deduction and transfer skills",
    "entertainment": "an expert on film, music, television and celebrities",
    "ancient_history": "a historian of ancient civilisations, history and politics",
    "general": "a well-educated person with broad knowledge of many subjects",
    "maths": "a mathematician with broad and deep knowledge of mathematics and able to solve maths problems",
    "physics": "a physicist with broad and deep knowledge of physics",
    }
DEFAULT_EXPERT = "an expert quiz player"


def format_question(question) -> str:
    """The question as the model sees it: category, question text and lettered options."""
    lines = [
        f"Category: {question.category.replace('_', ' ')}",
        f"Question: {question.text}",
        "",
    ]
    lines += [f"{LETTERS[i]}) {option['text']}" for i, option in enumerate(question.options)]
    return "\n".join(lines)


@dataclass(frozen=True)
class Prompt:
    """One prompt variant.

    system:      the system message; "{expert}" is replaced by the category's expert
    instruction: added after the options, says how to answer
    max_tokens:  reply length limit (short for letter-only answers, longer for reasoning)
    """
    name: str
    system: str
    instruction: str
    max_tokens: int

    def messages(self, question) -> list[dict]:
        expert = CATEGORY_EXPERTS.get(question.category, DEFAULT_EXPERT)
        return [
            {"role": "system", "content": self.system.format(expert=expert)},
            {"role": "user", "content": format_question(question) + "\n\n" + self.instruction},
        ]


LETTER_ONLY = "Reply with only the letter (A, B, C or D) of the correct option."

# Added to the system prompt: read slowly, understand exactly what is asked, think first
CAREFUL = (
    "Be very, very careful when reading the question and every option. "
    "Make sure you understand exactly what is being asked before you answer. "
    "Pay close attention to small words that change the meaning, such as NOT, EXCEPT, "
    "always, never, most, least, first and last, and to numbers and units. "
    "Think before you write."
)

# Baseline: plain instruction, answer with a letter
DIRECT = Prompt(
    name="direct",
    system="You answer multiple-choice quiz questions.",
    instruction=LETTER_ONLY,
    max_tokens=16,
)

# Same, but the model plays an expert of the question's category
EXPERT = Prompt(
    name="expert",
    system="You are {expert}. You answer multiple-choice quiz questions accurately. " + CAREFUL,
    instruction=LETTER_ONLY,
    max_tokens=16,
)

# Short reasoning before answering (slower: watch the 30 s deadline per question)
COT = Prompt(
    name="cot",
    system="You are {expert}. You answer multiple-choice quiz questions accurately. " + CAREFUL,
    instruction=(
        "First say in one sentence what the question is really asking. "
        "Then think step by step in at most five short sentences, ruling out wrong options. "
        'Then write the final line exactly as "Answer: <letter>".'
    ),
    max_tokens=400,
)

PROMPTS = {p.name: p for p in (DIRECT, EXPERT, COT)}


# --- reading the answer out of the reply --------------------------------------

def _strip_thinking(reply: str) -> str:
    """Drop a <think>...</think> block (reasoning models such as Qwen3)."""
    if "</think>" in reply:
        return reply.split("</think>")[-1]
    if "<think>" in reply:  # the reply was cut off while still thinking: no answer
        return ""
    return reply


def parse_answer(reply: str, options: list[dict]) -> int | None:
    """Return the option id the reply chose, or None if it is unclear.

    Tried in order:
      1. the last "Answer: B" / "the answer is (B)" in the reply
      2. a reply that is just a letter: "B", "B)", "(B)", "**B**", "B. Paris"
      3. exactly one option's text appears in the reply
    Letters must be upper case, so "the answer is a mammal" is not read as option A.
    """
    text = _strip_thinking(reply).strip()
    letters = LETTERS[: len(options)]

    found = re.findall(rf"(?i:answer)[\s:*]*(?:(?i:is)[\s:*]*)?\(?([{letters}])\b", text)
    if found:
        return options[letters.index(found[-1])]["id"]

    match = re.match(rf"^[\s(*\[]*([{letters}])(?:[\s)*\]]*$|[).:\]])", text)
    if match:
        return options[letters.index(match.group(1))]["id"]

    lowered = text.lower()
    mentioned = [o["id"] for o in options
                 if o["text"].strip() and o["text"].strip().lower() in lowered]
    if len(mentioned) == 1:
        return mentioned[0]

    return None


if __name__ == "__main__":
    """Print every prompt variant for the first dev question, to see what the model gets.

    Run from the project root:  python -m quiz.prompts
    """
    import json
    from types import SimpleNamespace

    with open("data/eval/dev.jsonl", encoding="utf-8") as f:
        row = json.loads(f.readline())
    question = SimpleNamespace(category=row["category"], text=row["text"], options=row["options"])

    for prompt in PROMPTS.values():
        print(f"===== {prompt.name} (max_tokens={prompt.max_tokens}) =====")
        for message in prompt.messages(question):
            print(f"[{message['role']}]\n{message['content']}\n")
