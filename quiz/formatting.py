"""Question formatting helpers shared by prompts and retrieval."""
from __future__ import annotations

__all__ = ["final_context", "messages", "object_schema", "question_text"]


def question_text(question: dict) -> str:
    """Render a question and its options as ``id: text`` lines."""
    return question["text"] + "\n\n" + "\n".join(
        f"{option['id']}: {option['text']}" for option in question["options"]
    )


def messages(policy: str, question: dict, extra: str = "", evidence_first: bool = False):
    """Build the two chat messages used throughout the notebook."""
    if evidence_first:
        content = "Evidence:\n" + extra + "\n\nQuestion and options:\n" + question_text(question)
    else:
        content = question_text(question) + ("\n\n" + extra if extra else "")
    return [
        {"role": "system", "content": policy},
        {"role": "user", "content": content},
    ]


def object_schema(properties: dict) -> dict:
    """A closed JSON object schema for constrained decoding."""
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def final_context(payload: dict) -> str:
    """Format accumulated search results, facts and calculator output as evidence."""
    observations = list(payload.get("previous_results", []))
    if "passages" in payload:
        observations.append(
            {
                "passages": payload["passages"],
                "assessment": payload.get("support", {}),
            }
        )
    blocks = []
    for observation in observations:
        assessment = observation.get("assessment", {})
        if assessment.get("quote_verified"):
            blocks.append(
                "Selected quote [" + assessment["source_id"] + "]: " + assessment["quote"]
            )
        passages = sorted(
            observation.get("passages", []),
            key=lambda passage: passage["id"] != assessment.get("source_id"),
        )
        for passage in passages:
            blocks.append(
                f"[{passage['id']}] {passage['title']} / {passage['section']}\n"
                f"{passage['text']}"
            )
    blocks.extend(payload.get("facts", []))
    if "calculator" in payload:
        calculator = payload["calculator"]
        blocks.append(f"Calculator: {calculator['expression']} = {calculator['value']}")
    return "\n\n".join(blocks)
