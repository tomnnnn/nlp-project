"""The agent solver: the LLM decides itself whether to call tools before it answers.

Goal: instead of always searching first (RAGSolver), the model gets the question plus a list
of tools (e.g. Calculator, SearchTool). In each round it either calls tools, whose results we
feed back as new messages, or writes its final answer. After `max_rounds` tool rounds it must
answer without tools.

    from quiz.agent import AgentSolver
    from quiz.tools import Calculator
    solver = AgentSolver(llm, tools=[Calculator(), search_tool])
    answer = solver.solve(question)        # AgentAnswer: option, raw_output, tool_calls, ...

How a tool call looks depends on the model's chat template. We read the two common formats:
  - Hermes / Qwen:  <tool_call>{"name": "calculator", "arguments": {"expression": "2+2"}}</tool_call>
  - bare JSON (Llama 3.1, Mistral after special tokens are stripped):
                    {"name": "calculator", "parameters": {"expression": "2+2"}}
Calls are given back to the template in the standard format (an assistant message with
"tool_calls", then one "tool" message per result), so every template can render them its own way.

solve_batch runs all questions in lock step: round 1 for every question at once, then round 2
for those still using tools, and so on. That keeps vLLM batching, which makes evaluation fast.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field

from .prompts import parse_answer
from .solver import Answer, Solver, format_question, strip_thinking

AGENT_SYSTEM_PROMPT = (
    "You are an expert quiz player who answers multiple-choice questions correctly. "
    "You can call tools. Use the calculator for any arithmetic, rather than computing in your head. "
    "Use the search tool, if you have one, when you are not sure of a fact. "
    "Do not call a tool if you already know the answer. "
    "When you are done, end your reply with the line 'Answer: <letter>'."
)
FINAL_ANSWER_REQUEST = "Stop using tools now. Reply with the line 'Answer: <letter>' for the best option."

_TOOL_CALL_TAG = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.DOTALL)


@dataclass
class ToolCall:
    name: str
    arguments: dict
    result: str = ""


@dataclass
class AgentAnswer(Answer):
    tool_calls: list[ToolCall] = field(default_factory=list)  # every call, in order, with its result
    rounds: int = 0                                           # model calls used for this question
    forced: bool = False                                      # True if it had to be told to stop using tools
    seconds: float = 0.0


# --- reading tool calls out of the model's reply -------------------------------

def _as_calls(data) -> list[dict]:
    """A parsed JSON value -> the tool calls in it (a single call or a list of calls)."""
    items = data if isinstance(data, list) else [data]
    calls = []
    for item in items:
        if not isinstance(item, dict) or "name" not in item:
            continue
        if isinstance(item.get("function"), dict):  # {"type": "function", "function": {...}}
            item = item["function"]
        args = item.get("arguments", item.get("parameters", {}))
        if isinstance(args, str):  # some models write the arguments as a JSON string
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {}
        calls.append({"name": str(item["name"]), "arguments": args if isinstance(args, dict) else {}})
    return calls


def parse_tool_calls(text: str, tool_names: set[str]) -> tuple[list[dict], str]:
    """Return (tool calls, the reply text without them). Calls to unknown tools are kept,
    so the model is told the tool does not exist instead of the call being silently ignored."""
    text = strip_thinking(text)
    calls = []
    for block in _TOOL_CALL_TAG.findall(text):
        try:
            calls += _as_calls(json.loads(block))
        except json.JSONDecodeError:
            calls.append({"name": "invalid_tool_call", "arguments": {"raw": block[:200]}})
    if calls:
        return calls, _TOOL_CALL_TAG.sub("", text).strip()

    # No tags: the whole reply may be a JSON call. Only accepted if it names one of our tools,
    # so a normal answer that happens to contain braces is not taken for a call.
    stripped = text.strip().removeprefix("<|python_tag|>").removeprefix("[TOOL_CALLS]").strip()
    if stripped[:1] in "{[":
        try:
            found = _as_calls(json.loads(stripped))
        except json.JSONDecodeError:
            found = []
        if found and all(c["name"] in tool_names for c in found):
            return found, ""
    return [], text


# --- talking to the model -------------------------------------------------------

def chat_batch_with_tools(llm, conversations: list[list[dict]], tool_schemas: list[dict] | None,
                          max_tokens: int, temperature: float = 0.0, thinking: bool = False) -> list[str]:
    """Like quiz.solver.chat_batch, but the tool definitions go into the chat template.

    tool_schemas=None renders without tools (for the final, forced answer).
    """
    if not hasattr(llm, "engine"):  # any other LLM, e.g. a fake for testing
        llm.set_tools(tool_schemas or [])
        return [llm.chat(llm.with_system_prompt(m), max_tokens=max_tokens)["content"] for m in conversations]

    from vllm import SamplingParams

    tokenizer = llm.engine.get_tokenizer()
    extra = {"tools": tool_schemas} if tool_schemas else {}
    prompts = []
    for messages in conversations:
        try:
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                   enable_thinking=thinking, **extra)
        except TypeError:  # templates without a thinking switch
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **extra)
        prompts.append(prompt)
    # skip_special_tokens=False: for some models <tool_call> is a special token and would be removed
    params = SamplingParams(temperature=temperature, max_tokens=max_tokens, skip_special_tokens=False)
    outputs = llm.engine.generate(prompts, params, use_tqdm=False)
    return [_drop_end_tokens(o.outputs[0].text) for o in outputs]


def _drop_end_tokens(text: str) -> str:
    """With special tokens kept, the reply can end in e.g. <|im_end|> or <|eot_id|>."""
    return re.sub(r"(<\|[a-z_]+\|>|</s>)+\s*$", "", text).strip()


# --- the solver ---------------------------------------------------------------

class AgentSolver(Solver):
    """The LLM answers, calling tools (calculator, search, ...) when it decides to.

    tools:       objects with .name, .schema() and __call__(**arguments) -> str, e.g.
                 quiz.tools.Calculator or quiz.rag.tool.SearchTool
    max_rounds:  most tool rounds per question; after that it must answer without tools
    time_limit:  seconds for the whole batch; once over it, every open question is told to answer
                 now (for live play, where the server gives 30 s per text question)
    """

    def __init__(self, llm, tools: list, max_rounds: int = 3, max_tokens: int = 512,
                 system_prompt: str = AGENT_SYSTEM_PROMPT, time_limit: float | None = None,
                 thinking: bool = False, max_result_chars: int = 2000):
        self.llm = llm
        self.tools = {tool.name: tool for tool in tools}
        self.max_rounds = max_rounds
        self.max_tokens = max_tokens
        self.system_prompt = system_prompt
        self.time_limit = time_limit
        self.thinking = thinking
        self.max_result_chars = max_result_chars

    def messages(self, question: dict) -> list[dict]:
        return [{"role": "system", "content": self.system_prompt},
                {"role": "user", "content": format_question(question)}]

    def run_tool(self, name: str, arguments: dict) -> str:
        """Run one tool; problems come back as text, so the model can read them and try again."""
        tool = self.tools.get(name)
        if tool is None:
            return f"Error: there is no tool '{name}'. Available tools: {', '.join(self.tools)}."
        try:
            result = str(tool(**arguments))
        except Exception as e:  # wrong arguments, or the tool itself failed
            return f"Error: {type(e).__name__}: {e}"
        if len(result) > self.max_result_chars:
            result = result[: self.max_result_chars] + " ..."
        return result

    def solve_batch(self, questions: list[dict]) -> list[AgentAnswer]:
        start = time.monotonic()
        schemas = [tool.schema() for tool in self.tools.values()]
        conversations = [self.messages(q) for q in questions]
        answers = [AgentAnswer(option=None) for _ in questions]
        open_ids = list(range(len(questions)))   # questions still waiting for a final answer
        call_counter = 0

        for round_no in range(self.max_rounds + 1):
            if not open_ids:
                break
            out_of_time = self.time_limit is not None and time.monotonic() - start > self.time_limit
            last_round = round_no == self.max_rounds or out_of_time
            if last_round:
                for i in open_ids:
                    conversations[i].append({"role": "user", "content": FINAL_ANSWER_REQUEST})
                    answers[i].forced = True

            replies = chat_batch_with_tools(self.llm, [conversations[i] for i in open_ids],
                                            None if last_round else schemas,
                                            self.max_tokens, thinking=self.thinking)
            still_open = []
            for i, reply in zip(open_ids, replies):
                answer = answers[i]
                answer.rounds += 1
                answer.raw_output += ("\n---\n" if answer.raw_output else "") + reply
                calls, text = parse_tool_calls(reply, set(self.tools)) if not last_round else ([], reply)

                if not calls:  # a final answer
                    answer.option = parse_answer(strip_thinking(reply), questions[i]["options"])
                    continue

                # Give the calls back in the standard format, followed by one "tool" message per result.
                # The ids are 9 characters, as Mistral's template requires.
                call_ids = [f"call{call_counter + n:05d}" for n in range(len(calls))]
                call_counter += len(calls)
                conversations[i].append({
                    "role": "assistant", "content": text,
                    "tool_calls": [{"id": cid, "type": "function",
                                    "function": {"name": c["name"], "arguments": c["arguments"]}}
                                   for cid, c in zip(call_ids, calls)],
                })
                for cid, call in zip(call_ids, calls):
                    result = self.run_tool(call["name"], call["arguments"])
                    answer.tool_calls.append(ToolCall(call["name"], call["arguments"], result))
                    conversations[i].append({"role": "tool", "tool_call_id": cid,
                                             "name": call["name"], "content": result})
                still_open.append(i)
            open_ids = still_open

        seconds = time.monotonic() - start
        for answer in answers:
            answer.seconds = seconds  # the batch's time: for one question, that question's time
        return answers
