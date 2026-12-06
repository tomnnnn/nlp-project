"""Tools the LLM can call while solving a question, e.g. a calculator or a search.

A tool is a callable object with a description the model can read: a name, what it does and
the arguments it takes (as a JSON schema, the format used for LLM tool calling). Calling it
returns text, which is fed back to the model. (Same shape as SearchTool in quiz/rag/tool.py.)

    calc = Calculator()
    calc("sqrt(2) * 3^2")       # -> "12.7279220614"
    calc.schema()               # -> the tool definition for the chat template
"""
from __future__ import annotations

import ast
import math
import operator

# Operators the calculator understands. Anything else in the expression is rejected.
_BINARY_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}

_FUNCTIONS = {
    "sqrt": math.sqrt, "cbrt": lambda x: math.copysign(abs(x) ** (1 / 3), x),
    "exp": math.exp, "ln": math.log, "log": math.log, "log10": math.log10, "log2": math.log2,
    "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "asin": math.asin, "acos": math.acos, "atan": math.atan,
    "degrees": math.degrees, "radians": math.radians,
    "factorial": math.factorial, "comb": math.comb, "perm": math.perm,
    "gcd": math.gcd, "lcm": math.lcm,
    "abs": abs, "round": round, "floor": math.floor, "ceil": math.ceil,
    "min": min, "max": max,
}
_CONSTANTS = {"pi": math.pi, "e": math.e}

# Limits, so a bad expression cannot hang or exhaust memory (e.g. 9**9**9 or factorial(10**6)).
_MAX_EXPONENT = 10_000
_MAX_FACTORIAL = 1_000
_MAX_RESULT_BITS = 100_000       # integer powers: about 30,000 digits at most
_MAX_LENGTH = 300


class CalculatorError(ValueError):
    """The expression is invalid or not allowed."""


def _evaluate(node: ast.AST):
    """Evaluate one node of the parsed expression, allowing only numbers, operators and _FUNCTIONS."""
    if isinstance(node, ast.Expression):
        return _evaluate(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.Name):
        if node.id in _CONSTANTS:
            return _CONSTANTS[node.id]
        raise CalculatorError(f"unknown name '{node.id}'")
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_evaluate(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        left, right = _evaluate(node.left), _evaluate(node.right)
        if isinstance(node.op, ast.Pow):
            if abs(right) > _MAX_EXPONENT:
                raise CalculatorError("exponent too large")
            if isinstance(left, int) and left.bit_length() * abs(right) > _MAX_RESULT_BITS:
                raise CalculatorError("result too large")
        return _BINARY_OPS[type(node.op)](left, right)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        name = node.func.id
        if name not in _FUNCTIONS:
            raise CalculatorError(f"unknown function '{name}'")
        args = [_evaluate(arg) for arg in node.args]
        if name == "factorial" and args and abs(args[0]) > _MAX_FACTORIAL:
            raise CalculatorError("factorial argument too large")
        return _FUNCTIONS[name](*args)
    raise CalculatorError(f"unsupported syntax: {ast.dump(node)[:60]}")


def calculate(expression: str):
    """Evaluate a maths expression and return the number. Raises CalculatorError if it is invalid.

    Accepts Python-style arithmetic plus '^' for powers (as models often write it).
    """
    expression = expression.strip().replace("^", "**").replace("×", "*").replace("÷", "/")
    if len(expression) > _MAX_LENGTH:
        raise CalculatorError("expression too long")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as e:
        raise CalculatorError(f"invalid syntax: {e.msg}") from None
    try:
        return _evaluate(tree)
    except CalculatorError:
        raise
    except (ArithmeticError, ValueError, TypeError) as e:   # e.g. division by zero, sqrt(-1), wrong args
        raise CalculatorError(str(e)) from None


def format_number(value) -> str:
    """Integers in full; floats to 12 significant digits, so 0.1 + 0.2 reads 0.3, not 0.30000000000000004."""
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e15:
        return str(int(value))
    if isinstance(value, float):
        return f"{value:.12g}"
    return str(value)


class Calculator:
    name = "calculator"
    description = ("Evaluate a maths expression exactly. Use it for any arithmetic instead of computing in your head. "
                   "Supports + - * / // % ^, parentheses, pi, e and the functions "
                   + ", ".join(_FUNCTIONS) + ". Trigonometric functions use radians. "
                   "Example: 'sqrt(144) + 2^10 / 4'.")

    @property
    def parameters(self) -> dict:
        """The arguments, as a JSON schema."""
        return {
            "type": "object",
            "properties": {"expression": {"type": "string", "description": "The expression to evaluate."}},
            "required": ["expression"],
        }

    def schema(self) -> dict:
        """The tool definition in the format chat templates and LLM APIs expect for tool calling."""
        return {"type": "function",
                "function": {"name": self.name, "description": self.description, "parameters": self.parameters}}

    def __call__(self, expression: str) -> str:
        """Evaluate and return the result as text. Errors come back as text too, so the model can retry."""
        try:
            return format_number(calculate(expression))
        except CalculatorError as e:
            return f"Error: {e}"
