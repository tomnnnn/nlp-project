"""Deterministic calculator and formula checks from the final notebook."""
from __future__ import annotations

import ast
import math
import operator
import re
from decimal import Decimal, InvalidOperation

from quiz import config

__all__ = [
    "CALC_FUNCTIONS",
    "CALC_OPERATORS",
    "ROTATION_AXIS",
    "bit_width_match",
    "bracketed_root",
    "calculate",
    "closest_numeric_option",
    "completion_mean",
    "equation_matches",
    "formula_check_kind",
    "has_fixed_job_order",
    "integrate_numeric",
    "matching_options",
    "needs_signed_add",
    "numeric_options",
    "signed_add_result",
    "signed_representation_question",
    "stated_processing_times",
    "washer_volume",
    "weak_acid_pka",
]

CALC_FUNCTIONS = {
    name: getattr(math, name)
    for name in ("sqrt", "log", "log10", "sin", "cos", "tan", "exp", "radians", "degrees")
}
CALC_FUNCTIONS.update({"abs": abs, "ln": math.log, "gcd": math.gcd, "lcm": math.lcm})
CALC_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}


def integrate_numeric(function, lower, upper):
    if not (math.isfinite(lower) and math.isfinite(upper) and lower < upper):
        raise ValueError("Use finite, increasing integration bounds.")
    # Compare error-corrected Simpson estimates at two resolutions.
    step = (upper - lower) / 64
    areas = [function(lower + i * step) for i in range(65)]

    def simpson(values, spacing):
        interior = math.fsum(
            (4 if index % 2 else 2) * value
            for index, value in enumerate(values[1:-1], 1)
        )
        return spacing / 3 * (values[0] + interior + values[-1])

    fine = simpson(areas, step)
    medium = simpson(areas[::2], step * 2)
    coarse = simpson(areas[::4], step * 4)
    value = fine + (fine - medium) / 15
    check = medium + (medium - coarse) / 15
    if not math.isclose(value, check, rel_tol=1e-8, abs_tol=1e-10):
        raise ValueError("The integral did not converge at both resolutions.")
    return value, {"coarse_estimate": check}


def bracketed_root(function, lower, upper):
    if not lower < upper:
        raise ValueError("Use increasing root bounds.")
    left, right = function(lower), function(upper)
    if left == 0:
        return lower
    if right == 0:
        return upper
    if (left < 0) == (right < 0):
        raise ValueError("The root bounds must bracket a change of sign.")
    for _ in range(64):
        middle = lower + (upper - lower) / 2
        value = function(middle)
        if value == 0 or math.isclose(lower, upper, rel_tol=1e-12, abs_tol=1e-12):
            return middle
        if (value < 0) == (left < 0):
            lower = middle
        else:
            upper = middle
    raise ValueError("The root solver did not converge.")


def calculate(expression: str) -> str:
    """Evaluate a restricted AST. The sampled variable x is scoped to integrate and root."""
    if len(expression) > 256:
        raise ValueError("Calculator expressions are limited to 256 characters.")
    tree = ast.parse(expression, mode="eval")
    if sum(1 for _ in ast.walk(tree)) > 80:
        raise ValueError("Calculator expression is too complex.")

    def visit(node, x=None):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            value = float(node.value)
        elif isinstance(node, ast.Name) and node.id in {"pi", "e"}:
            value = getattr(math, node.id)
        elif isinstance(node, ast.Name) and node.id == "x" and x is not None:
            value = x
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = visit(node.operand, x) * (-1 if isinstance(node.op, ast.USub) else 1)
        elif isinstance(node, ast.BinOp) and type(node.op) in CALC_OPERATORS:
            left, right = visit(node.left, x), visit(node.right, x)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("Calculator exponent magnitude exceeds 100.")
            value = CALC_OPERATORS[type(node.op)](left, right)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and not node.keywords
        ):
            name = node.func.id
            if name in {"integrate", "root"} and len(node.args) == 3 and x is None:
                inner, lower_node, upper_node = node.args
                lower, upper = visit(lower_node), visit(upper_node)

                def function(point):
                    return visit(inner, point)

                if name == "integrate":
                    value, _ = integrate_numeric(function, lower, upper)
                else:
                    value = bracketed_root(function, lower, upper)
            elif name in CALC_FUNCTIONS and len(node.args) <= 2:
                args = [visit(arg, x) for arg in node.args]
                if name in {"gcd", "lcm"}:
                    if len(args) != 2 or any(not float(arg).is_integer() for arg in args):
                        raise ValueError("Use two integers for gcd or lcm.")
                    args = [int(arg) for arg in args]
                value = CALC_FUNCTIONS[name](*args)
            else:
                raise ValueError("Unsupported calculator expression.")
        else:
            raise ValueError("Unsupported calculator expression.")
        if not isinstance(value, (int, float)) or not math.isfinite(value) or abs(value) > 1e100:
            raise ValueError("Calculator result is not a finite real number within ±1e100.")
        return value

    if isinstance(tree.body, (ast.List, ast.Tuple)):
        if not tree.body.elts:
            raise ValueError("Calculator needs at least one expression.")
        return "[" + ", ".join(format(visit(item), ".12g") for item in tree.body.elts) + "]"
    return format(visit(tree.body), ".12g")


def numeric_options(question: dict) -> list[tuple[int, float, float, str]]:
    """Read numeric choices with either no units or the same unit on each choice."""
    parsed = []
    for option in question["options"]:
        text = option["text"].strip().replace("−", "-")
        text = re.sub(r"(?<=\d)\s*π", "*π", text).replace("π", "pi")
        expression, unit = text, ""
        try:
            value = float(calculate(expression))
        except (ValueError, SyntaxError, ArithmeticError, TypeError):
            expression, separator, unit = text.partition(" ")
            if not separator:
                return []
            try:
                value = float(calculate(expression))
            except (ValueError, SyntaxError, ArithmeticError, TypeError):
                return []
        try:
            precision = Decimal(expression).as_tuple().exponent
        except InvalidOperation:
            precision = 0
        tolerance = 0.5 * 10.0**precision if precision < 0 else 0.0
        parsed.append((option["id"], value, tolerance, unit.strip()))
    return parsed if len({entry[3] for entry in parsed}) == 1 else []


def matching_options(value, options) -> list[int]:
    return [
        option_id
        for option_id, target, tolerance, _ in options
        if abs(value - target) <= tolerance
        or math.isclose(value, target, rel_tol=1e-9, abs_tol=1e-12)
    ]


def closest_numeric_option(value, options, relative: float | None = None):
    relative = (
        config.CONFIG["calculator_nearest_relative"] if relative is None else relative
    )
    ranked = sorted(
        (abs(value - target), option_id, target, rounding)
        for option_id, target, rounding, _ in options
    )
    distance, option_id, target, rounding = ranked[0]
    if len(ranked) > 1 and math.isclose(distance, ranked[1][0], rel_tol=1e-12, abs_tol=1e-12):
        return None
    limit = max(2 * rounding, relative * abs(target))
    return option_id if distance <= limit else None


def equation_matches(expression: str, options):
    if not options or not re.search(r"\bx\b", expression):
        raise ValueError("The equation needs numeric choices and x as the candidate variable.")
    if "=" in expression:
        left, _, right = expression.partition("=")
        if "=" in right or not left.strip() or not right.strip():
            raise ValueError("Use one equality, or an expression that equals zero.")
        expression = f"({left}) - ({right})"
    residuals = {}
    for option_id, value, _, _ in options:
        try:
            residuals[option_id] = float(calculate(re.sub(r"\bx\b", f"({value!r})", expression)))
        except ArithmeticError:
            residuals[option_id] = None
        except ValueError as error:
            # math domain errors rule out a candidate, while bad expressions need a new call.
            if str(error) != "math domain error":
                raise
            residuals[option_id] = None
    matches = [
        option_id
        for option_id, value in residuals.items()
        if value is not None and math.isclose(value, 0, abs_tol=1e-9)
    ]
    return matches, residuals


def signed_add_result(bits, left, right):
    representations = ("sign and magnitude", "one's complement", "two's complement")
    if type(bits) is not int or bits < 1:
        raise ValueError("Bit width must be a positive integer.")

    def operand(text, representation):
        text = text.strip()
        # A leading zero in a full-width binary string can be the sign bit.
        bare_bits = len(text) == bits and re.fullmatch(r"0[01]*", text) is not None
        if text.startswith("0b") or bare_bits:
            digits = text.removeprefix("0b")
            if len(digits) != bits or not re.fullmatch(r"[01]+", digits):
                raise ValueError("Bit patterns must have exactly the stated bit width.")
            value = int(digits, 2)
            if digits[0] == "0":
                return value
            if representation == "sign and magnitude":
                return -int(digits[1:] or "0", 2)
            modulus = 1 << bits
            if representation == "one's complement":
                modulus -= 1
            return value - modulus
        if re.fullmatch(r"[+-]?\d+", text):
            return int(text)
        raise ValueError("Use signed decimal integers or bit patterns with a 0b prefix.")

    result = {}
    for representation in representations:
        a, b = operand(left, representation), operand(right, representation)
        total = a + b
        widths = [
            (~number if number < 0 and representation == "two's complement" else abs(number)).bit_length()
            for number in (a, b, total)
        ]
        result[representation] = {
            "sum": total,
            "operands_fit": max(widths[:2]) < bits,
            "sum_fits": widths[2] < bits,
        }
    return result


def needs_signed_add(question: dict) -> bool:
    text = question["text"].lower().replace("’", "'")
    return (
        bool(re.search(r"\b(?:(?:one|two)'?s complement|sign (?:and|&) magnitude)\b", text))
        and bool(re.search(r"\b(?:addition|adding|add|sum|overflow)\b", text))
        and bool(re.search(r"\b[\w]+[- ]bit\b", text))
    )


def bit_width_match(question: dict, options):
    text = question["text"].lower()
    if not re.search(r"\bhow many bits\b", text):
        return None
    digit = re.search(r"\b(?:per|each|one|a(?: single)?) (binary|octal|hexadecimal) digit\b", text)
    if not digit:
        return None
    radix = {"binary": 2, "octal": 8, "hexadecimal": 16}[digit[1]]
    width = (radix - 1).bit_length()
    matches = matching_options(width, options)
    return (matches[0], radix, width) if len(matches) == 1 else None


ROTATION_AXIS = re.compile(
    r"\brotat\w*\b.*\b(?:about|around) (?:the )?([xy])[ -]axis\b", re.IGNORECASE
)


def formula_check_kind(question: dict):
    text = question["text"].lower()
    simultaneous = (
        re.search(r"\bat (?:time )?0\b.*\bavailable\b", text)
        or re.search(r"\ball\b.*\bavailable at the same time\b", text)
    )
    if (
        simultaneous
        and re.search(r"\bsingle (?:processor|machine)\b", text)
        and re.search(r"\b(?:minimum|minimize)\b.*\b(?:average|mean) completion time\b", text)
    ):
        return "completion_mean"
    if (
        "weak" in text
        and "monoprotic" in text
        and "water" in text
        and re.search(r"\bph\b", text)
        and re.search(r"\b(?:what is|calculate|determine|find)\b[^?.]*\bpka\b", text)
    ):
        return "weak_acid_pka"
    if "volume" in text and ROTATION_AXIS.search(text):
        return "washer_volume"
    return None


def stated_processing_times(text: str):
    number = r"(?:\d+(?:\.\d+)?|\.\d+)"
    series = rf"{number}(?:\s*(?:,\s*(?:and\s+)?|\band\s+){number})+"
    match = re.search(
        rf"\b(?:service|processing) times\s*(?:of\b|are\b|:)\s*({series})"
        r"(?=\s*(?:time units?\b|seconds?\b|minutes?\b|hours?\b|[.;?]|$))",
        text,
        re.IGNORECASE,
    )
    return [float(number_value) for number_value in re.findall(number, match[1])] if match else None


def completion_mean(durations):
    if not durations or any(not math.isfinite(value) or value <= 0 for value in durations):
        raise ValueError("Processing durations must be positive and finite.")
    elapsed, completion_times = 0, []
    for duration in sorted(durations):
        elapsed += duration
        completion_times.append(elapsed)
    return math.fsum(completion_times) / len(completion_times), {
        "completion_times": completion_times
    }


def weak_acid_pka(ph, concentration):
    if not math.isfinite(ph) or not math.isfinite(concentration):
        raise ValueError("Use a finite pH and concentration.")
    hydrogen = 10 ** (-ph)
    remaining_acid = concentration - hydrogen
    if not 0 < hydrogen < concentration:
        raise ValueError("The inferred dissociation must be below the initial acid concentration.")
    # Ka = [H+]^2 / [HA] for a weak monoprotic acid dissolved in water.
    return 2 * ph + math.log10(remaining_acid), {
        "hydrogen_molar": hydrogen,
        "acid_molar": remaining_acid,
    }


def washer_volume(lower, upper, outer, inner):
    outer, inner = outer.replace("^", "**"), inner.replace("^", "**")

    def annulus_at(t):
        outside = float(calculate(re.sub(r"\bt\b", f"({t!r})", outer)))
        inside = float(calculate(re.sub(r"\bt\b", f"({t!r})", inner)))
        if not 0 <= inside <= outside:
            raise ValueError("Washer radii must be nonnegative and ordered.")
        return math.pi * (outside**2 - inside**2)

    return integrate_numeric(annulus_at, lower, upper)


def has_fixed_job_order(question: dict) -> bool:
    text = question["text"].lower()
    return bool(
        re.search(
            r"\b(?:fixed|prescribed|given|specified|listed) (?:job )?order\b"
            r"|\bin (?:exactly )?(?:that|the same) order\b"
            r"|\bin the order (?:given|shown|listed)\b",
            text,
        )
    )


def signed_representation_question(question: dict) -> bool:
    text = question["text"].lower()
    broad_match = (
        re.search(r"\bsigned representations?\b", text)
        and re.search(r"\b(?:add|added|adding|addition|sum|overflow)\b", text)
        and re.search(r"\b\w+[- ]bit\b", text)
    )
    return needs_signed_add(question) or bool(broad_match)
