"""Tools the agent can call: Wikipedia, Wikidata, and a safe calculator.

The calculator evaluates a restricted AST rather than ``eval``. ``make_tools``
exposes everything as ``dspy.Tool`` objects for ``dspy.ReAct``.
"""
from __future__ import annotations

import ast
import json
import math
import operator
import re
from decimal import Decimal, InvalidOperation

import requests

from quiz import config
from quiz.rag.retriever import WikipediaRetriever
from quiz.rag.wikipedia import Wikipedia

# --- calculator -------------------------------------------------------------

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


def _integrate_numeric(function, lower: float, upper: float) -> float:
    if not (math.isfinite(lower) and math.isfinite(upper) and lower < upper):
        raise ValueError("Use finite, increasing integration bounds.")
    step = (upper - lower) / 64
    areas = [function(lower + i * step) for i in range(65)]

    def simpson(values, spacing):
        interior = math.fsum(
            (4 if i % 2 else 2) * value for i, value in enumerate(values[1:-1], 1)
        )
        return spacing / 3 * (values[0] + interior + values[-1])

    fine = simpson(areas, step)
    medium = simpson(areas[::2], step * 2)
    coarse = simpson(areas[::4], step * 4)
    value = fine + (fine - medium) / 15
    check = medium + (medium - coarse) / 15
    if not math.isclose(value, check, rel_tol=1e-8, abs_tol=1e-10):
        raise ValueError("The integral did not converge at both resolutions.")
    return value


def _bracketed_root(function, lower: float, upper: float) -> float:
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
    """Evaluate arithmetic safely. Supports pi, e, sqrt/log/log10/trig, gcd/lcm,
    ``integrate(f, lower, upper)`` and ``root(f, lower, upper)`` with ``x``."""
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
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            name = node.func.id
            if name in {"integrate", "root"} and len(node.args) == 3 and x is None:
                expression_node, lower_node, upper_node = node.args
                lower, upper = visit(lower_node), visit(upper_node)

                def function(point):
                    return visit(expression_node, point)

                value = (
                    _integrate_numeric(function, lower, upper)
                    if name == "integrate"
                    else _bracketed_root(function, lower, upper)
                )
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
    """Read numeric choices with no unit or the same unit on every choice."""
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
        tolerance = 0.5 * 10.0 ** precision if precision < 0 else 0.0
        parsed.append((option["id"], value, tolerance, unit.strip()))
    return parsed if len({entry[3] for entry in parsed}) == 1 else []


def matching_options(value: float, options: list[tuple[int, float, float, str]]) -> list[int]:
    return [
        option_id
        for option_id, target, tolerance, _ in options
        if abs(value - target) <= tolerance
        or math.isclose(value, target, rel_tol=1e-9, abs_tol=1e-12)
    ]


def _parse_numeric_options(text: str) -> list[tuple[int, float, float, str]]:
    """Parse ``"0=1.5, 1=2, 2=pi"`` into the calculator's option tuples."""
    options = []
    for part in text.split(","):
        if "=" not in part:
            raise ValueError("Options must look like '0=1.5, 1=2'.")
        option_id, expression = part.split("=", 1)
        options.append((int(option_id.strip()), float(calculate(expression.strip())), 0.0, ""))
    return options


def equation_matches(expression: str, options: list[tuple[int, float, float, str]]):
    """Test each numeric option in an equation; ``x`` is the candidate value."""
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
            if str(error) != "math domain error":
                raise
            residuals[option_id] = None
    matches = [
        option_id
        for option_id, value in residuals.items()
        if value is not None and math.isclose(value, 0, abs_tol=1e-9)
    ]
    return matches, residuals


def signed_add_result(bits: int, left: str, right: str) -> dict:
    """Evaluate a signed addition in sign-magnitude, one's and two's complement."""
    representations = ("sign and magnitude", "one's complement", "two's complement")
    if type(bits) is not int or bits < 1:
        raise ValueError("Bit width must be a positive integer.")

    def operand(text: str, representation: str) -> int:
        text = text.strip()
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
            (~n if n < 0 and representation == "two's complement" else abs(n)).bit_length()
            for n in (a, b, total)
        ]
        result[representation] = {
            "sum": total,
            "operands_fit": max(widths[:2]) < bits,
            "sum_fits": widths[2] < bits,
        }
    return result


# --- Wikidata ---------------------------------------------------------------

FACT_FIELDS = {
    "birth_place": ("P19",),
    "birth_date": ("P569",),
    "spouse": ("P26",),
    "director": ("P57",),
    "performer": ("P175",),
    "based_on": ("P144",),
    "release_date": ("P580", "P577", "P571"),
    "creator": ("P170", "P50"),
    "location": ("P131", "P17"),
    "parent": ("P22", "P25"),
}

FACT_LABELS = {
    "P19": "place of birth", "P569": "date of birth", "P26": "spouse",
    "P57": "director", "P175": "performer", "P144": "based on", "P170": "creator",
    "P50": "author", "P580": "start time", "P577": "publication date", "P571": "inception",
    "P131": "administrative area", "P17": "country", "P22": "father", "P25": "mother",
    "P582": "end time", "P291": "place of publication", "P805": "statement is about",
    "P1480": "circumstance",
}


def _wikidata_get(params: dict) -> dict:
    response = requests.get(
        config.WIKIDATA_API,
        params={"format": "json", "formatversion": 2, **params},
        headers={"User-Agent": config.USER_AGENT},
        timeout=config.HTTP_TIMEOUT,
    )
    response.raise_for_status()
    data = response.json()
    if "error" in data:
        error = data["error"]
        raise RuntimeError(f"Wikidata: {error.get('code')}: {error.get('info')}")
    return data


def _fact_value(snak: dict):
    item = snak.get("datavalue", {})
    value = item.get("value")
    if item.get("type") == "wikibase-entityid" and isinstance(value, dict):
        return value["id"]
    if item.get("type") == "time":
        match = re.match(r"([+-])(\d+)-(\d\d)-(\d\d)T", value["time"])
        if match is None or value["precision"] < 9:
            return None
        sign, year, month, day = match.groups()
        date = str(int(year))
        if value["precision"] >= 10 and month != "00":
            date += "-" + month
        if value["precision"] >= 11 and day != "00":
            date += "-" + day
        return date + (" BCE" if sign == "-" else "")
    if item.get("type") == "monolingualtext":
        return value["text"]
    return value if isinstance(value, str) else None


def _linked_facts(qid: str, field: str) -> list[str]:
    entity = _wikidata_get({"action": "wbgetentities", "ids": qid, "props": "claims"})[
        "entities"
    ][qid]
    facts, ids = [], set()
    for prop in FACT_FIELDS[field]:
        for claim in entity.get("claims", {}).get(prop, []):
            value = _fact_value(claim["mainsnak"])
            if value is None or claim.get("rank") == "deprecated":
                continue
            qualifiers = []
            for key, snaks in claim.get("qualifiers", {}).items():
                if key in ("P580", "P582", "P291", "P805", "P1480"):
                    qualifiers.extend(
                        (FACT_LABELS[key], result)
                        for snak in snaks
                        if (result := _fact_value(snak)) is not None
                    )
            facts.append((FACT_LABELS[prop], value, qualifiers))
            ids.update(
                item
                for item in [value, *(item for _, item in qualifiers)]
                if re.fullmatch(r"Q\d+", item)
            )

    labels = {}
    items = sorted(ids)
    for start in range(0, len(items), 50):
        entities = _wikidata_get({
            "action": "wbgetentities",
            "ids": "|".join(items[start:start + 50]),
            "props": "labels|descriptions",
            "languages": "en",
        })["entities"]
        for identifier, item in entities.items():
            name = item.get("labels", {}).get("en", {}).get("value")
            description = item.get("descriptions", {}).get("en", {}).get("value")
            if name:
                labels[identifier] = f"{name} ({description})" if description else name

    return [
        f"{label}: {labels.get(value, value)}"
        + (" [" + "; ".join(f"{key}: {labels.get(item, item)}" for key, item in qualifiers) + "]"
           if qualifiers else "")
        for label, value, qualifiers in facts
    ]


def wikidata_facts(entity: str, field: str = "none") -> str:
    """Look up one factual field for a Wikipedia title or Wikidata QID.

    ``field`` is one of: birth_place, birth_date, spouse, director, performer,
    based_on, release_date, creator, location, parent, or "none".
    """
    if field not in FACT_FIELDS:
        return "Choose a field from: " + ", ".join([*FACT_FIELDS, "none"])
    if re.fullmatch(r"Q\d+", entity.strip()):
        qid, title = entity.strip(), entity.strip()
    else:
        page = Wikipedia().entity(entity)
        if page is None or not page.get("wikibase_item"):
            return f"No Wikidata entity found for {entity!r}."
        qid, title = page["wikibase_item"], page["title"]

    facts = _linked_facts(qid, field)
    if not facts:
        return f"No {field.replace('_', ' ')} facts found for {title} ({qid})."
    return f"Wikidata for {title} ({qid})\n" + "\n".join(facts)


# --- tool functions ---------------------------------------------------------

_default_retriever: WikipediaRetriever | None = None


def _retriever() -> WikipediaRetriever:
    global _default_retriever
    if _default_retriever is None:
        _default_retriever = WikipediaRetriever()
    return _default_retriever


def wikipedia_search(query: str) -> str:
    """Search English Wikipedia and return the most relevant passages."""
    try:
        context = _retriever().context(query)
    except (requests.RequestException, RuntimeError, ValueError) as error:
        return f"Wikipedia lookup failed: {error}"
    return context or f"No Wikipedia passages found for {query!r}."


def calculator(expression: str) -> str:
    """Evaluate arithmetic, functions, definite integrals and bracketed roots."""
    return calculate(expression)


def check_equation(expression: str, options: str) -> str:
    """Find which numeric options satisfy an equation.

    Use ``x`` as the candidate variable, e.g. ``x**2 - 4 = 0``, and pass options
    as ``0=1.5, 1=2, 2=2.5``.
    """
    matches, residuals = equation_matches(expression, _parse_numeric_options(options))
    return json.dumps({"matches": matches, "residuals": residuals})


def signed_add(bits: int, left: str, right: str) -> str:
    """Evaluate signed integer addition in the three common representations."""
    return json.dumps(signed_add_result(bits, left, right))


def make_tools() -> list["dspy.Tool"]:
    """Tools for ``dspy.ReAct``."""
    import dspy

    return [
        dspy.Tool(
            wikipedia_search,
            name="wikipedia",
            desc=(
                "Search English Wikipedia and return relevant passages. "
                "Use a short keyword query with the main entity and the fact needed."
            ),
        ),
        dspy.Tool(
            wikidata_facts,
            name="wikidata",
            desc=(
                "Look up one factual field for a person, place, work or group. "
                "Fields: birth_place, birth_date, spouse, director, performer, based_on, "
                "release_date, creator, location, parent."
            ),
        ),
        dspy.Tool(
            calculator,
            name="calculator",
            desc=(
                "Evaluate arithmetic safely. Supports pi, e, sqrt, log, log10, sin, cos, "
                "tan, exp, radians, degrees, abs, gcd, lcm, ** powers, "
                "integrate(expression, lower, upper) and root(expression, lower, upper) "
                "with x as the variable."
            ),
        ),
        dspy.Tool(
            check_equation,
            name="check_equation",
            desc=(
                "Test numeric answer options against an equation. Use x for the candidate "
                "and pass options as '0=1.5, 1=2, 2=2.5'."
            ),
        ),
        dspy.Tool(
            signed_add,
            name="signed_add",
            desc=(
                "Check a signed integer addition in sign-magnitude, one's complement and "
                "two's complement. Pass the bit width and decimal or 0b-prefixed operands."
            ),
        ),
    ]
