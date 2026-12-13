"""Deterministic tools used by the tool-using solvers.

Ported from the final notebook: a restricted-AST calculator (including
integration and root finding), signed-integer representation checks, numeric
option matching, and the formula checks for average completion time, weak-acid
pKa and washer volume.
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
from quiz.rag.offline import format_chunks, get_offline_retriever
from quiz.rag.retriever import WikipediaRetriever
from quiz.rag.wikipedia import Wikipedia
from .client.models import Question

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


# --- calculator --------------------------------------------------------------

def integrate_numeric(function, lower, upper):
    if not (math.isfinite(lower) and math.isfinite(upper) and lower < upper):
        raise ValueError("Use finite, increasing integration bounds.")
    # Compare error-corrected Simpson estimates at two resolutions.
    step = (upper - lower) / 64
    areas = [function(lower + i * step) for i in range(65)]

    def simpson(values, spacing):
        interior = math.fsum((4 if i % 2 else 2) * value for i, value in enumerate(values[1:-1], 1))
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
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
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


# --- numeric options ---------------------------------------------------------

def numeric_options(question: Question) -> list[tuple[int, float, float, str]]:
    """Read numeric choices with either no units or the same unit on each choice."""
    parsed = []
    for option in question.options:
        text = (option.text or "").strip().replace("−", "-")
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
        parsed.append((option.id, value, tolerance, unit.strip()))
    return parsed if len({entry[3] for entry in parsed}) == 1 else []


def matching_options(value, options) -> list[int]:
    return [
        option_id
        for option_id, target, tolerance, _ in options
        if abs(value - target) <= tolerance
        or math.isclose(value, target, rel_tol=1e-9, abs_tol=1e-12)
    ]


def closest_numeric_option(value, options, relative: float = 0.02):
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


# --- signed representations --------------------------------------------------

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
            (~n if n < 0 and representation == "two's complement" else abs(n)).bit_length()
            for n in (a, b, total)
        ]
        result[representation] = {
            "sum": total,
            "operands_fit": max(widths[:2]) < bits,
            "sum_fits": widths[2] < bits,
        }
    return result


def needs_signed_add(question: Question) -> bool:
    text = (question.text or "").lower().replace("’", "'")
    return (
        bool(re.search(r"\b(?:(?:one|two)'?s complement|sign (?:and|&) magnitude)\b", text))
        and bool(re.search(r"\b(?:addition|adding|add|sum|overflow)\b", text))
        and bool(re.search(r"\b[\w]+[- ]bit\b", text))
    )


def bit_width_match(question: Question, options):
    text = (question.text or "").lower()
    if not re.search(r"\bhow many bits\b", text):
        return None
    digit = re.search(r"\b(?:per|each|one|a(?: single)?) (binary|octal|hexadecimal) digit\b", text)
    if not digit:
        return None
    radix = {"binary": 2, "octal": 8, "hexadecimal": 16}[digit[1]]
    width = (radix - 1).bit_length()
    matches = matching_options(width, options)
    return (matches[0], radix, width) if len(matches) == 1 else None


# --- formula checks ----------------------------------------------------------

ROTATION_AXIS = re.compile(
    r"\brotat\w*\b.*\b(?:about|around) (?:the )?([xy])[ -]axis\b", re.IGNORECASE
)


def formula_check_kind(question: Question):
    text = (question.text or "").lower()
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
    return [float(n) for n in re.findall(number, match[1])] if match else None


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
        return math.pi * (outside ** 2 - inside ** 2)

    return integrate_numeric(annulus_at, lower, upper)


def apply_formula_check(kind: str, question: Question, plan: dict):
    if kind == "completion_mean":
        value, details = completion_mean(plan["durations"])
    elif kind == "weak_acid_pka":
        value, details = weak_acid_pka(plan["ph"], float(calculate(plan["concentration"])))
    else:
        value, details = washer_volume(plan["lower"], plan["upper"], plan["outer"], plan["inner"])
    if not math.isfinite(value):
        raise ValueError("The formula check needs a finite result.")
    matches = matching_options(value, numeric_options(question))
    return (matches[0] if len(matches) == 1 else None), {
        "value": value,
        "matches": matches,
        "details": details,
    }


def has_fixed_job_order(question: Question) -> bool:
    text = (question.text or "").lower()
    return bool(
        re.search(
            r"\b(?:fixed|prescribed|given|specified|listed) (?:job )?order\b"
            r"|\bin (?:exactly )?(?:that|the same) order\b"
            r"|\bin the order (?:given|shown|listed)\b",
            text,
        )
    )


def signed_representation_question(question: Question) -> bool:
    text = (question.text or "").lower()
    broad_match = (
        re.search(r"\bsigned representations?\b", text)
        and re.search(r"\b(?:add|added|adding|addition|sum|overflow)\b", text)
        and re.search(r"\b\w+[- ]bit\b", text)
    )
    return needs_signed_add(question) or bool(broad_match)


CALCULATION_WORDS = re.compile(
    r"\b(?:calculate|compute|evaluate|estimate|simplify|solve|convert|"
    r"how many|how much|total|sum|product|difference|quotient|average|mean|median|"
    r"percent|percentage|ratio|rate|probability|area|volume|perimeter|circumference|"
    r"integral|integrate|derivative|equation|root|square root|logarithm|"
    r"minimum|maximum|interest|profit|discount)\b",
    re.IGNORECASE,
)


def looks_calculational(question: Question) -> bool:
    """Whether the notebook would route this question to a calculator tool."""
    text = question.text or ""
    if signed_representation_question(question) or formula_check_kind(question):
        return True
    if not numeric_options(question):
        return False
    math_symbols = bool(re.search(r"[=+*/^]|\b(?:sqrt|log|sin|cos|tan|pi)\b|π", text, re.IGNORECASE))
    return bool(CALCULATION_WORDS.search(text) or math_symbols)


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


def _wikipedia_search(query: str, retriever: WikipediaRetriever | None = None) -> str:
    try:
        context = (retriever or _retriever()).context(query)
    except (requests.RequestException, RuntimeError, ValueError) as error:
        return f"Wikipedia lookup failed: {error}"
    return context or f"No Wikipedia passages found for {query!r}."


def wikipedia_search(query: str) -> str:
    """Search English Wikipedia and return the most relevant passages."""
    return _wikipedia_search(query)


def _wikipedia_tool(retriever: WikipediaRetriever | None):
    def search(query: str) -> str:
        """Search English Wikipedia online and return relevant passages."""
        return _wikipedia_search(query, retriever)

    return search


def _parse_numeric_options(text: str) -> list[tuple[int, float, float, str]]:
    """Parse ``"0=1.5, 1=2, 2=pi"`` into the calculator's option tuples."""
    options = []
    for part in text.split(","):
        if "=" not in part:
            raise ValueError("Options must look like '0=1.5, 1=2'.")
        option_id, expression = part.split("=", 1)
        options.append((int(option_id.strip()), float(calculate(expression.strip())), 0.0, ""))
    return options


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


def _offline_search(
    query: str,
    retriever=None,
    *,
    passages: int | None = None,
    max_chars: int | None = None,
) -> str:
    passages = config.OFFLINE_PASSAGES if passages is None else passages
    max_chars = config.OFFLINE_MAX_CHARS if max_chars is None else max_chars
    try:
        results = (retriever or get_offline_retriever()).search(query, k=passages)
    except Exception as error:  # a missing index must not lose a live question
        return f"Offline RAG lookup failed: {error}"
    return (
        format_chunks(results, max_chars)
        or f"No offline passages found for {query!r}."
    )


def offline_rag_search(query: str) -> str:
    """Search the local Simple English Wikipedia index for relevant passages."""
    return _offline_search(query)


def _offline_tool(retriever, passages: int | None, max_chars: int | None):
    def search(query: str) -> str:
        """Search the local Simple English Wikipedia index for relevant passages."""
        return _offline_search(
            query, retriever, passages=passages, max_chars=max_chars
        )

    return search


TOOL_NAMES = (
    "wikipedia",
    "wikidata",
    "calculator",
    "check_equation",
    "signed_add",
    "offline_rag",
)

TOOL_DESCRIPTIONS = {
    "wikipedia": (
        "Search English Wikipedia online and return relevant passages. "
        "Use a short keyword query with the main entity and the fact needed."
    ),
    "wikidata": (
        "Look up one factual field for a person, place, work or group. "
        "Fields: birth_place, birth_date, spouse, director, performer, based_on, "
        "release_date, creator, location, parent."
    ),
    "calculator": (
        "Evaluate arithmetic safely. Supports pi, e, sqrt, log, log10, sin, cos, "
        "tan, exp, radians, degrees, abs, gcd, lcm, ** powers, "
        "integrate(expression, lower, upper) and root(expression, lower, upper) "
        "with x as the variable."
    ),
    "check_equation": (
        "Test numeric answer options against an equation. Use x for the candidate "
        "and pass options as '0=1.5, 1=2, 2=2.5'."
    ),
    "signed_add": (
        "Check a signed integer addition in sign-magnitude, one's complement and "
        "two's complement. Pass the bit width and decimal or 0b-prefixed operands."
    ),
    "offline_rag": (
        "Search the local Simple English Wikipedia index. This works without the "
        "internet; use short keyword queries with names and key terms."
    ),
}


def make_tools(
    names: list[str] | tuple[str, ...] | None = None,
    *,
    wiki_retriever: WikipediaRetriever | None = None,
    offline_retriever=None,
    offline_passages: int | None = None,
    offline_max_chars: int | None = None,
) -> list["dspy.Tool"]:
    """Create the requested tools for ``dspy.ReAct``.

    ``names`` selects tool subsets for experiments, e.g. ``["offline_rag"]`` or
    ``["wikipedia", "wikidata"]``. The default is every tool in ``TOOL_NAMES``.
    Explicit retrievers and passage limits override the ``QUIZ_*`` defaults.
    """
    import dspy

    selected = list(TOOL_NAMES if names is None else names)
    unknown = sorted(set(selected) - set(TOOL_NAMES))
    if unknown:
        raise ValueError(
            f"Unknown tool(s): {', '.join(unknown)}; choose from {', '.join(TOOL_NAMES)}"
        )

    implementations = {
        "wikidata": wikidata_facts,
        "calculator": calculator,
        "check_equation": check_equation,
        "signed_add": signed_add,
    }
    tools = []
    for name in selected:
        if name == "offline_rag":
            function = _offline_tool(
                offline_retriever, offline_passages, offline_max_chars
            )
        elif name == "wikipedia":
            function = _wikipedia_tool(wiki_retriever)
        else:
            function = implementations[name]
        tools.append(dspy.Tool(function, name=name, desc=TOOL_DESCRIPTIONS[name]))
    return tools
