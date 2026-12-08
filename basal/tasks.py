"""Task types (experimental, 2.1): classify, verify, compress, extract.

A task question is expanded into the decision types (choice, noul, multi) over the request's state, so it shares the
state (SOAM) with the request's other questions and uses their calibration; its answer is assembled from theirs. Text
fields of `extract` are two decisions: which line of the state holds the value, then which of that line's candidate
spans is the value (second_round), so a value is always exact source text, with its character offsets.

  classify  {"labels": {key: rubric} | [keys], "multi_label": false, "none": false, "max_error": [0.01, 0.05]}
  verify    {"claims": {key: claim} | [claims], "binary": false}
  compress  {"instructions": "<query>", "unit": "sentence" | "line" | "paragraph", "keep_ratio": 0.4 | "threshold": 0.5}
  extract   {"schema": <JSON schema: object properties, enum / oneOf const, boolean, string, number, integer, arrays of enum,
             arrays of strings / numbers / objects (line items, 3.0)>, "max_error": [0.01, 0.05]}

A list field (an array of strings, numbers or objects: the lines of an invoice or an order) is one yes / no per line
of the state (is this line one item of the list?), then, for each line taken as an item, the decisions of its fields
over that line (second_round): the span of a text or number field among the line's candidate spans, the value of an
enum or boolean field. Every item is one line of the document; at most `maxItems` items (default MAX_ITEMS).

`automated` (classify, each verify claim, each extract field) needs a threshold certified for the task in the
calibration file ("task_thresholds"); basal-calibrate fits them on labelled task questions.
"""
import json
import math
import re
import unicodedata
from collections import Counter
from decimal import Decimal, InvalidOperation

from .prompt import lang_of, reads_request
from .request import json_key
from .sets import _is_scalar_key, _key_id
from .sets import validate as validate_set

TASKS = ("classify", "verify", "compress", "extract")
SEP = "::"  # expanded question names: <task question>::<part>
RISKS = (0.01, 0.05)
MAX_UNITS = 600

W = {
    "pl": dict(
        classify="Która kategoria najlepiej opisuje ten tekst?", none="Żadna z powyższych kategorii",
        classify_multi="Które kategorie opisują ten tekst?",
        verify="Twierdzenie: {claim}\nCo źródło mówi o tym twierdzeniu?", supported="Źródło to potwierdza",
        contradicted="Źródło temu przeczy", not_stated="Źródło tego nie mówi",
        verify_binary="Twierdzenie: {claim}\nCzy źródło potwierdza to twierdzenie?",
        compress="Fragment: „{unit}”\nCzy ten fragment zawiera informację potrzebną do odpowiedzi na pytanie: {q}",
        compress_generic="Fragment: „{unit}”\nCzy ten fragment zawiera ważną informację z dokumentu?",
        line="W której linii dokumentu jest wartość pola: {field}?", enum="Jaka jest wartość pola: {field}?",
        span="Linia: „{line}”\nKtóry fragment tej linii to dokładnie wartość pola: {field}?",
        enum_multi="Które wartości ma pole: {field}?", missing="Nie podano w dokumencie", yes="Tak", no="Nie",
        item="Linia: „{line}”\nCzy ta linia to jedna pozycja listy: {field}?",
        item_value="Linia: „{line}”\nJaka jest wartość pola: {field}?",
),
    "en": dict(
        classify="Which label best describes this text?", none="None of the labels above",
        classify_multi="Which labels describe this text?",
        verify="Claim: {claim}\nWhat does the source say about this claim?", supported="The source supports it",
        contradicted="The source contradicts it", not_stated="The source does not say",
        verify_binary="Claim: {claim}\nDoes the source support this claim?",
        compress="Passage: \"{unit}\"\nDoes this passage hold information needed to answer this question: {q}",
        compress_generic="Passage: \"{unit}\"\nDoes this passage hold important information of the document?",
        line="Which line of the document gives the value of the field: {field}?",
        enum="What is the value of the field: {field}?",
        span="Line: \"{line}\"\nWhich part of this line is exactly the value of the field: {field}?",
        enum_multi="Which values does the field have: {field}?", missing="Not stated in the document", yes="Yes",
        no="No", item="Line: \"{line}\"\nIs this line one item of the list: {field}?",
        item_value="Line: \"{line}\"\nWhat is the value of the field: {field}?"),
}


def is_task(q):
    return isinstance(q, dict) and q.get("type") in TASKS


def _risks(q, name="?"):
    """A task question's max_error (a number or a list of them, default RISKS) -> the list; each must be a number
    between 0 and 1, as a decision question's (5 or -1 was taken, and certified nothing)."""
    r = q.get("max_error", list(RISKS))
    out = []
    for x in (r if isinstance(r, list) else [r]):
        try:
            v = None if isinstance(x, bool) else float(x)
        except (TypeError, ValueError, OverflowError):
            v = None
        if v is None or not 0 < v < 1:
            shown = json.dumps(r)
            raise ValueError(f"question {name!r}: max_error must be a number between 0 and 1 (or a list of them), "
                             f"got {shown if len(shown) <= 80 else shown[:77] + '...'}")
        out.append(v)
    return out


def _real(q, k, default, name):
    """A compress setting that is a number (a numeric string read by float(), as before) -> the float; true (read as 1)
    and "NaN" (no unit reached the threshold) were taken."""
    x = q.get(k, default)
    try:
        v = None if isinstance(x, bool) else float(x)
    except (TypeError, ValueError, OverflowError):
        v = None
    if v is None or not math.isfinite(v):
        raise ValueError(f"question {name!r}: {k} must be a number, not {json.dumps(x)}")
    return v


def _norm_key(k):
    """Canonical JSON-text form for scalar label keys, leaving invalid/non-finite objects unchanged for validation."""
    if isinstance(k, str):
        return k
    if k is None or isinstance(k, bool) or (isinstance(k, (int, float)) and math.isfinite(k)):
        return json_key(k)
    return k


def _parse_labels(spec, name):
    """{key: rubric}, [keys] or [{"name": key, "rubric": ...}] -> ({json_key: rubric or None}, {_key_id(raw_key)})."""
    if isinstance(spec, list) and spec and all(isinstance(x, dict) and "name" in x for x in spec):
        pairs = [(x["name"], x.get("rubric") or x.get("description")) for x in spec]
    elif isinstance(spec, list) and spec:
        pairs = [(k, None) for k in spec]
    elif isinstance(spec, dict) and spec:
        pairs = list(spec.items())
    else:
        raise ValueError(f"question {name!r}: labels must be a non-empty object {{key: rubric}} or a list of keys")
    out, key_ids = {}, set()
    for raw_k, v in pairs:
        if not _is_scalar_key(raw_k):
            raise ValueError(f"question {name!r}: criteria keys must be strings, booleans, null, or finite numbers, "
                             f"got {raw_k!r}")
        s = json_key(raw_k)
        if s in out:
            raise ValueError(f"question {name!r}: duplicate label {s!r}")
        out[s] = v
        key_ids.add(_key_id(raw_k))
    return out, key_ids


def _labels(spec, name):
    """{key: rubric}, [keys] or [{"name": key, "rubric": ...}] (the ScaleDown-style list) -> {key: rubric or None}."""
    return _parse_labels(spec, name)[0]


# --- compress units -------------------------------------------------------------------------------------------------

ABBREV = {"np", "itd", "itp", "tzw", "ul", "nr", "sp", "o.o", "tj", "ok", "godz", "pkt", "art", "ust", "zł", "e.g",
          "i.e", "etc", "mr", "mrs", "dr", "prof", "inc", "ltd", "co", "no", "vs", "st", "jr", "fig", "al"}
# A match starts where a run of sentence punctuation starts. Tried inside a run, it rescanned the rest of the run
# from every position (quadratic in a long run), and it never matches there when it does not at the run's start.
SENT_END = re.compile(r"(?<![.!?…])[.!?…]+[\"”»)\]]*\s+(?=[\"„«(\[]?[A-ZĄĆĘŁŃÓŚŹŻ0-9])")
WORD_BEFORE = re.compile(r"[.!?…]*(\w[\w.]*)")  # matched on the reversed text before a sentence end


def units(text, unit="sentence"):
    """The text's units as (start, end) character spans, whitespace trimmed: lines, paragraphs (blank-line separated) or
    sentences (sentence ends, blank lines and line breaks before a capital, digit or bullet; common abbreviations and
    single letters do not end a sentence)."""
    if unit not in ("sentence", "line", "paragraph"):
        raise ValueError('unit must be "sentence", "line" or "paragraph"')
    if unit == "line":
        cuts = [m.end() for m in re.finditer(r"\n", text)]
    elif unit == "paragraph":
        cuts = [m.end() for m in re.finditer(r"\n[ \t]*\n", text)]
    else:
        cuts, prev = [], 0
        for m in SENT_END.finditer(text):
            # The word before the sentence end: the window starts after the previous match (no word spans its
            # whitespace) and is read backwards from the end, so every character is scanned once (O(n) per document).
            word = WORD_BEFORE.match(text[prev:m.start() + 1][::-1])
            prev = m.end()
            w = word.group(1)[::-1].lower() if word else ""
            if m.group(0)[0] == "." and (w in ABBREV or len(w) == 1 and w.isalpha()):
                continue
            cuts.append(m.end())
        cuts += [m.end() for m in re.finditer(r"\n[ \t]*\n|\n(?=[ \t]*[A-ZĄĆĘŁŃÓŚŹŻ0-9•\-*–])", text)]
    out, s = [], 0
    for c in sorted(set(cuts)) + [len(text)]:
        a, b = s, c
        while a < b and text[a].isspace():
            a += 1
        while b > a and text[b - 1].isspace():
            b -= 1
        if b > a:
            out.append((a, b))
        s = c
    return out


def join_units(text, spans):
    """Kept units in source order; neighbours in the source keep their separator, gaps become a line break or space."""
    parts, prev = [], None
    for k, (a, b) in spans:
        if prev is not None:
            pk, pb = prev
            parts.append(text[pb:a] if k == pk + 1 else ("\n" if "\n" in text[pb:a] else " "))
        parts.append(text[a:b])
        prev = (k, b)
    return "".join(parts)


# --- extract schema -------------------------------------------------------------------------------------------------

def _type(s):
    t = s.get("type")
    if isinstance(t, list):
        t = next((x for x in t if x != "null"), None)
    return t


def _is_null_alt(a):
    return isinstance(a, dict) and a.get("type") == "null" and "const" not in a and "enum" not in a


def _consts(s):
    for key in ("oneOf", "anyOf"):
        alts = s.get(key)
        if isinstance(alts, list) and alts and all(
                isinstance(a, dict) and ("const" in a or _is_null_alt(a)) for a in alts):
            return [(a["const"], a.get("description") or a.get("title"))
                    for a in alts if "const" in a and a["const"] is not None]
    if "enum" in s:  # ([] when it has no value: _leaves refuses it)
        return [(v, None) for v in s["enum"] if v is not None] if isinstance(s["enum"], list) else []
    return None


MISSING = "__missing__"  # the option key of "not stated" (enum values never take it: enum_keys)


def leaves(schema):
    """A JSON schema -> [(path, kind, spec)]: kind is enum, enum_list, boolean, string, number or integer; path is the
    property names joined by "." (the key of the answer's fields). Two fields with the same path (a property named
    "a.b" next to an object "a" with a property "b") are refused: field_keys() gives each path its property names."""
    out, seen = [], set()  # (seen: linear in the fields; a set built per field made 32,000 of them take 25 s)
    for path, keys, kind, spec in _leaves(schema):
        if path in seen:
            raise ValueError(f"extract: two fields have the path {path!r} (a property name with a dot and a nested "
                             "object): rename one")
        seen.add(path)
        out.append((path, kind, spec))
    return out


def field_keys(schema):
    """{path: the property names from the root} of every field of leaves(schema). A scalar schema is one field at the
    root, under the name "" (its data {"": value}, as when paths were split at their dots)."""
    leaves(schema)  # the same checks
    return {path: keys or ("",) for path, keys, _, _ in _leaves(schema)}


def _leaves(schema, keys=()):
    path = ".".join(keys)
    if not isinstance(schema, dict):
        raise ValueError(f"extract: schema at {path or 'root'!r} must be an object")
    t = _type(schema)
    if t == "object" or "properties" in schema:
        props = schema.get("properties")
        if props is not None and not isinstance(props, dict):
            raise ValueError(f"extract: object {path or 'root'!r}: properties must be an object")
        if not props:
            raise ValueError(f"extract: object {path or 'root'!r} has no properties")
        for k, sub in props.items():
            yield from _leaves(sub, keys + (str(k),))
        return
    for sub in (schema, schema.get("items") if t == "array" else None):
        if isinstance(sub, dict) and _consts(sub) == []:  # (enum [] or [null] was read as a free-text field)
            raise ValueError(f"extract: field {path!r}: its enum must be a non-empty list of values")
    if _consts(schema):
        enum_keys([v for v, _ in _consts(schema)], path)
        yield path, keys, "enum", schema
    elif t == "boolean":
        yield path, keys, "boolean", schema
    elif t == "array":
        _parse_max_items(schema, path)
        raw_items = schema.get("items")
        if raw_items is not None and not isinstance(raw_items, dict):
            raise ValueError(f"extract: field {path!r}: an array's items must be one schema (an object)")
        items = {} if raw_items is None else raw_items
        if _consts(items):
            enum_keys([v for v, _ in _consts(items)], path)
            yield path, keys, "enum_list", schema
        else:
            item_fields(schema, path)  # (the items' own checks)
            yield path, keys, "list", schema
    elif t in ("string", "number", "integer", None):
        yield path, keys, t or "string", schema
    else:
        raise ValueError(f"extract: field {path!r}: type {t!r} is not supported")


MAX_ITEMS = 50  # items of a list field without maxItems (each line taken as an item costs a decision per item field)
TEXT_KINDS = ("string", "number", "integer")


def _parse_max_items(spec, path=""):
    """Validate an array schema's optional maxItems: a non-negative integer, or None when omitted / null."""
    n = spec.get("maxItems")
    if n is None:
        return None
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise ValueError(f"extract: field {path!r}: maxItems must be a non-negative integer, got {n!r}")
    return n


def max_items(spec, path=""):
    """The most items of a list field: its schema's maxItems (a whole number >= 0), else MAX_ITEMS."""
    n = _parse_max_items(spec, path)
    return MAX_ITEMS if n is None else n


def item_fields(spec, path=""):
    """The fields of one item of a list field -> [(path in the item, kind, spec)]: an object's fields (enum, boolean,
    string, number, integer; nested objects), or [("", kind, items)] for items that are one value. Arrays inside an
    item are refused."""
    raw_items = spec.get("items")
    if raw_items is not None and not isinstance(raw_items, dict):
        raise ValueError(f"extract: field {path!r}: an array's items must be one schema (an object)")
    items = {} if raw_items is None else raw_items
    obj = _type(items) == "object" or "properties" in items
    if obj and not items.get("properties"):
        raise ValueError(f"extract: field {path!r}: its items are objects without properties")
    if obj and isinstance(items["properties"], dict) and "" in items["properties"]:  # (its path "" is the one of items that are one value: read as those)
        raise ValueError(f"extract: field {path!r}: its items have a property named \"\": rename it")
    try:
        fields = list(leaves(items))
    except ValueError as e:
        raise ValueError(f"extract: field {path!r}: its items: {str(e).removeprefix('extract: ')}") from None
    for p, kind, _ in fields:
        if kind in ("list", "enum_list"):
            raise ValueError(f"extract: field {path!r}: an array inside its items ({p!r}) is not supported")
    if len(fields) == 1 and fields[0][:2] == ("", "boolean"):
        raise ValueError(f"extract: field {path!r}: an array of booleans is not supported (ask a boolean field per "
                         "case, or an array of enum values)")
    return fields


MAX_CODES = 254  # option codes left for candidates (one is "not stated")
TRIM = " \t,;:()[]{}\"'„”«»|*"


def _shown(t, limit=400):
    t = " ".join(t.split())
    return t if len(t) <= limit else t[:limit] + " …"


def line_regions(text, cap=None):
    """The text's non-empty lines as (start, end); more than `cap` lines are grouped into consecutive blocks."""
    cap = cap or MAX_CODES
    lines = units(text, "line")
    if len(lines) <= cap:
        return lines
    k = -(-len(lines) // cap)
    return [(lines[i][0], lines[min(i + k, len(lines)) - 1][1]) for i in range(0, len(lines), k)]


def _trim(text, a, b):
    while a < b and text[a] in TRIM:
        a += 1
    while b > a and text[b - 1] in TRIM:
        b -= 1
    return a, b


def span_candidates(text, a, b, cap=None, *, with_status=False):
    """Candidate values inside text[a:b] as (start, end): the parts between separators (, ; | tab, and after a colon),
    then runs of up to L words (L as large as the cap allows, at most 8), each trimmed of punctuation, deduplicated."""
    cap = cap or MAX_CODES
    out, seen, capped = [], set(), False

    def add(s, e):
        nonlocal capped
        if capped:
            return
        s, e = _trim(text, s, e)
        if e > s and text[s:e] not in seen and any(ch.isalnum() for ch in text[s:e]):
            if len(out) >= cap:
                capped = True
                return
            seen.add(text[s:e])
            out.append((s, e))
    for m in re.finditer(r"[^,;|\t\n]+", text[a:b]):
        s, e = a + m.start(), a + m.end()
        add(s, e)
        c = text.find(":", s, e)
        if c >= 0:
            add(c + 1, e)
    words = [(a + m.start(), a + m.end()) for m in re.finditer(r"\S+", text[a:b])]
    L = max(1, min(8, cap // max(1, len(words))))
    for i in range(len(words)):
        for j in range(i, min(len(words), i + L)):
            add(words[i][0], words[j][1])
    return (out, capped) if with_status else out


def second_round(out, body, plans, max_options=255):
    """Extract's text fields after the line decisions -> the request of span decisions (one choice per field over
    the candidates of its chosen line), and of the decisions of each list field's items (item_questions), or None.
    The candidates and the items are kept in the plans for finish()."""
    state = body.get("state") if isinstance(body.get("state"), str) else ""
    qs = {}
    for name, p in plans.items():
        if p["type"] != "extract":
            continue
        w = W[p["lang"]]
        p["cands"] = {}
        for path, kind, spec in p["fields"]:
            if kind == "list":
                x = p["lists"][path]
                x["chosen"], x["p"], x["dropped"] = list_items(out["answers"].__getitem__, name, p, path)
                qs.update(item_questions(name, p, path, state, w, max_options))
                continue
            if kind not in ("string", "number", "integer"):
                continue
            c = out["answers"][f"{name}{SEP}f{SEP}{path}"]["choice"]
            if c == "__missing__":
                continue
            cands, question = span_question(p, path, spec, state, c, max_options)
            p["cands"][path] = cands
            if question is not None:
                qs[f"{name}{SEP}s{SEP}{path}"] = question
    if not qs:
        return None
    # (the request's think too: a think server reads the span decisions of a request that thinks, never of one that
    # does not, "think": "off"; and its early_exit: a fast-exit server reads them at the request's policy, as round 1)
    return {k: v for k, v in body.items()
            if k in ("state", "lang", "think", "early_exit", "media", "images", "detail")
            and not (k == "images" and body.get("media") is not None)} | {"questions": qs}


def span_question(p, path, spec, state, line, max_options=255):
    """A text field's line (its line decision's choice "L<i>") -> (the candidate spans of that line, the span decision
    over them; None when there is at most one candidate: nothing to choose)."""
    a, b = p["regions"][int(line[1:])]
    cands, capped = span_candidates(state, a, b, max_options - 1, with_status=True)
    if capped:
        p.setdefault("capped_fields", set()).add(path)
    if not cands:
        return cands, None
    w = W[p["lang"]]
    crit = {f"S{j}": state[s:e] for j, (s, e) in enumerate(cands)}
    crit[MISSING] = w["missing"]
    return cands, {"type": "choice", "criteria": crit, "option_keys": "hide",
                   "instructions": p["pre"] + w["span"].format(line=_shown(state[a:b]), field=_field_text(path, spec))}


def _field_text(path, spec):
    name = path.replace("_", " ").replace(".", " / ")
    d = spec.get("description") or spec.get("title")
    return f"{name} ({d})" if d else name


def list_text(path, spec, props):
    """A list field as its questions name it: its name, with its description and the fields of an item in brackets
    ("items (the invoice lines; name, qty, price)")."""
    name = path.replace("_", " ").replace(".", " / ")
    inside = [x for x in (spec.get("description") or spec.get("title"),
                          ", ".join(p.replace("_", " ").replace(".", " / ") for p, _, _ in props if p)) if x]
    return f"{name} ({'; '.join(inside)})" if inside else name


def _value_criteria(kind, spec, path, w):
    """The options of an enum or boolean field's decision: its values (an enum value with its description), then "not
    stated"."""
    if kind == "boolean":
        return {"true": w["yes"], "false": w["no"], MISSING: w["missing"]}
    vals = _consts(spec)
    crit = {k: f"{v} ({d})" if d else str(v) for k, (v, d) in zip(enum_keys([v for v, _ in vals], path), vals)}
    crit[MISSING] = w["missing"]
    return crit


def list_items(answer, name, p, path):
    """The lines a list field takes as its items, from the yes / no of each line (answer: the decision answer of an
    expanded question name) -> (their indices in document order, P(item) of every line, items dropped): the lines with
    P >= 0.5, at most maxItems of them (the most probable; the others are dropped)."""
    x = p["lists"][path]
    pr = [answer(f"{name}{SEP}l{SEP}{x['index']}{SEP}{r}")["noul"] for r in range(len(x["lines"]))]
    chosen = [r for r, v in enumerate(pr) if v >= 0.5]
    dropped = max(0, len(chosen) - x["max"])
    if dropped:
        chosen = sorted(sorted(chosen, key=lambda r: -pr[r])[:x["max"]])
    return chosen, pr, dropped


MARKER = re.compile(r"(?:[-•*–·]|\d{1,3}[.)])\s+")  # a list marker at the start of an item's line ("- ", "2. ")


PAIRS = {"(": ")", "[": "]", "„": "”", "«": "»", "\"": "\""}  # a closer the trim cut, kept when its opener is in


def item_cands(state, a, b, cap):
    """The candidate spans of an item's line: span_candidates after its list marker, if it has one, each with the
    closing bracket or quote the trim cut when its opener is inside ("Paper cups (pack of 50)", not "... of 50")."""
    m = MARKER.match(state, a, b)
    out, seen = [], set()
    for s, e in span_candidates(state, m.end() if m and m.end() < b else a, b, cap):
        t = state[s:e]
        for o, c in PAIRS.items():  # (a quote is open when the span holds an odd number of it)
            if e < b and state[e] == c and (t.count(c) % 2 == 1 if o == c else t.count(o) > t.count(c)):
                e += 1
                break
        if state[s:e] not in seen:
            seen.add(state[s:e])
            out.append((s, e))
    return out


def item_questions(name, p, path, state, w, max_options):
    """The second-round decisions of a list field's items (list_items chose them): per item and field of an item, the
    span of a text / number field among the line's candidate spans or "not stated", or the value of an enum / boolean
    field, both asked about that line. A field of an object item is asked with one candidate too (the line being an
    item does not say it holds that field); an item that is one value takes its line's only candidate unasked."""
    x, qs = p["lists"][path], {}
    x["cands"] = {}
    scalar = len(x["props"]) == 1 and x["props"][0][0] == ""
    for j, r in enumerate(x["chosen"]):
        a, b = x["lines"][r]
        line, cands = _shown(state[a:b]), item_cands(state, a, b, x["cap"])
        x["cands"][j] = cands
        for k, (ip, kind, spec) in enumerate(x["props"]):
            key = f"{name}{SEP}i{SEP}{x['index']}{SEP}{j}{SEP}{k}"
            f = _field_text(".".join(s for s in (path, ip) if s), spec)
            if kind in TEXT_KINDS:
                if len(cands) > 1 or cands and not scalar:
                    crit = {f"S{c}": state[s:e] for c, (s, e) in enumerate(cands)}
                    crit[MISSING] = w["missing"]
                    qs[key] = {"type": "choice", "criteria": crit, "option_keys": "hide",
                               "instructions": p["pre"] + w["span"].format(line=line, field=f)}
            else:
                qs[key] = {"type": "choice", "criteria": _value_criteria(kind, spec, ip or path, w),
                           "option_keys": "hide", "instructions": p["pre"] + w["item_value"].format(line=line, field=f)}
    return qs


def enum_keys(values, path=""):
    """The option keys of an enum's values: the value as text (as before), or its JSON form where two values would get
    the same text (1 and "1") or a value would take the key of "not stated" -> [key per value]."""
    keys, jsoned = [str(v) for v in values], set()
    while True:  # (a JSON form can take another value's text: 1, "1" and '"1"'; that value takes its JSON form too)
        n = Counter(keys)  # (counted once a round: keys.count per value made 32,000 values take 19 s)
        clash = [i for i, k in enumerate(keys) if (n[k] > 1 or k == MISSING) and i not in jsoned]
        if not clash:
            break
        for i in clash:
            keys[i] = json.dumps(values[i], ensure_ascii=False)
            jsoned.add(i)
    if len(set(keys)) < len(keys):
        raise ValueError(f"extract: field {path!r}: enum values repeat ({values[:10]})")
    return keys


def enum_values(values):
    """{option key: value} of an enum's values (enum_keys)."""
    return dict(zip(enum_keys(values), values))


def _set_path(obj, path, value):
    """Puts value at path: a tuple of property names (field_keys), or a dotted path."""
    *head, last = path.split(".") if isinstance(path, str) else path
    for k in head:
        obj = obj.setdefault(k, {})
    obj[last] = value


_ZS = r"[ \u00a0\u1680\u2000-\u200a\u202f\u205f\u3000]"
_ZS_RE = re.compile(_ZS)
_HWS = r"[\t \u00a0\u1680\u2000-\u200a\u202f\u205f\u3000]"
_HWS_CHARS = "\t \u00a0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u202f\u205f\u3000"
_SIGN_AFTER_SKIP = "°%‰.)]}"
_CURR_SYMBOLS = "€$£¥"
_PLUS_SIGNS = "+\uff0b"
_DASH_MINUS_SIGNS = "-\u2010\u2011\u2012\u2013\uff0d"
_MINUS_SIGNS = _DASH_MINUS_SIGNS + "\u2212"
_UNARY_SIGNS = _PLUS_SIGNS + _MINUS_SIGNS
_AMBIG_SIGNS = "\u00b1\u2213"
_NUM_SIGN_CLASS = r"-+\uff0b\u2010\u2011\u2012\u2013\u2212\uff0d"
# digits with their separators: a space only before a digit, "." and "," only between digits ("1, 2" is two numbers)
NUM = re.compile(
    r"(?:[" + _NUM_SIGN_CLASS + r"]" + _HWS + r"*(?:[$€£¥]" + _HWS + r"*)?)?(?:[.,](?=\d))?\d"
    r"(?:\d|[.,'’ \u00a0\u1680\u2000-\u200a\u202f\u205f\u3000](?=\d))*"
)
GROUPED_INTEGER = re.compile(r"\d{1,3}([.,'’ ])\d{3}(?:\1\d{3})*")
_VULGAR_FRAC = frozenset("½⅓⅔¼¾⅕⅖⅗⅘⅙⅚⅛⅜⅝⅞⅐⅑⅒↉⅟")
_SUPER_DIGITS = "\u00b2\u00b3\u00b9\u2070\u2074\u2075\u2076\u2077\u2078\u2079"
_SUB_DIGITS = "\u2080\u2081\u2082\u2083\u2084\u2085\u2086\u2087\u2088\u2089"
_SUPER_SUB_SIGNS = "\u207a\u207b\u208a\u208b"
_SUPER_OR_FRAC_SLASH = "\u2044\u2215" + _SUPER_SUB_SIGNS + _SUPER_DIGITS + _SUB_DIGITS
_SUPER_SUB_DIGITS_SET = frozenset(_SUPER_DIGITS + _SUB_DIGITS)
_SUPER_SUB_RUN_SET = frozenset(_SUPER_DIGITS + _SUB_DIGITS + _SUPER_SUB_SIGNS)
_SCALE_AFTER = re.compile(
    _HWS + r"*(?:"
    r"(?i:tys(?:\.(?!\w))?|tysią\w*|tysię\w*|mln(?:\.(?!\w))?|milion\w*|mld(?:\.(?!\w))?|miliard\w*"
    r"|bln(?:\.(?!\w))?|bilion\w*|mn(?:\.(?!\w))?|bn(?:\.(?!\w))?|trn(?:\.(?!\w))?"
    r"|thousand\w*|million\w*|billion\w*|trillion\w*)"
    r"(?!\w)"
    r"|[kKMBGT](?![A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż-]|\.[A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż])"
    r")"
)


def _is_cf(ch):
    return not ch.isascii() and unicodedata.category(ch) == "Cf"


def _strip_hws_cf(s):
    """Strip trailing horizontal whitespace and Unicode Cf format characters -> (stripped, had_cf)."""
    i = len(s)
    had_cf = False
    while i > 0:
        ch = s[i - 1]
        if ch in _HWS_CHARS:
            i -= 1
        elif not ch.isascii() and unicodedata.category(ch) == "Cf":
            had_cf = True
            i -= 1
        else:
            break
    return s[:i], had_cf


def _is_postfix_curr(text):
    """Whether `text` (rstripped of horizontal whitespace) ends with a postfix currency symbol (preceded, ignoring
    horizontal whitespace, by a digit, e.g. '10$' or '100 €') rather than a prefix currency ('Total: $-500')."""
    if not text or text[-1] not in _CURR_SYMBOLS:
        return False
    prev, _ = _strip_hws_cf(text[:-1])
    return bool(prev) and prev[-1].isdigit()


def _blocks_sign(text):
    """Whether `text` ends with an operand/closing token that makes a following sign binary/range rather than unary."""
    return bool(text) and (text[-1].isalnum() or text[-1] == "_"
                           or text[-1] in _SIGN_AFTER_SKIP or _is_postfix_curr(text))


def _compound_sign_start(pre, end):
    """If `pre[:end]` ends with another sign, ambiguous sign (±/∓), or sign-slash ("+/", "-/"), ignoring horizontal
    whitespace, Cf format chars, and non-postfix currency symbols, return where that preceding sign starts; else None."""
    b, _ = _strip_hws_cf(pre[:end])
    if b and b[-1] in _CURR_SYMBOLS and not _is_postfix_curr(b):
        b, _ = _strip_hws_cf(b[:-1])
    if not b:
        return None
    if b[-1] in _UNARY_SIGNS or b[-1] in _AMBIG_SIGNS:
        return len(b) - 1
    if b[-1] in "/\uff0f":
        b2, _ = _strip_hws_cf(b[:-1])
        if b2 and b2[-1] in _CURR_SYMBOLS and not _is_postfix_curr(b2):
            b2, _ = _strip_hws_cf(b2[:-1])
        if b2 and (b2[-1] in _UNARY_SIGNS or b2[-1] in _AMBIG_SIGNS):
            return len(b2) - 1
    return None


def _with_leading_sign(state, s0, txt):
    """If an unsigned numeric span sits right after a unary sign on the same line (e.g. "Temperatura: − 5 °C" when
    the span is "5"), prepend the normalized sign; if the span itself starts with a spaced dash after punctuation
    (e.g. "- 5 °C" after "Temperatura:"), collapse the space to preserve the unary minus; preserves compound/ambiguous
    sign prefixes ("+/-", "+-", "-/+", "--", "++", "±", "∓") so parse_number refuses them; ignores binary subtraction
    and ranges ("10 - 5", "18° - 22°", "1 000 zł − 200 zł"), hyphenated codes ("FV-500"), and list bullets ("- 5")."""
    if not txt:
        return txt
    cf_i = 0
    if _is_cf(txt[0]):
        cf_i = 1
        while cf_i < len(txt) and (_is_cf(txt[cf_i]) or txt[cf_i] in _HWS_CHARS):
            cf_i += 1
    txt_clean = txt[cf_i:]
    if not txt_clean:
        return txt
    line_start = state.rfind("\n", 0, s0) + 1
    pre = state[line_start:s0]
    if txt_clean[0] in _UNARY_SIGNS:
        comp = _compound_sign_start(pre, len(pre))
        if comp is not None:
            return pre[comp:] + txt
    if txt_clean[0] in _CURR_SYMBOLS:
        j = 1
        while j < len(txt_clean) and (txt_clean[j] in _HWS_CHARS or _is_cf(txt_clean[j])):
            j += 1
        if j < len(txt_clean) and txt_clean[j] in _UNARY_SIGNS:
            comp = _compound_sign_start(pre, len(pre))
            if comp is not None:
                return pre[comp:] + txt
        elif j < len(txt_clean) and txt_clean[j] in "/\uff0f":
            j += 1
            while j < len(txt_clean) and (txt_clean[j] in _HWS_CHARS or _is_cf(txt_clean[j])):
                j += 1
            if j < len(txt_clean) and txt_clean[j] in _UNARY_SIGNS:
                b, _ = _strip_hws_cf(pre)
                if b and (b[-1] in _UNARY_SIGNS or b[-1] in _AMBIG_SIGNS):
                    return pre[len(b) - 1:] + txt
    if txt_clean[0] in "/\uff0f":
        j = 1
        while j < len(txt_clean) and (txt_clean[j] in _HWS_CHARS or _is_cf(txt_clean[j])):
            j += 1
        if j < len(txt_clean) and txt_clean[j] in _CURR_SYMBOLS:
            j += 1
            while j < len(txt_clean) and (txt_clean[j] in _HWS_CHARS or _is_cf(txt_clean[j])):
                j += 1
        if j < len(txt_clean) and txt_clean[j] in _UNARY_SIGNS:
            b, _ = _strip_hws_cf(pre)
            if b and b[-1] in _CURR_SYMBOLS and not _is_postfix_curr(b):
                b, _ = _strip_hws_cf(b[:-1])
            if b and (b[-1] in _UNARY_SIGNS or b[-1] in _AMBIG_SIGNS):
                return pre[len(b) - 1:] + txt
    if len(txt_clean) >= 2 and txt_clean[0] in _MINUS_SIGNS and txt_clean[1] in _HWS_CHARS:
        before, _ = _strip_hws_cf(pre)
        if txt_clean[0] == "\u2212":
            if _blocks_sign(before):
                return txt_clean[1:].lstrip(_HWS_CHARS)
            return txt_clean
        if before and not _blocks_sign(before):
            return "-" + txt_clean[1:].lstrip(_HWS_CHARS)
        return txt
    if not (txt_clean[0].isdecimal() or txt_clean[0] in ".,$€£¥"):
        return txt
    p1, had_cf = _strip_hws_cf(pre)
    if txt_clean[0] not in _CURR_SYMBOLS and p1 and p1[-1] in _CURR_SYMBOLS:
        p1, cf2 = _strip_hws_cf(p1[:-1])
        had_cf = had_cf or cf2
    if not p1 or p1[-1] not in _UNARY_SIGNS + _AMBIG_SIGNS:
        return txt
    sign_pos = len(p1) - 1
    ch = p1[sign_pos]
    comp = _compound_sign_start(pre, sign_pos)
    if comp is not None:
        return pre[comp:] + txt
    if ch in _AMBIG_SIGNS:
        return pre[sign_pos:] + txt
    ws = any(c in _HWS_CHARS for c in pre[sign_pos + 1:])
    before, _ = _strip_hws_cf(pre[:sign_pos])
    if ws:
        if not before and ch in _DASH_MINUS_SIGNS:
            return txt
        if _blocks_sign(before):
            return txt
    elif sign_pos > 0:
        j = sign_pos
        while j > 0 and _is_cf(pre[j - 1]):
            j -= 1
        if _blocks_sign(pre[:j]):
            return txt
    if had_cf or cf_i > 0:
        return pre[sign_pos:] + txt
    return ("+" if ch in _PLUS_SIGNS else "-") + txt


def ambiguous_separator(text, integer=False):
    """Whether parse_number reads the span as another number in Polish than in English: one "." or "," before three
    digits (1.234, 1,234), a thousands separator in one language and the decimal point in the other. The question's
    language decides the value; the answer marks it (ambiguous_separator) and never automates it."""
    pl, en = parse_number(text, integer, "pl"), parse_number(text, integer, "en")
    return pl is not None and en is not None and pl != en


def _has_vulgar_fraction(text):
    if text.isascii():
        return False
    return any(
        ch in _VULGAR_FRAC
        or (not ch.isascii() and ch not in _SUPER_SUB_DIGITS_SET
            and unicodedata.category(ch) == "No" and unicodedata.numeric(ch, 0) % 1 != 0)
        for ch in text
    )


def _has_standalone_super_sub(text):
    """Linear O(N) check for any superscript/subscript digit run not attached to a preceding letter (unit/formula)."""
    if text.isascii():
        return False
    n = len(text)
    i = 0
    while i < n:
        if text[i] in _SUPER_SUB_RUN_SET:
            attached = i > 0 and text[i - 1].isalpha()
            while i < n and text[i] in _SUPER_SUB_RUN_SET:
                if not attached and text[i] in _SUPER_SUB_DIGITS_SET:
                    return True
                i += 1
        else:
            i += 1
    return False


def parse_number(text, integer=False, lang=None):
    """One numeric value in a source span, allowing units and validated thousands groups."""
    text = text or ""
    matches = NUM.finditer(text)
    match = next(matches, None)
    if match is None or next(matches, None) is not None:
        return None
    if _has_standalone_super_sub(text) or _has_vulgar_fraction(text):
        return None
    if match.start() > 0 and (text[match.start() - 1].isalnum() or text[match.start() - 1] == "_"):
        return None
    pre_num = text[:match.start()].rstrip(_HWS_CHARS)
    pre_cf, had_cf = _strip_hws_cf(pre_num)
    if pre_cf and pre_cf[-1] in _CURR_SYMBOLS:
        pre_num = pre_cf[:-1].rstrip(_HWS_CHARS)
        pre_cf, cf2 = _strip_hws_cf(pre_num)
        had_cf = had_cf or cf2
    has_sign = match.group()[0] in _UNARY_SIGNS
    slash_pre = None
    if pre_cf and pre_cf[-1] in "/\uff0f":
        slash_pre, _ = _strip_hws_cf(pre_cf[:-1])
        if slash_pre and slash_pre[-1] in _CURR_SYMBOLS and not _is_postfix_curr(slash_pre):
            slash_pre, _ = _strip_hws_cf(slash_pre[:-1])
    if ((pre_cf and pre_cf[-1] in _AMBIG_SIGNS + _UNARY_SIGNS)
            or (had_cf and pre_cf and pre_cf[-1] in ".,"
                and not any(c in _HWS_CHARS for c in text[len(pre_cf):match.start()]))
            or (match.start() > 0 and text[match.start() - 1] in _SUPER_OR_FRAC_SLASH)
            or (pre_cf and pre_cf[-1] in "\u2044\u2215")
            or (pre_cf and pre_cf[-1] in _SUPER_SUB_SIGNS and (len(pre_cf) < 2 or not pre_cf[-2].isalpha()))
            or (slash_pre and (
                (pre_cf[-1] == "/" and slash_pre[-1] in _SUPER_DIGITS)
                or (has_sign and slash_pre[-1] in _AMBIG_SIGNS + _UNARY_SIGNS)))):
        return None
    after = text[match.end():]
    after_ws = after.lstrip(_HWS_CHARS)
    if ((after and after[0] in _SUPER_OR_FRAC_SLASH)
            or (after_ws and after_ws[0] in "/\u2044\u2215" and after_ws[1:].lstrip(_HWS_CHARS)[:1] in _SUB_DIGITS)
            or (after_ws and after_ws[0] in _SUPER_OR_FRAC_SLASH
                and any(s in after_ws[:4] for s in ("\u2044", "\u2215", "/")))
            or _SCALE_AFTER.match(after)):
        return None
    raw = _ZS_RE.sub(" ", match.group())
    sign = ""
    if raw[:1] in _UNARY_SIGNS:
        ch, rest = raw[0], raw[1:]
        spaced = rest[:1] in " \t"
        line_start = text.rfind("\n", 0, match.start()) + 1
        before, _ = _strip_hws_cf(text[line_start:match.start()])
        # a spaced ASCII/en-dash/hyphen at line start ("- 5 sztuk") or after a word ("Cena – 500 zł") is not a unary sign
        if spaced and ((not before and ch in _DASH_MINUS_SIGNS) or (
                before and (before[-1].isdigit() or before[-1] in _SIGN_AFTER_SKIP or _is_postfix_curr(before)
                            or (ch != "\u2212" and (before[-1].isalnum() or before[-1] == "_"))))):
            raw = rest.lstrip(" \t")
        else:
            sign = "+" if ch in _PLUS_SIGNS else "-"
            raw = rest.lstrip(" \t")
        if raw[:1] in "$€£¥":
            raw = raw[1:].lstrip(" \t")
    if not raw.isascii():
        raw = "".join(str(unicodedata.decimal(ch)) if not ch.isascii() and ch.isdecimal() else ch for ch in raw)
    point, comma = raw.rfind("."), raw.rfind(",")
    sep = "." if point > comma else ","
    split = max(point, comma)
    decimal = False
    if split >= 0 and raw.count(sep) == 1:
        left, right = raw[:split], raw[split + 1:]
        decimal = (min(point, comma) >= 0 or not left or left.strip("0") == ""
                   or any(c in left for c in " '\u2019\u00a0")
                   or (left.isdecimal() and len(left) > 3)
                   or len(right) != 3 or (sep == "." and lang != "pl") or (sep == "," and lang == "pl"))
    whole, fraction = (raw[:split] or "0", raw[split + 1:]) if decimal else (raw, "")
    if not whole.isdecimal():
        if not GROUPED_INTEGER.fullmatch(whole):
            return None
        whole = re.sub(r"[^\d]", "", whole)
    if decimal and not fraction.isdecimal():
        return None
    is_integral = not decimal or not fraction.strip("0")
    s = sign + whole + ("." + fraction if decimal else "")
    try:
        v = int(s) if not decimal else Decimal(s)  # an int is exact: 9007199254740993 stays itself (not ...992)
        f = float(v)
    except (ValueError, InvalidOperation, OverflowError):  # no number, more digits than int() takes, beyond a float
        return None
    if not math.isfinite(f):  # 309 digits or more are beyond a float: no value, like text that is no number
        return None
    if isinstance(v, int):
        return v
    if is_integral:
        n = int(sign + (whole.lstrip("0") or "0"))
        if integer or int(f) != n:
            return n
        return f
    if integer:
        return None
    return f


# --- expansion ------------------------------------------------------------------------------------------------------

@reads_request
def expand(body, max_options=255):
    """A request with task questions -> (the request with only decision questions, plans to assemble the answers)."""
    state = body.get("state")
    text = state if isinstance(state, str) else ""
    questions, plans = {}, {}
    text_pl = not body.get("lang") and lang_of(text) == "pl"  # once per request, not once per task question
    for name, q in body["questions"].items():
        if SEP in name:  # the expanded names are <task question>::<part>: another "::" name could be one of them
            raise ValueError(f"question {name!r}: in a request with task questions, a question's name may not "
                             f"contain {SEP!r}")
        if not is_task(q):
            questions[name] = q
            continue
        if name.endswith(":"):  # ("X:" gives "X:::labels", which reads as X's part ":labels": its parts went to X)
            raise ValueError(f"question {name!r}: a task question's name may not end with ':' (its parts are named "
                             f"<name>{SEP}<part>): rename it")
        t = q["type"]
        lang = body.get("lang") or ("pl" if text_pl else lang_of(str(q.get("instructions") or "")))
        w = W[lang]
        sub = {}
        if t == "classify":
            labels, label_ids = _parse_labels(q.get("labels") or q.get("criteria"), name)
            multi = bool(q.get("multi_label"))
            if q.get("none"):
                if not multi:
                    if "none" in labels:  # (its rubric was replaced by "none of the labels above" without a word)
                        raise ValueError(f"question {name!r}: \"none\": true adds the label 'none', and a label of yours is "
                                         "named 'none': rename that label, or drop \"none\": true")
                    labels["none"] = w["none"]
                    label_ids.add(_key_id("none"))
                else:
                    if q.get("fallback") not in (None, "none"):
                        raise ValueError(f'question {name!r}: give "none": true or "fallback", not both')
                    if "none" not in labels:
                        labels["none"] = w["none"]
                        label_ids.add(_key_id("none"))
            spec = {"type": "multi" if multi else "choice", "criteria": labels,
                    "instructions": q.get("instructions") or w["classify_multi" if multi else "classify"],
                    "option_keys": q.get("option_keys", "show")}
            if multi:
                spec.update({k: q[k] for k in ("threshold", "min", "max", "objective",
                                               "exclusive", "fallback", "fallback_threshold") if k in q})
                if q.get("none") and spec.get("fallback") is None:
                    spec["fallback"] = "none"
                if spec.get("exclusive") is not None:
                    excl = spec["exclusive"]
                    if not isinstance(excl, list) or not all(_is_scalar_key(e) for e in excl):
                        raise ValueError(f"question {name!r}: exclusive must be a list of label keys")
                    bad = [e for e in excl if _key_id(e) not in label_ids]
                    if bad:
                        raise ValueError(f"question {name!r}: exclusive labels {bad} are not among the criteria")
                    spec["exclusive"] = [_norm_key(e) for e in excl]
                if spec.get("fallback") is not None:
                    fb = spec["fallback"]
                    if not _is_scalar_key(fb, allow_none=False):
                        raise ValueError(f"question {name!r}: fallback must be a label key, got {fb!r}")
                    if _key_id(fb) not in label_ids:
                        raise ValueError(f"question {name!r}: fallback {fb!r} is not among the criteria")
                    spec["fallback"] = _norm_key(fb)
                validate_set(name, spec.get("objective", "threshold"), list(labels), spec.get("threshold"),
                             spec.get("min"), spec.get("max"), spec.get("exclusive"), spec.get("fallback"),
                             spec.get("fallback_threshold"))
            sub["labels"] = spec
            plans[name] = dict(type=t, multi=multi, risks=_risks(q, name))
        elif t == "verify":
            claims = q.get("claims")
            claims = {str(i): c for i, c in enumerate(claims)} if isinstance(claims, list) else claims
            if not isinstance(claims, dict) or not claims:
                raise ValueError(f"question {name!r}: claims must be a non-empty object or list")
            binary = bool(q.get("binary"))
            pre = (str(q["instructions"]) + "\n") if q.get("instructions") else ""
            for k, c in claims.items():
                c = c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)
                if binary:
                    sub[f"c{SEP}{k}"] = {"type": "noul", "instructions": pre + w["verify_binary"].format(claim=c)}
                else:
                    sub[f"c{SEP}{k}"] = {"type": "choice", "instructions": pre + w["verify"].format(claim=c),
                                         "criteria": {"supported": w["supported"], "contradicted": w["contradicted"],
                                                      "not_stated": w["not_stated"]}, "option_keys": "hide"}
            plans[name] = dict(type=t, keys=list(claims), binary=binary, risks=_risks(q, name))
        elif t == "compress":
            if not text:
                raise ValueError(f"question {name!r}: compress needs a text state")
            unit = q.get("unit", "sentence")
            spans = units(text, unit)
            if not spans:
                raise ValueError(f"question {name!r}: the state has no text to compress")
            if len(spans) > MAX_UNITS:
                raise ValueError(f"question {name!r}: {len(spans)} {unit}s (at most {MAX_UNITS}); use a larger unit "
                                 "or split the document")
            query = str(q.get("instructions") or "").strip()
            for i, (a, b) in enumerate(spans):
                u = text[a:b]
                sub[f"u{SEP}{i}"] = {"type": "noul", "instructions": w["compress"].format(q=query, unit=u) if query
                                     else w["compress_generic"].format(unit=u)}
            keep_ratio, thr = q.get("keep_ratio"), _real(q, "threshold", 0.5, name)
            if keep_ratio is not None and not 0 < _real(q, "keep_ratio", None, name) <= 1:
                raise ValueError(f"question {name!r}: keep_ratio must be in (0, 1]")
            raw = q.get("min_keep", 1)  # (read with int() as in 2.8: 2.0 and "2" are 2, 2.5 is 2)
            try:
                min_keep = None if isinstance(raw, bool) else int(raw)
            except (TypeError, ValueError, OverflowError):
                min_keep = None
            if min_keep is None:
                raise ValueError(f"question {name!r}: min_keep must be a number of units, not {json.dumps(raw)}")
            if min_keep < 0:  # (a negative one kept every unit but the last few: order[:-1])
                raise ValueError(f"question {name!r}: min_keep must be at least 0, not {json.dumps(raw)}")
            plans[name] = dict(type=t, spans=spans, unit=unit, keep_ratio=keep_ratio, threshold=thr,
                               min_keep=min_keep)
        elif t == "extract":
            raw_schema = q.get("schema")
            if raw_schema is not None and not isinstance(raw_schema, dict):
                raise ValueError("extract: schema at 'root' must be an object")
            schema = {} if raw_schema is None else raw_schema
            fields, regions, lists = list(leaves(schema)), None, {}
            pre = (str(q["instructions"]) + "\n") if q.get("instructions") else ""
            for fi, (path, kind, spec) in enumerate(fields):
                f = _field_text(path, spec)
                if kind == "list":  # one yes / no per line: is it an item? (its fields: second_round, per item)
                    if not text.strip():  # (blank: no line to ask, "\n" as an empty page after OCR)
                        raise ValueError(f"question {name!r}: list field {path!r} is taken from the state's text, "
                                         "which is empty")
                    lines = units(text, "line")
                    if len(lines) > MAX_UNITS:
                        raise ValueError(f"question {name!r}: list field {path!r} reads the state line by line, and it "
                                         f"has {len(lines)} lines (at most {MAX_UNITS}); split the document")
                    props = item_fields(spec, path)
                    for ip, ikind, ispec in props:
                        if ikind not in TEXT_KINDS:
                            full = ".".join(s for s in (path, ip) if s)
                            crit = _value_criteria(ikind, ispec, full, w)
                            if len(crit) > max_options:
                                raise ValueError(
                                    f"question {name!r}: field {full!r} has {len(crit)} options "
                                    f"(supported: 2..{max_options})"
                                )
                    f = list_text(path, spec, props)
                    for r, (a, b) in enumerate(lines):
                        sub[f"l{SEP}{fi}{SEP}{r}"] = {"type": "noul", "instructions": pre + w["item"].format(
                            line=_shown(text[a:b]), field=f)}
                    lists[path] = dict(index=fi, lines=lines, props=props, items=spec.get("items") or {},
                                       max=max_items(spec, path), cap=max_options - 1)
                    continue
                if kind in ("enum", "enum_list"):
                    vals = _consts(spec if kind == "enum" else spec["items"])
                    crit = {k: f"{v} ({d})" if d else str(v)  # shown: the value (+ its description)
                            for k, (v, d) in zip(enum_keys([v for v, _ in vals], path), vals)}
                    if kind == "enum":
                        crit[MISSING] = w["missing"]
                        sub[f"f{SEP}{path}"] = {"type": "choice", "criteria": crit, "option_keys": "hide",
                                                "instructions": pre + w["enum"].format(field=f)}
                    else:
                        q_spec = {"type": "multi", "criteria": crit,
                                  "instructions": pre + w["enum_multi"].format(field=f)}
                        cap = _parse_max_items(spec, path)
                        if cap is not None:
                            q_spec["max"] = cap
                        sub[f"f{SEP}{path}"] = q_spec
                elif kind == "boolean":
                    sub[f"f{SEP}{path}"] = {"type": "choice", "instructions": pre + w["enum"].format(field=f),
                                            "criteria": {"true": w["yes"], "false": w["no"], "__missing__": w["missing"]},
                                            "option_keys": "hide"}
                else:
                    if not text.strip():  # (blank: no line to choose)
                        raise ValueError(f"question {name!r}: field {path!r} is taken from the state's text, which is "
                                         "empty (fields from media: enum and boolean only)")
                    regions = regions or line_regions(text, max_options - 1)
                    crit = {f"L{i}": _shown(text[a:b]) for i, (a, b) in enumerate(regions)}
                    crit[MISSING] = w["missing"]
                    sub[f"f{SEP}{path}"] = {"type": "choice", "criteria": crit, "option_keys": "hide",
                                            "instructions": pre + w["line"].format(field=f)}
            plans[name] = dict(type=t, fields=fields, lang=lang, pre=pre, regions=regions, risks=_risks(q, name),
                               keys=field_keys(schema))
            if regions and any(len(" ".join(text[a:b].split())) > 400 for a, b in regions):
                plans[name]["partial_candidates"] = True
            if lists:  # (the most decisions their items can take in the second round: counted before the run)
                plans[name].update(lists=lists, later=sum(min(x["max"], len(x["lines"])) * len(x["props"])
                                                          for x in lists.values()))
        for k, v in sub.items():
            questions[f"{name}{SEP}{k}"] = v
    return dict(body, questions=questions), plans


# --- assembly -------------------------------------------------------------------------------------------------------

def _automated(cal, task, conf, risks):
    """Whether a task answer may be used without review at each max_error: only with a threshold certified for that task
    (calibration file: "task_thresholds": {task: {"0.01": confidence, ...}}, fitted on the user's own labelled
    decisions); the thresholds of the decision types do not hold on task label sets (measured 2026-10-15), so without
    one the answer is null."""
    own = (cal.get("task_thresholds") or {}).get(task) or {}
    out = {}
    for r in risks:
        thr = own.get(str(float(r)))
        # (an answer without a confidence, a field no second round decided, is never used without review: TypeError)
        out[str(r)] = None if thr is None else conf is not None and bool(conf >= float(thr))
    return out


def _item_value(name, x, j, k, kind, spec, cands, second, state, lang):
    """One field of one item of a list field, from its second-round decision (none: an item that is one value and its
    line's only candidate, or no candidate at all) -> its answer {"value", ...}."""
    b2 = (second or {}).get(f"{name}{SEP}i{SEP}{x['index']}{SEP}{j}{SEP}{k}")
    if kind not in TEXT_KINDS:  # enum / boolean: a choice over its values
        if b2 is None:  # (finish without a second round)
            return {"value": None, "confidence": None, "source": "choice"}
        c = b2["choice"]
        value = None if c == MISSING else (c == "true" if kind == "boolean" else enum_values(
            [v for v, _ in _consts(spec)])[c])
        return {"value": value, "probabilities": b2["probabilities"], "confidence": b2["confidence"],
                "source": "choice"}
    if not cands:
        return {"value": None, "confidence": None, "source": "span"}
    if b2 is None:  # one candidate of an item that is one value: the line itself
        c, p_span = 0, 1.0
    elif b2["choice"] == MISSING:
        return {"value": None, "span_probability": b2["probabilities"][MISSING],
                "confidence": b2["probabilities"][MISSING], "source": "span"}
    else:
        c, p_span = int(b2["choice"][1:]), b2["confidence"]
    s0, e0 = cands[c]
    txt = state[s0:e0]
    f = {"value": txt, "text": txt, "start": s0, "end": e0, "span_probability": p_span, "confidence": p_span,
         "source": "span"}
    if kind in ("number", "integer"):
        num_txt = _with_leading_sign(state, s0, txt)
        f["value"] = parse_number(num_txt, kind == "integer", lang)
        if f["value"] is None:
            f["error"] = f"not a {kind}"
        elif ambiguous_separator(num_txt, kind == "integer"):
            f["ambiguous_separator"] = True
    return f


def list_answer(name, p, path, part, second, state):
    """A list field's answer: "value" the items (each a value, or an object of its fields), "items" per item its line
    (start, end, text, P(item)) and its fields' answers, "count", "confidence" the probability that the set of lines
    taken is right (the product of every line's decision), "dropped" the lines past maxItems; automated is null (no
    threshold is certified for a list)."""
    x = p["lists"][path]
    if "chosen" not in x:  # (no second round was asked: the items from the line decisions here)
        x["chosen"], x["p"], x["dropped"] = list_items(lambda k: part[k[len(name) + len(SEP):]], name, p, path)
        x["cands"] = {j: item_cands(state, *x["lines"][r], x["cap"]) for j, r in enumerate(x["chosen"])}
    scalar = len(x["props"]) == 1 and x["props"][0][0] == ""
    keys = None if scalar else field_keys(x["items"])
    values, items = [], []
    for j, r in enumerate(x["chosen"]):
        a, b = x["lines"][r]
        got = {ip: _item_value(name, x, j, k, kind, spec, x["cands"].get(j) or [], second, state, p["lang"])
               for k, (ip, kind, spec) in enumerate(x["props"])}
        if scalar:
            values.append(got[""]["value"])
        else:
            v = {}
            for ip, g in got.items():
                _set_path(v, keys[ip], g["value"])
            values.append(v)
        items.append({"start": a, "end": b, "text": state[a:b], "probability": x["p"][r], "fields": got})
    chosen, conf = set(x["chosen"]), 1.0
    for r, v in enumerate(x["p"]):
        conf *= v if r in chosen else 1 - v
    f = {"value": values, "items": items, "count": len(items), "confidence": conf, "source": "list"}
    if x["dropped"]:
        f["dropped"] = x["dropped"]
    f["automated"] = {str(r): None for r in p["risks"]}
    f["calibration"] = "per decision"
    return f


def finish(out, body, plans, cal, second=None):
    """The expanded answers of a response (and of second_round's request, `second`) -> one answer per task question."""
    ans = out["answers"]
    state = body.get("state") if isinstance(body.get("state"), str) else ""
    for name, p in plans.items():
        part = {k[len(name) + len(SEP):]: ans.pop(k) for k in list(ans) if k.startswith(name + SEP)}
        t = p["type"]
        if t == "classify":
            a = part["labels"]
            if p["multi"]:
                res = {"type": "classify", "labels": a["selected"], "scores": a["probabilities"],
                       "set_confidence": a["set_confidence"]}
                if "constraints_applied" in a:
                    res["constraints_applied"] = a["constraints_applied"]
            else:
                res = {"type": "classify", "label": a["choice"], "top_label": a["choice"],
                       "scores": a["probabilities"], "confidence": a["confidence"],
                       "automated": _automated(cal, "classify", a["confidence"], p["risks"])}
        elif t == "verify":
            claims, flagged = {}, []
            for k in p["keys"]:
                a = part[f"c{SEP}{k}"]
                if p["binary"]:
                    pr = {"supported": a["noul"], "not_supported": 1 - a["noul"]}
                    verdict = "supported" if a["noul"] >= 0.5 else "not_supported"
                else:
                    pr, verdict = a["probabilities"], a["choice"]
                conf = max(pr.values())
                claims[k] = {"verdict": verdict, "probabilities": pr, "confidence": conf,
                             "automated": _automated(cal, "verify", conf, p["risks"])}
                if verdict != "supported":
                    flagged.append(k)
            res = {"type": "verify", "claims": claims, "all_supported": not flagged, "not_supported": flagged}
        elif t == "compress":
            spans = p["spans"]
            pr = [part[f"u{SEP}{i}"]["noul"] for i in range(len(spans))]
            order = sorted(range(len(spans)), key=lambda i: -pr[i])
            total = sum(b - a for a, b in spans)
            if p["keep_ratio"] is not None:
                keep, n = set(), 0
                for i in order:
                    if n >= float(p["keep_ratio"]) * total:
                        break
                    keep.add(i)
                    n += spans[i][1] - spans[i][0]
            else:
                keep = {i for i in range(len(spans)) if pr[i] >= p["threshold"]}
            keep |= set(order[:p["min_keep"]])
            kept = sorted(keep)
            text = join_units(state, [(i, spans[i]) for i in kept])
            res = {"type": "compress", "compressed": text, "kept": kept, "unit": p["unit"],
                   "units": [{"start": a, "end": b, "probability": round(x, 6)} for (a, b), x in zip(spans, pr)],
                   "original_chars": len(state), "compressed_chars": len(text),
                   "ratio": round(len(text) / max(1, len(state)), 4)}
        else:  # extract
            data, fields = {}, {}
            for path, kind, spec in p["fields"]:
                if kind == "list":
                    fields[path] = list_answer(name, p, path, part, second, state)
                    _set_path(data, p["keys"][path], fields[path]["value"])
                    continue
                a = part[f"f{SEP}{path}"]
                if kind == "enum":
                    vals = enum_values([v for v, _ in _consts(spec)])
                    c = a["choice"]
                    f = {"value": None if c == "__missing__" else vals[c], "probabilities": a["probabilities"],
                         "confidence": a["confidence"], "source": "choice"}
                elif kind == "enum_list":
                    vals = enum_values([v for v, _ in _consts(spec["items"])])
                    f = {"value": [vals[k] for k in a["selected"]], "probabilities": a["probabilities"],
                         "confidence": a["set_confidence"], "source": "choice"}
                elif kind == "boolean":
                    c = a["choice"]
                    f = {"value": None if c == "__missing__" else c == "true", "probabilities": a["probabilities"],
                         "confidence": a["confidence"], "source": "choice"}
                else:
                    pl = a["probabilities"]
                    p_line = 1 - pl["__missing__"]
                    f = {"value": None, "present_probability": p_line, "source": "span"}
                    cands = (p.get("cands") or {}).get(path)
                    if a["choice"] == "__missing__" or not cands:
                        f["confidence"] = pl["__missing__"]
                    else:
                        b2 = (second or {}).get(f"{name}{SEP}s{SEP}{path}")
                        if b2 is None:
                            j, p_span = None, None
                        elif b2["choice"] == "__missing__":
                            j, p_span = None, b2["probabilities"]["__missing__"]
                        else:
                            j, p_span = int(b2["choice"][1:]), b2["confidence"]
                        if j is None:
                            f["confidence"] = p_span
                        else:
                            s0, e0 = cands[j]
                            txt = state[s0:e0]
                            f.update(text=txt, start=s0, end=e0, line_probability=a["confidence"],
                                     span_probability=p_span, confidence=a["confidence"] * p_span)
                            if kind in ("number", "integer"):
                                num_txt = _with_leading_sign(state, s0, txt)
                                f["value"] = parse_number(num_txt, kind == "integer", p["lang"])
                                if f["value"] is None:
                                    f["error"] = f"not a {kind}"
                                elif ambiguous_separator(num_txt, kind == "integer"):
                                    f["ambiguous_separator"] = True
                            else:
                                f["value"] = txt
                if "error" in f or f.get("ambiguous_separator"):  # a number that does not parse, or whose separator
                    f["automated"] = {str(r): False for r in p["risks"]}  # the language decided: never without review
                elif kind == "enum_list":  # a label set has no certified threshold
                    f["automated"] = {str(r): None for r in p["risks"]}
                else:
                    f["automated"] = _automated(cal, "extract", f["confidence"], p["risks"])
                f["calibration"] = "validated" if f["source"] == "choice" else "per decision"
                if (p.get("partial_candidates") or path in p.get("capped_fields", ())) and f["source"] == "span":
                    f["candidate_coverage"] = "partial"
                    f["automated"] = {str(r): False for r in p["risks"]}
                fields[path] = f
                _set_path(data, p["keys"][path], f["value"])
            res = {"type": "extract", "data": data, "fields": fields}
        res["experimental"] = True
        ans[name] = res
    out["usage"]["questions"] = len(body["questions"])
    return out
