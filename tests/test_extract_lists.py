"""extract list fields (3.0): arrays of strings, numbers or objects (the lines of an invoice or an order). One yes / no
per line of the state (is it an item?), then per item the decisions of its fields over that line; everything within
--max-branches before the run; the items are exact lines of the document, their values exact spans of them. Through
Server.decide with a stub engine whose probabilities follow the option texts (test_tasks.by_text)."""
import asyncio
import json
import re

import pytest
from test_server import FakeServer
from test_tasks import by_text

from basal import tasks
from basal.calibrate import task_units
from basal.prompt import RequestError

INVOICE = ("INVOICE no INV-7\nSeller: Northwind Ltd\n# | Item | Qty | Price\n1 | HDMI cable 2 m | 3 | 29.90\n"
           "2 | Power adapter 65 W | 1 | 149.00\n3 | Wireless mouse | 2 | 59.50\nTotal: 357.70 GBP\n")
ITEMS = {"type": "array", "description": "the invoice lines", "items": {"type": "object", "properties": {
    "name": {"type": "string"}, "qty": {"type": "integer"}, "price": {"type": "number"},
    "unit": {"enum": ["pcs", "set"]}}}}
SCHEMA = {"type": "object", "properties": {"number": {"type": "string"}, "items": ITEMS}}


def reader(item_line=lambda line: re.match(r"\d+ \|", line), weight=None):
    """The engine: a line is an item when item_line says so; a span is the column of its field (name, qty, price), or
    the line's text after "- " for a list of strings; an item's unit is "pcs"; the invoice number is "INV-7"."""
    def pref(s, o):
        q = s.split("<user>")[-1]
        m = re.search(r'Line: "(.*)"', q)
        if "one item of the list" in q:
            yes = bool(item_line(m.group(1)))
            w = weight(m.group(1)) if weight and yes else 9
            return w if (o == "Yes") == yes else 1
        if "exactly the value of the field" in q and m:
            field = re.search(r"field: ([^\n?]*)\?", q).group(1).replace(" ", "")
            parts = [x.strip() for x in m.group(1).split("|")]
            want = {"items/name": parts[1:2], "items/qty": parts[2:3], "items/price": parts[3:4],
                    "number": ["INV-7"]}.get(field, [m.group(1).removeprefix("- ")])
            return 9 if [o] == want else 1
        if "What is the value of the field" in q:
            return 9 if o == "pcs" else 1
        if "Which line" in q:
            return 9 if "INVOICE" in o else 1
        return 9 if o == "INV-7" else 1
    return by_text(pref)


def server(fn=None, **kw):
    srv = FakeServer(fn or reader())  # (prompt format 1: at most 10 options, so 9 candidate spans per line)
    for k, v in kw.items():
        setattr(srv, k, v)
    return srv


def extract(srv, state, schema, **q):
    body = {"state": state, "questions": {"x": {"type": "extract", "schema": schema, **q}}}
    return asyncio.run(asyncio.wait_for(srv._run(body), 30))  # (a stub that raises would leave the request waiting)


def test_line_items_are_read_line_by_line_with_their_fields():
    out = extract(server(), INVOICE, SCHEMA)
    x = out["answers"]["x"]
    assert x["data"]["number"] == "INV-7"
    assert x["data"]["items"] == [{"name": "HDMI cable 2 m", "qty": 3, "price": 29.9, "unit": "pcs"},
                                  {"name": "Power adapter 65 W", "qty": 1, "price": 149.0, "unit": "pcs"},
                                  {"name": "Wireless mouse", "qty": 2, "price": 59.5, "unit": "pcs"}]
    f = x["fields"]["items"]
    assert f["count"] == 3 and f["source"] == "list" and f["automated"] == {"0.01": None, "0.05": None}
    first = f["items"][0]
    assert INVOICE[first["start"]:first["end"]] == first["text"] == "1 | HDMI cable 2 m | 3 | 29.90"
    assert first["probability"] == pytest.approx(0.9)
    qty = first["fields"]["qty"]
    assert INVOICE[qty["start"]:qty["end"]] == "3" and qty["value"] == 3 and qty["source"] == "span"
    assert first["fields"]["unit"]["value"] == "pcs" and first["fields"]["unit"]["source"] == "choice"
    assert 0 < f["confidence"] < 1  # (every line's decision: 3 items, 4 lines that are not)


def test_a_list_of_strings_and_a_list_of_numbers():
    notes = "Order 55\nNotes:\n- Deliver before noon\n- Call at the gate\nAmounts: see below\n12.50\n7.25\n"
    schema = {"type": "object", "properties": {
        "notes": {"type": "array", "items": {"type": "string"}},
        "amounts": {"type": "array", "items": {"type": "number"}}}}

    def item(line):  # (both lists ask the same lines; each list takes its own)
        return line.startswith("- ") or re.fullmatch(r"[\d.]+", line)
    x = extract(server(reader(item)), notes, schema)["answers"]["x"]
    assert x["data"]["notes"][:2] == ["Deliver before noon", "Call at the gate"]
    assert x["data"]["amounts"][2:] == [12.5, 7.25]  # (a number line: its only candidate is the line itself)
    assert x["fields"]["amounts"]["items"][2]["fields"][""]["span_probability"] == 1.0


def test_max_items_keeps_the_most_probable_in_document_order():
    schema = {"type": "object", "properties": {"items": dict(ITEMS, maxItems=2)}}
    weights = {"1": 3, "2": 9, "3": 5}  # P(item): line 2 > line 3 > line 1
    fn = reader(weight=lambda line: weights[line[0]])
    f = extract(server(fn), INVOICE, schema)["answers"]["x"]["fields"]["items"]
    assert [i["text"][0] for i in f["items"]] == ["2", "3"] and f["dropped"] == 1 and f["count"] == 2


def test_an_item_field_with_one_candidate_span_is_still_asked():
    """An item's line with one candidate span: each text or number field of an object item still gets its choice, that
    span or "not stated", because the line being an item does not say which fields it holds. Before, the one span was
    copied into every such field with confidence 1 ("Apple" as the serial number too)."""
    schema = {"type": "object", "properties": {"items": {"type": "array", "items": {"type": "object", "properties": {
        "name": {"type": "string"}, "serial_number": {"type": "string"}}}}}}

    def pref(s, o):
        q = s.split("<user>")[-1]
        if "one item of the list" in q:
            return 9 if o == "Yes" else 1
        if "serial number" in q:  # (no serial number in the line)
            return 9 if o == "Not stated in the document" else 1
        return 9 if o == "Apple" else 1
    srv = server(by_text(pref))
    x = extract(srv, "Apple", schema)["answers"]["x"]
    assert x["data"]["items"] == [{"name": "Apple", "serial_number": None}]
    fields = x["fields"]["items"]["items"][0]["fields"]
    assert fields["name"]["span_probability"] == pytest.approx(0.9)
    assert fields["serial_number"]["value"] is None and fields["serial_number"]["confidence"] == pytest.approx(0.9)
    body = {"state": "Apple", "questions": {"x": {"type": "extract", "schema": schema}}}
    expanded, plans = tasks.expand(body)
    r2 = tasks.second_round({"answers": {k: {"noul": 0.99} for k in expanded["questions"]}}, body, plans)
    assert {k: list(q["criteria"]) for k, q in r2["questions"].items()} == {
        "x::i::0::0::0": ["S0", "__missing__"], "x::i::0::0::1": ["S0", "__missing__"]}


def test_a_list_of_values_takes_a_lines_one_candidate_as_its_item():
    """A list of strings or numbers: the line is the item, so its one candidate span is the value with no decision
    (being an item was the line's own yes / no)."""
    body = {"state": "Apple", "questions": {"x": {"type": "extract", "schema": {"type": "object", "properties": {
        "names": {"type": "array", "items": {"type": "string"}}}}}}}
    expanded, plans = tasks.expand(body)
    assert tasks.second_round({"answers": {k: {"noul": 0.99} for k in expanded["questions"]}}, body, plans) is None


def test_no_item_is_an_empty_list():
    x = extract(server(reader(lambda line: False)), INVOICE, SCHEMA)["answers"]["x"]
    assert x["data"]["items"] == [] and x["fields"]["items"]["count"] == 0


def test_the_cost_is_one_decision_per_line_then_one_per_item_field():
    """Round 1: one yes / no per line of the state per list field; round 2: per item one decision per field (a text or
    number field when its line has a candidate span; of a list of values, when it has more than one). The worst case
    of round 2 is counted against --max-branches before the run."""
    body = {"state": INVOICE, "questions": {"x": {"type": "extract", "schema": SCHEMA}}}
    expanded, plans = tasks.expand(body)
    lines = len(tasks.units(INVOICE, "line"))
    assert sum(k.startswith("x::l::") for k in expanded["questions"]) == lines == 7
    assert plans["x"]["later"] == 7 * 4  # (at most every line an item, 4 fields each)
    answers = {k: {"noul": 0.9 if re.search(r'"\d+ \|', q["instructions"]) else 0.1, "choice": "L0"}
               for k, q in expanded["questions"].items()}
    r2 = tasks.second_round({"answers": answers}, body, plans)
    assert sum(k.startswith("x::i::") for k in r2["questions"]) == 3 * 4  # 3 items x (name, qty, price, unit)


def test_the_limit_counts_the_items_before_the_run():
    srv = server(max_branches=30)
    with pytest.raises(RequestError, match="the most decisions its list items can take"):
        extract(srv, INVOICE, SCHEMA)
    assert srv.entries == 0  # (refused before any engine call)
    out = extract(server(max_branches=30), INVOICE, {"type": "object", "properties": {"items": dict(ITEMS, maxItems=3)}})
    assert out["answers"]["x"]["fields"]["items"]["count"] == 3  # 7 lines + 3 x 4 = 19 branches


@pytest.mark.parametrize("schema,said", [
    ({"type": "array", "items": {"type": "boolean"}}, "an array of booleans"),
    ({"type": "array", "items": {"type": "object", "properties": {"tags": {"type": "array"}}}}, "an array inside"),
    ({"type": "array", "items": {"type": "object"}}, "objects without properties"),
    ({"type": "array", "items": [{"type": "string"}]}, "must be one schema"),
    ({"type": "array", "items": {"type": "object", "properties": {"x": {"type": "null"}}}}, "type 'null'"),
])
def test_item_schemas_that_are_refused(schema, said):
    with pytest.raises(ValueError, match=said):
        tasks.leaves({"type": "object", "properties": {"lines": schema}})


def test_a_list_field_needs_text_and_at_most_600_lines():
    with pytest.raises(RequestError, match="taken from the state's text"):
        extract(server(), {"k": "v"}, SCHEMA)
    with pytest.raises(RequestError, match="601 lines"):
        extract(server(), "\n".join(f"line {i}" for i in range(601)), SCHEMA)


@pytest.mark.parametrize("state", ["\n\n", "   ", " \n \n"])
def test_a_state_with_no_text_line_is_empty_for_list_and_text_fields(state):
    """A list or text field over a state with no text line (a blank page after OCR) is refused as over an empty state
    (422), alone or beside another question, before any engine call. Before, a list field alone expanded to no decision
    question at all and answered 500."""
    strings = {"type": "array", "items": {"type": "string"}}
    srv = server()
    for questions in ({"x": {"type": "extract", "schema": {"type": "object", "properties": {"items": strings}}}},
                      {"x": {"type": "extract", "schema": {"type": "object", "properties": {"items": strings}}},
                       "y": {"type": "noul", "instructions": "Is it paid?"}},
                      {"x": {"type": "extract", "schema": {"type": "object", "properties": {"n": {"type": "string"}}}}}):
        with pytest.raises(RequestError, match="taken from the state's text, which is empty"):
            asyncio.run(asyncio.wait_for(srv._run({"state": state, "questions": questions}), 30))
    assert srv.entries == 0


def test_an_items_spans_skip_its_list_marker_and_keep_its_brackets():
    text = "- Paper cups 8 oz (pack of 50) | 10\n2. Kubek „Morze” | 4\n"
    (a, b), (c, d) = tasks.units(text, "line")
    first = [text[s:e] for s, e in tasks.item_cands(text, a, b, 254)]
    assert first[0] == "Paper cups 8 oz (pack of 50)" and "- Paper cups 8 oz (pack of 50)" not in first
    assert "Kubek „Morze”" in [text[s:e] for s, e in tasks.item_cands(text, c, d, 254)]
    assert "Paper cups 8 oz (pack of 50" in [text[s:e] for s, e in tasks.span_candidates(text, a, b, 254)]  # (as before)


def test_enum_arrays_stay_label_sets():
    fields = tasks.leaves({"type": "object", "properties": {"tags": {"type": "array", "items": {"enum": ["a", "b"]}},
                                                             "lines": {"type": "array", "items": {"type": "string"}}}})
    assert [(p, k) for p, k, _ in fields] == [("tags", "enum_list"), ("lines", "list")]


def test_a_polish_invoice_asks_in_polish():
    state = "Faktura FV/1\nLp | Nazwa | Ilość\n1 | Kabel | 2\n"
    expanded, _ = tasks.expand({"state": state, "questions": {"x": {"type": "extract", "schema": SCHEMA}}})
    q = expanded["questions"]["x::l::1::2"]
    assert q["instructions"] == "Linia: „1 | Kabel | 2”\nCzy ta linia to jedna pozycja listy: items (the invoice " \
                                "lines; name, qty, price, unit)?"


def test_calibration_leaves_list_fields_out():
    q = {"type": "extract", "schema": SCHEMA}
    units = task_units("x", q, {"number": "INV-7", "items": [{"name": "HDMI cable 2 m"}]}, INVOICE)
    assert [p for p, _ in units] == ["number"]


def test_the_line_item_set_is_valid_and_its_gold_is_reachable():
    """tests/data/extract_line_items.jsonl: made-up invoices and orders with their gold, for a check on a GPU. Every
    request is within the default limits, and every gold item is one line of its document whose candidate spans hold
    each of its values (so a perfect reader of the decisions gets every value right)."""
    from pathlib import Path
    rows = [json.loads(line) for line in (Path(__file__).parent / "data" / "extract_line_items.jsonl").read_text(
        encoding="utf-8").splitlines()]
    assert 10 <= len(rows) <= 20 and {r["id"] for r in rows} == {r["id"] for r in rows if r["gold"]}
    for row in rows:
        body = {k: v for k, v in row.items() if k not in ("id", "gold")}
        expanded, plans = tasks.expand(body)
        assert len(expanded["questions"]) + plans["inv"].get("later", 0) <= 4096, row["id"]
        state, p = row["state"], plans["inv"]
        lines = tasks.units(state, "line")
        for path, x in p["lists"].items():
            props = {ip: kind for ip, kind, _ in x["props"]}
            taken = []
            for item in row["gold"]["inv"][path]:
                first = item if not isinstance(item, dict) else next(v for k, v in item.items() if props[k] == "string")
                r = next(r for r, (a, b) in enumerate(lines) if first in state[a:b])
                taken.append(r)
                texts = [state[s:e] for s, e in tasks.item_cands(state, *lines[r], 254)]
                for k, v in (item.items() if isinstance(item, dict) else [("", item)]):
                    if props[k] == "string":
                        assert v in texts, (row["id"], v)
                    else:
                        assert any(tasks.parse_number(t, props[k] == "integer", p["lang"]) == v for t in texts), \
                            (row["id"], k, v)
            assert len(set(taken)) == len(taken), row["id"]  # (each item a line of its own)


def test_the_second_round_keeps_the_requests_early_exit():
    """The span and item decisions of an extract request (its second round) are read at the request's early_exit,
    as its first round is, on a fast-exit server; before, they ran at the server's default policy."""
    srv = server()
    srv.backend.policies = {"0.99": object()}  # (a fast-exit engine's policies)
    seen, ask = [], srv.ask

    async def recording(branches, pol, *a, **kw):
        seen.append(pol)
        return await ask(branches, pol, *a, **kw)
    srv.ask = recording
    body = {"state": INVOICE, "early_exit": "0.99", "questions": {"x": {"type": "extract", "schema": SCHEMA}}}
    out = asyncio.run(asyncio.wait_for(srv._run(body), 30))
    assert out["answers"]["x"]["data"]["items"][0]["name"] == "HDMI cable 2 m"
    assert seen == ["0.99", "0.99"]  # (the first round, then the spans and the items)
