"""extract without list fields builds the questions it built before list fields existed (basal 2.8 / 3.0 before them):
the round-1 questions of expand and the round-2 span questions of second_round, for every kind of field, equal a
snapshot taken from the code before (tests/data/extract_built.json). So the answers to those requests are unchanged.

  python tests/test_extract_built.py --write    (rewrite the snapshot: only when that change is intended)"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from basal import tasks  # noqa: E402

SNAPSHOT = Path(__file__).parent / "data" / "extract_built.json"

PL = ("FAKTURA VAT nr FV/309/02/2026\nData wystawienia: 03.02.2026\nSprzedawca: Med Energia Sp. z o.o., "
      "ul. Długa 5, 00-001 Warszawa, NIP 525-123-45-67\nNabywca: Kowalski i Syn s.c., NIP 7740001122\n"
      "Razem netto: 1 000,00 zł\nVAT 23%: 230,00 zł\nRazem brutto: 1 230,00 zł\nForma płatności: przelew\n"
      "Termin płatności: 14 dni\nNr rachunku: PL61 1090 1014 0000 0712 1981 2874")
EN = ("Invoice no: INV-2026-0042\nDate: 2026-02-03\nSeller: Northwind Ltd, 12 High St, London\nBuyer: Contoso plc\n"
      "Subtotal: 1,000.00 GBP\nVAT 20%: 200.00\nTotal: 1,200.00 GBP\nPaid by card | Ref 88231\nThank you!")
LONG = "\n".join(f"Row {i}: item {i % 7}, qty {i % 5 + 1}, price {i * 3}.50" for i in range(300))

INVOICE = {"type": "object", "properties": {
    "invoice_number": {"type": "string", "description": "the invoice number"},
    "issue_date": {"type": "string", "description": "the date of issue"},
    "gross_total": {"type": "number"}, "items_count": {"type": "integer"},
    "payment_method": {"enum": ["transfer", "card", "cash"]},
    "risk": {"oneOf": [{"const": "low", "description": "routine"}, {"const": "high", "description": "check"}]},
    "paid": {"type": "boolean"}, "tags": {"type": "array", "items": {"enum": ["urgent", "foreign", 1, "1"]}},
    "seller": {"type": "object", "properties": {"name": {"type": "string"}, "tax_id": {"type": ["string", "null"]}}},
    "customer.name": {"type": "string"}}}

REQUESTS = [
    {"state": PL, "questions": {"inv": {"type": "extract", "schema": INVOICE}}},
    {"state": EN, "questions": {"inv": {"type": "extract", "schema": INVOICE, "instructions": "Read the invoice.",
                                        "max_error": 0.05}}},
    {"state": EN, "lang": "pl", "questions": {"inv": {"type": "extract", "schema": INVOICE}}},
    {"state": LONG, "questions": {"x": {"type": "extract", "schema": {"type": "object", "properties": {
        "first_item": {"type": "string"}, "price": {"type": "number"}}}}}},
    {"state": EN, "questions": {"root": {"type": "extract", "schema": {"type": "string"}},
                                "none": {"type": "extract"}}},
    {"state": PL, "questions": {
        "kind": {"type": "classify", "labels": ["invoice", "receipt"]},
        "check": {"type": "verify", "claims": ["The total is 1230 zł."]},
        "short": {"type": "compress", "unit": "line", "keep_ratio": 0.4},
        "plain": {"type": "noul", "instructions": "Is it paid?"},
        "inv": {"type": "extract", "schema": {"type": "object", "properties": {"nip": {"type": "string"},
                                                                                 "net": {"type": "number"}}}}}},
]


def built(body, max_options=255):
    """The questions of a request as basal-serve builds them: expand's round 1, and second_round's round 2 when every
    line decision picks the line each field's index points at (one field: not stated)."""
    expanded, plans = tasks.expand(body, max_options)
    answers = {}
    for k, q in expanded["questions"].items():
        if q.get("type") == "choice" and "criteria" in q:
            keys = list(q["criteria"])
            lines = [x for x in keys if x.startswith("L")]
            pick = lines[(len(answers) * 3) % len(lines)] if lines and len(answers) % 4 != 3 else keys[-1]
            answers[k] = {"type": "choice", "choice": pick, "probabilities": {x: 1 / len(keys) for x in keys}}
    r2 = tasks.second_round({"answers": answers}, body, plans, max_options)
    return {"round1": expanded["questions"], "round2": None if r2 is None else r2}


def snapshot():
    return [built(b) for b in REQUESTS] + [built(REQUESTS[0], 10)]


def test_requests_without_list_fields_build_the_same_questions():
    assert snapshot() == json.loads(SNAPSHOT.read_text(encoding="utf-8"))


if __name__ == "__main__" and sys.argv[1:] == ["--write"]:
    SNAPSHOT.write_text(json.dumps(snapshot(), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {SNAPSHOT}")
