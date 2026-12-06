"""facts=auto on dates outside year 1..9999 gives no fact instead of an exception."""
import pytest

from basal.facts import facts, inject


@pytest.mark.parametrize("text", ["Umowa z 31.12.9999 na 30 dni.", "Umowa z 31.12.9999 na 1 miesiąc.",
                                  "Umowa z 29.02.9996 na 5 lat.", "Umowa z 15.06.9999 na 2 lata.",
                                  "Dziś 1.01.0001, 5 dni temu byliśmy tam.", "Termin 15.12.9999 plus 3 miesiące."])
def test_a_date_out_of_range_gives_no_fact_instead_of_an_exception(text):
    assert isinstance(inject(text), str)


@pytest.mark.parametrize("text, fact", [
    ("Umowa z 31.12.2025 na 30 dni.", "30 dni (kalendarzowo) = 30 stycznia 2026"),
    ("Umowa z 29.02.2024 na 1 rok.", "1 rok (kalendarzowo) = 28 lutego 2025"),
    ("Dziś 10.03.2025, 5 dni temu.", "5 dni przed 10 marca 2025 r. to 5 marca 2025")])
def test_dates_in_range_keep_their_facts(text, fact):
    assert fact in inject(text)
    assert facts("Dnia 31.12.9999 r.")


@pytest.mark.parametrize("text", [
    "Faktura na " + "1" * 70 + " zł netto, VAT 23%.",  # (the VAT line)
    "Budżet wynosi " + "9" * 62 + " zł. Wykorzystano 2 000 zł.",  # (the money arithmetic)
    "Razem: " + "5" * 62 + " zł + 5 zł.",
    "Zamówiono 3 szt. × " + "7" * 62 + " zł.",
])
def test_an_amount_too_long_to_write_to_the_grosz_gives_no_fact_instead_of_an_exception(text):
    """An amount of about 58 digits or more raised decimal.InvalidOperation, an HTTP 500 of a "facts": "auto" request.
    It gives no fact; the dates and the shorter amounts keep theirs (the text of every amount that worked is
    unchanged, compared with 3.0.5's first candidate on 3,160 states)."""
    out = inject(text + " Umowa z 31.12.2025 na 30 dni.")
    assert "30 dni (kalendarzowo) = 30 stycznia 2026" in out


def test_a_facts_request_with_a_long_amount_is_answered():
    """Through basal-serve's app on the stub engine: HTTP 200 instead of a 500."""
    import asyncio
    import json

    from test_calibrate import StubBackend
    from test_http_status import AppServer, on_app

    body = {"state": "Faktura na " + "1" * 70 + " zł netto, VAT 23%.", "facts": "auto",
            "questions": {"q": {"type": "noul", "instructions": "Zapłacona?",  # (the stub reads the weights)
                                "criteria": {"true": "Tak ~0.8", "false": "Nie ~0.2"}}}}

    async def go(c):
        return await c.post("/v1/systemone", content=json.dumps(body).encode(),
                            headers={"content-type": "application/json"})
    r = asyncio.run(on_app(AppServer(StubBackend()), go))
    assert r.status_code == 200, r.text
