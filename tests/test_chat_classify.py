"""--chat-classify on: POST /v1/chat/completions answers an LLM gateway's "pick 1..n or 0" prompt with one choice
decision: the numbered list becomes the options (0 when the prompt says so), the last user message the state, and the
reply is the chosen number in a chat completion (logprobs from the calibrated probabilities); everything else a chat
endpoint takes is refused in OpenAI's error shape. Through basal-serve's app on the stub engine (the probabilities are
the weights written in the options, "... ~0.7")."""
import asyncio
import math
import re

import pytest
from test_calibrate import StubBackend
from test_http_status import AppServer, on_app

from basal import chat

SYSTEM = ("You route support messages. Categories:\n1. Billing ~0.6\n2. Shipping ~0.3\n3. Technical problem ~0.1\n"
          "Answer with the number of the category only, or 0 if none fits.")
USER = "I was charged twice for my order."


class Backend(StubBackend):
    """The stub engine: an option's probability is the weight written at its end ("... ~0.6"); an option without one
    (the added "none" option) weighs 0.05."""

    def run_shared(self, groups, policy=None):
        out = []
        for prompts, lids in groups:
            res = []
            for p, ids in zip(prompts, lids):
                opts = re.findall(r"^[A-J]\. (.*)$", "".join(map(chr, p)), re.M)[-len(ids):]
                w = [float(m.group(1)) if (m := re.search(r"~([0-9.]+)$", o)) else 0.05 for o in opts]
                res.append([x / sum(w) for x in w])
            out.append(res)
        return out


def server(on=True, **kw):
    srv = AppServer(Backend())
    srv.chat_classify = on
    for k, v in kw.items():
        setattr(srv, k, v)
    return srv


def post(srv, body):
    async def go(c):
        return await c.post("/v1/chat/completions", json=body)
    return asyncio.run(on_app(srv, go))


def chat_body(system=SYSTEM, user=USER, **kw):
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    return {"model": "gpt-4o-mini", "messages": msgs, "temperature": 0, "max_tokens": 1, **kw}


def test_a_gateway_prompt_is_answered_with_the_number():
    r = post(server(), chat_body())
    assert r.status_code == 200, r.text
    c = r.json()
    assert c["object"] == "chat.completion" and c["id"].startswith("chatcmpl-") and c["model"] == "basal-test"
    (choice,) = c["choices"]
    assert choice["message"] == {"role": "assistant", "content": "1"} and choice["finish_reason"] == "stop"
    assert choice["logprobs"] is None
    b = c["basal"]
    assert b["options"] == {"1": "Billing ~0.6", "2": "Shipping ~0.3", "3": "Technical problem ~0.1",
                            "0": "None of the options"}
    assert set(b["probabilities"]) == {"1", "2", "3", "0"} and b["confidence"] == max(b["probabilities"].values())
    assert c["usage"]["completion_tokens"] == 1 and c["usage"]["total_tokens"] == c["usage"]["prompt_tokens"] + 1


def test_it_is_the_choice_question_it_stands_for():
    """The reply's probabilities are those of the same choice question asked on /v1/systemone."""
    srv = server()
    s1, crit = chat.to_systemone(chat_body())

    async def go(c):
        return (await c.post("/v1/chat/completions", json=chat_body())).json(), \
            (await c.post("/v1/systemone", json=s1)).json()
    reply, direct = asyncio.run(on_app(srv, go))
    assert reply["basal"]["probabilities"] == direct["answers"]["pick"]["probabilities"]
    assert reply["choices"][0]["message"]["content"] == direct["answers"]["pick"]["choice"]


def test_logprobs_are_the_logs_of_the_probabilities():
    c = post(server(), chat_body(logprobs=True, top_logprobs=2)).json()
    lp = c["choices"][0]["logprobs"]["content"][0]
    p = c["basal"]["probabilities"]
    assert lp["token"] == "1" and lp["logprob"] == pytest.approx(math.log(p["1"])) and lp["bytes"] == [49]
    assert [t["token"] for t in lp["top_logprobs"]] == ["1", "2"]


@pytest.mark.parametrize("system,user,keys,none", [
    (SYSTEM, USER, ["1", "2", "3", "0"], "None of the options"),
    ("Pick one:\n1) cat\n2) dog\nReply with the digit.", "A tabby.", ["1", "2"], None),  # (no 0 named)
    ("0. nothing fits\n1. cat\n2. dog", "x", ["1", "2", "0"], "nothing fits"),
    ("[1] cat\n\n[2] dog\n\n[3] bird\nIf no option applies, answer 0.", "x", ["1", "2", "3", "0"], "None of the options"),
    ("", "Classify the text.\n1 - spam\n2 - ham\nText: buy now", ["1", "2"], None),
    ("Kategorie:\n1. Reklamacja\n2. Pytanie\nOdpowiedz cyfrą, a jeśli żadna nie pasuje, odpowiedz 0.", "Gdzie paczka?",
     ["1", "2", "0"], "Żadna z opcji"),
])
def test_the_options_of_a_prompt(system, user, keys, none):
    s1, crit = chat.to_systemone(chat_body(system=system, user=user))
    assert list(crit) == keys and crit.get("0") == none
    q = s1["questions"]["pick"]
    assert s1["state"] == user and q["type"] == "choice" and q["criteria"] == crit


@pytest.mark.parametrize("ask", [123, "none", [True], True])
def test_a_basal_field_that_is_no_object_is_refused(ask):
    """"basal": 123 (or a list, a string) was ignored, so a request that meant to set "none" was answered without it."""
    r = post(server(), chat_body(basal=ask))
    assert r.status_code == 400 and '"basal" must be an object' in r.json()["error"]["message"]
    assert post(server(), chat_body(basal=None)).status_code == 200  # (null: as without it)


def test_the_state_is_the_last_user_message():
    """Not a bug: with several user messages (and no other role between them) the text classified is the last one,
    as docs/API.md says ("The state is the last user message"); the earlier ones are context a template may carry."""
    body = chat_body()
    body["messages"].insert(1, {"role": "user", "content": "An earlier message, not the one to classify."})
    sys_one, _ = chat.to_systemone(body)
    assert sys_one["state"] == USER and "earlier" not in sys_one["state"]


def test_none_can_be_set_by_the_request():
    _, crit = chat.to_systemone(chat_body(basal={"none": False}))
    assert "0" not in crit
    _, crit = chat.to_systemone(chat_body(system="1. a\n2. b", basal={"none": True}))
    assert list(crit) == ["1", "2", "0"]


@pytest.mark.parametrize("said", [
    "Rate from 0 to 10 how much it is about the mother.",  # ("other" inside "mother")
    "Use 0 indexing at the beginning.",                    # ("inn" inside "beginning")
    "Innovation score 0 means low.",                       # ("Inn" at the start of an English word)
    "Press the brake when the gauge shows 0.",             # ("brak" inside "brake")
    "Nonetheless, rows start at 0.",                       # ("none" inside "Nonetheless")
])
def test_none_words_inside_other_words_add_no_0_option(said):
    assert chat.ZERO.search(said) is None
    _, crit = chat.to_systemone(chat_body(system="Pick one.\n1. a\n2. b\n" + said))
    assert "0" not in crit


@pytest.mark.parametrize("said", ["Answer 0 if none fits.", "0 = other", "Or 0 for others.", "0 when nothing applies.",
                                  "Jeśli żadna nie pasuje, odpowiedz 0.", "0 oznacza brak.", "0 – inne",
                                  "Gdy nic nie pasuje, odpowiedz 0.", "If no category applies, answer 0."])
def test_the_none_phrases_still_add_the_0_option(said):
    _, crit = chat.to_systemone(chat_body(system="Pick one.\n1. a\n2. b\n" + said))
    assert list(crit) == ["1", "2", "0"]


def test_a_numbered_list_in_the_text_is_not_read_when_the_system_has_the_options():
    s1, crit = chat.to_systemone(chat_body(system="1. late delivery\n2. double charge\n3. other",
                                           user="1. my order is late\n2. I was charged twice"))
    assert crit == {"1": "late delivery", "2": "double charge", "3": "other"}
    assert s1["state"] == "1. my order is late\n2. I was charged twice"


def test_a_user_message_with_two_numbered_lists_is_refused():
    """Without a list in the system messages the user message's list is the options; a user message with two lists
    (the template's and one in the text it classifies) is refused, not read by its first or last list."""
    user = "Text:\n1. my order is late\n2. I was charged twice\n\nCategories:\n1. Billing\n2. Shipping\n3. Other"
    r = post(server(), {"model": "m", "messages": [{"role": "user", "content": user}]})
    assert r.status_code == 400 and "2 numbered lists" in r.json()["error"]["message"]
    assert r.json()["error"]["param"] == "messages"
    _, crit = chat.to_systemone(chat_body(system="", user="Categories:\n1. Billing\n2. Shipping\nText: where is it?"))
    assert list(crit) == ["1", "2"]  # (one list: read as before)


# The list item pattern before its text was matched greedily and stripped in lists() (same items, quadratic cost).
OLD_ITEM = re.compile(r"^\s*(?:\[(\d{1,3})\]|\(?(\d{1,3})\s*[.):\-–]|(\d{1,3})\s*=)\s*(\S.*?)\s*$")


def _item(pattern, line, strip):
    m = pattern.match(line)
    return m and (m.groups()[:3], m.group(4).rstrip() if strip else m.group(4))


def test_a_list_item_reads_as_before():
    """Every line gives the same number and text as before, also with any trailing whitespace (every character that
    re's \\s matches is one str.rstrip strips)."""
    import random
    rnd = random.Random(0)
    spaces = [c for c in map(chr, range(0x3000 + 1)) if re.match(r"\s", c)] + ["　", "\r"]
    assert all(c.isspace() for c in spaces)
    alphabet = list("0123 .):-–=[]()abZ\t\r") + ["10", "255", "1000", " ", " ", "　", "  "]
    lines = ["".join(rnd.choice(alphabet) for _ in range(rnd.randint(0, 24))) for _ in range(30_000)]
    lines += [f"{n}{sep}{t}{tail}" for n in ("1", "(2", "[3]", "12", "0") for sep in (".", ")", ":", " -", " –", " =", "")
              for t in ("cat", "a b", "x  y", "") for tail in ("", " ", "\t", "\r", "  ", "　")]
    lines += [f"1. a{c}b{c}" for c in spaces]
    for line in lines:
        assert _item(chat.ITEM, line, True) == _item(OLD_ITEM, line, False), repr(line)


@pytest.mark.parametrize("line", ["1. a{}b", "1. a{}", "1.{}b", "{}1. a"])
def test_a_long_list_line_is_read_in_linear_time(line):
    """A list line with a long run of spaces is read in linear time (16 x the line, far less than 16 x 16 x the time;
    a run of 20 000 spaces took 0.7 s before, up to three times per message, with the event loop held)."""
    import time

    def best(text, reps):
        out = float("inf")
        for _ in range(reps):
            t = time.perf_counter()
            chat.lists(text + "\n2. b")
            out = min(out, time.perf_counter() - t)
        return out
    small, large = (line.format(" " * n) for n in (2_500, 40_000))
    best(small, 1)
    ratio = best(large, 2) / max(best(small, 5), 1e-4)
    assert ratio < 64, f"{line!r}: 16 x the line took {ratio:.0f} x as long"


def test_n_null_is_the_default():
    r = post(server(), chat_body(n=None))
    assert r.status_code == 200 and r.json()["choices"][0]["message"]["content"] == "1"
    assert post(server(), chat_body(n=1)).status_code == 200


def test_a_zero_in_the_text_to_classify_is_no_none_option():
    _, crit = chat.to_systemone(chat_body(system="1. paid\n2. unpaid", user="Balance: 0, nothing is due."))
    assert "0" not in crit


@pytest.mark.parametrize("extra,param,said", [
    ({"stream": True}, "stream", "streaming"),
    ({"n": 2}, "n", "n must be 1"),
    ({"tools": [{"type": "function", "function": {"name": "x"}}]}, "tools", "tools are not supported"),
    ({"response_format": {"type": "json_object"}}, "response_format", "response_format"),
    ({"top_logprobs": 21, "logprobs": True}, "top_logprobs", "top_logprobs"),
    ({"basal": {"none": "yes"}}, "basal.none", "basal.none"),
])
def test_what_a_chat_endpoint_takes_but_this_one_refuses(extra, param, said):
    r = post(server(), chat_body(**extra))
    assert r.status_code == 400
    err = r.json()["error"]
    assert err["type"] == "invalid_request_error" and err["param"] == param and said in err["message"]


@pytest.mark.parametrize("messages,said", [
    ([{"role": "system", "content": SYSTEM}, {"role": "user", "content": USER}, {"role": "assistant", "content": "1"},
      {"role": "user", "content": USER}], "one classification turn"),
    ([{"role": "system", "content": SYSTEM}], "a user message"),
    ([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:x"}}]}], "only text parts"),
    ([{"role": "user", "content": "Is this spam? Answer yes or no."}], "no numbered list"),
    ([{"role": "user", "content": "1. only one option"}], "no numbered list"),
    ([{"role": "user", "content": "1. a\n3. b"}], "no numbered list"),
])
def test_a_request_that_is_no_classification_prompt(messages, said):
    r = post(server(), {"model": "m", "messages": messages})
    assert r.status_code == 400 and said in r.json()["error"]["message"]


def test_too_many_options_for_the_model():
    system = "\n".join(f"{i}. option {i}" for i in range(1, 12))
    r = post(server(), chat_body(system=system))  # (the stub model reads at most 10 options)
    assert r.status_code == 400 and "at most 10" in r.json()["error"]["message"]


def test_a_multipart_chat_request_is_refused_in_openai_shape():
    """Media as multipart parts are for /v1/systemone and /v1/basal: the chat endpoint takes JSON (400)."""
    srv = server()

    async def go(c):
        return await c.post("/v1/chat/completions", files=[("request", (None, b"{}", "application/json"))])
    r = asyncio.run(on_app(srv, go))
    assert r.status_code == 400 and r.json()["error"]["type"] == "invalid_request_error"
    assert "takes JSON" in r.json()["error"]["message"]


def test_a_chat_reply_is_never_a_cached_one():
    """--response-cache-mb leaves chat completions out: each reply has its own id and time, so the same request is
    decided again (and gets no x-basal-cache header)."""
    from basal.response_cache import ResponseCache
    srv = server(response_cache=ResponseCache(2**20, 600, "test"))

    async def go(c):
        return [await c.post("/v1/chat/completions", json=chat_body()) for _ in range(2)]
    a, b = asyncio.run(on_app(srv, go))
    assert a.status_code == b.status_code == 200 and "x-basal-cache" not in a.headers and "x-basal-cache" not in b.headers
    assert a.json()["id"] != b.json()["id"] and len(srv.response_cache.entries) == 0
    assert a.json()["choices"] == b.json()["choices"]


def test_off_by_default():
    r = post(server(on=False), chat_body())
    assert r.status_code in (404, 405)
    from basal.server import capabilities_payload, parser
    assert parser().parse_args([]).chat_classify == "off"
    assert "/v1/chat/completions" in capabilities_payload(server(), "fast")["endpoints"]
    assert "/v1/chat/completions" not in capabilities_payload(server(on=False), "fast")["endpoints"]


def test_the_openai_sdk_reads_the_reply():
    openai = pytest.importorskip("openai")
    import httpx
    srv = server()

    async def go():
        worker = asyncio.get_running_loop().create_task(srv.worker())
        try:
            from basal.server import http_app
            http = httpx.AsyncClient(transport=httpx.ASGITransport(app=http_app(srv, "fast")))
            client = openai.AsyncOpenAI(base_url="http://basal/v1", api_key="none", http_client=http)
            return await client.chat.completions.create(model="m", messages=chat_body()["messages"])
        finally:
            worker.cancel()
    reply = asyncio.run(go())
    assert reply.choices[0].message.content == "1"


def test_the_router_passes_a_chat_request_on():
    import httpx
    from starlette.testclient import TestClient

    from basal import router as R
    seen = []

    def handler(req):
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        seen.append(req.url.path)
        return httpx.Response(200, json={"object": "chat.completion", "choices": []})
    rt = R.Router(["http://a"], transport=httpx.MockTransport(handler), escalate=["http://big"], below=0.9)
    with TestClient(R.app(rt, poll_s=60)) as c:
        asyncio.run(rt.poll())
        r = c.post("/v1/chat/completions", json=chat_body())
    assert r.status_code == 200 and r.json()["object"] == "chat.completion" and seen == ["/v1/chat/completions"]


def test_the_router_routes_a_chat_request_by_the_text_it_classifies():
    """The routing key of a chat request is its last user message (its state), as /v1/decisions goes by its input: the
    same text goes to the same replica, and --prefix-affinity takes a grown text to the replica of its beginning."""
    import httpx
    from starlette.testclient import TestClient

    from basal import router as R
    assert R.chat_key(chat_body(user="  I was   charged twice. ")) == "I was charged twice."
    parts = {"messages": [{"role": "user", "content": "first"},
                          {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}]}
    assert R.chat_key(parts) == "a b" and R.chat_key({"messages": [{"role": "system", "content": "x"}]}) is None
    seen = []

    def handler(req):
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        seen.append(f"{req.url.scheme}://{req.url.host}")
        return httpx.Response(200, json={"object": "chat.completion", "choices": []})
    names = [f"http://r{i}" for i in range(4)]
    texts = [f"Customer {i}: my order {i * 7} never arrived and nobody answers my emails." for i in range(12)]
    rt = R.Router(names, transport=httpx.MockTransport(handler))
    with TestClient(R.app(rt, poll_s=60)) as c:
        asyncio.run(rt.poll())
        for _ in range(2):
            for t in texts:
                assert c.post("/v1/chat/completions", json=chat_body(user=t)).status_code == 200
    assert seen[:12] == seen[12:] and len(set(seen)) > 1  # (the same text, the same replica; texts spread)
    assert sum(n for (_, h), n in rt.routed.items() if h == "state") == 24
    seen.clear()
    long = "Ticket history: " + "the parcel was sent to the wrong depot and returned. " * 30
    rt = R.Router(names, transport=httpx.MockTransport(handler), prefix_affinity=True)
    with TestClient(R.app(rt, poll_s=60)) as c:
        asyncio.run(rt.poll())
        c.post("/v1/chat/completions", json=chat_body(user=long))
        c.post("/v1/chat/completions", json=chat_body(user=long + " Customer: where is it now?"))
    assert seen[0] == seen[1] and sum(n for (_, h), n in rt.routed.items() if h == "prefix") == 1


def test_said_zero_finds_what_the_zero_regex_finds():
    """said_zero (a 0 within 48 characters of a "none" word on its line, found by bisection) answers as ZERO.search,
    whose search held the event loop for about a second per MiB of "0 0 0 ..." (a table of zeros): on random texts of
    zeros, none words (inside other words too), line breaks, spaces, digits and case variants."""
    import random
    rnd = random.Random(5)
    pieces = ["0", "0", " ", " ", "\n", "x", "none", "NONE", "Nothing", "neither", "other", "others", "otherss",
              "mother", "not", "not  listed", "not\nany", "no", "no fruit fits", "no  x\tapplies", "żaden", "Żadna",
              "żadnych", "nic", "Nic", "brak", "braku", "brake", "inne", "Inny", "beginning", "innovation", ".", ",",
              "0.5", "0,5", "10", "01", "-", "=", "İ", "ı", "K", "\t", "a" * 30, " " * 45]
    hits = 0
    for _ in range(20000):
        text = "".join(rnd.choice(pieces) for _ in range(rnd.randint(1, 40)))
        want = chat.ZERO.search(text) is not None
        assert chat.said_zero(text) == want, repr(text)
        hits += want
    assert hits > 100, hits  # (texts where it is found, and many more where it is not)


def test_a_chat_body_is_converted_off_the_event_loop(monkeypatch):
    """--chat-classify: the body's walk and the search of its text for the options and "0 means none" run in a read
    thread, so a long text does not hold the event loop; the answer is the same."""
    import threading
    names, real = [], chat.to_systemone

    def to_systemone(*a, **k):
        names.append(threading.current_thread().name)
        return real(*a, **k)
    monkeypatch.setattr(chat, "to_systemone", to_systemone)
    r = post(server(), chat_body())
    assert r.status_code == 200 and r.json()["choices"][0]["message"]["content"] == "1", r.text
    assert names and all(n.startswith("basal-read") for n in names), names


def test_the_ui_counts_a_chat_classification_among_the_requests_it_has_seen():
    """SF-M-05: --chat-classify on with --ui on: each chat completion was counted in the page's totals but never
    recorded, so the page said "N of M requests seen" as if its ring had overflowed. It is recorded now."""
    import json

    import httpx

    from basal.server import http_app, parser
    from basal.ui import UI
    srv = server()
    a = parser().parse_args(["--ui", "on", "--chat-classify", "on"])
    u = UI(srv, a, "fast", vars(parser().parse_args([])))
    app = u.page(http_app(srv, "fast", ui=u))

    async def go():
        worker = asyncio.get_running_loop().create_task(srv.worker())
        try:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://basal") as c:
                assert (await c.post("/v1/chat/completions", json=chat_body())).status_code == 200
                return json.loads((await c.get("/ui/state")).content)["traffic"]
        finally:
            worker.cancel()
    traffic = asyncio.run(go())
    assert traffic["requests"] == traffic["seen"] == 1
    assert [e["endpoint"] for e in traffic["endpoints"]] == ["/v1/chat/completions"]
