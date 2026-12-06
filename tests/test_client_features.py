"""basal.client and what basal 3.0 servers add, per call: trace=True (each answer with its trace), errors="per_question"
(an invalid question answers a QuestionError, the others are answered), files= (media as multipart/form-data parts:
paths, bytes, binary files, (file, content type)), through basal-serve's app on stub engines; and that without them a
call sends and returns what it did before."""
import asyncio
import base64
import io
import json

import httpx
import pytest
from test_media import png
from test_multipart import MediaApp

from basal import client as C
from basal.client import AsyncBasal, Basal, InvalidRequest, QuestionError
from basal.request import multipart_body
from basal.server import http_app
from tests.test_http_status import AppServer, Engine

STATE = "Invoice 1240 PLN, due 14 days after delivery."
RECEIPT = {"q": C.yes_no("Is there a receipt in the picture?")}


def on_app(srv, fn, mode="fast", **kw):
    async def go():
        worker = asyncio.get_running_loop().create_task(srv.worker())
        try:
            async with AsyncBasal("http://basal", http=httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=http_app(srv, mode)), base_url="http://basal"), **kw) as b:
                return await fn(b)
        finally:
            worker.cancel()
    return asyncio.run(go())


def without_trace(a):
    return {k: v for k, v in a.items() if k != "trace"}


def recording(reply=None, statuses=()):
    """A Basal on a MockTransport: the requests it sent (httpx.Request, body read), and the given statuses (then 200
    with reply, else an answer {"n": name} per question) as responses."""
    sent, statuses = [], list(statuses)

    def handler(request):
        request.read()
        sent.append(request)
        if statuses:
            return httpx.Response(statuses.pop(0), json={"error": "busy"})
        if reply is not None:
            return httpx.Response(200, json=reply)
        body = json.loads(request.content) if request.headers["content-type"] == "application/json" else \
            multipart_body(request.content, request.headers["content-type"])
        return httpx.Response(200, json={"model": "m", "usage": {}, "answers": {n: {"n": n} for n in body["questions"]}})
    return sent, Basal("http://basal", http=httpx.Client(transport=httpx.MockTransport(handler)), backoff=0)


# defaults

def test_without_the_new_fields_a_call_sends_and_returns_what_it_did_before():
    sent, b = recording()
    answers = b.decide(STATE, {"a": C.yes_no("Late?")})
    one = b.yes_no(STATE, "Late?")
    for r in sent:
        assert r.headers["content-type"] == "application/json"
        assert set(json.loads(r.content)) == {"state", "questions"}
    assert type(answers) is dict and type(answers["a"]) is dict and answers == {"a": {"n": "a"}}
    assert type(one) is dict and one == {"n": "q"}


def test_an_error_shaped_answer_is_a_question_error_only_when_asked_for():
    reply = {"model": "m", "usage": {}, "answers": {"x": {"error": "bad", "code": "INVALID_REQUEST"}}}
    _, b = recording(reply)
    assert type(b.decide(STATE, {"x": C.yes_no("?")})["x"]) is dict
    assert isinstance(b.decide(STATE, {"x": C.yes_no("?")}, errors="per_question")["x"], QuestionError)


# trace

def test_trace_gives_each_answer_its_trace_and_the_answers_are_those_without_it():
    async def go(b):
        plain = await b.decide(STATE, {"dept": C.choice("Which?", ["a", "b"]), "late": C.yes_no("Late?")})
        traced = await b.decide(STATE, {"dept": C.choice("Which?", ["a", "b"]), "late": C.yes_no("Late?")}, trace=True)
        one = await b.yes_no(STATE, "Late?", trace=True)
        return plain, traced, one
    plain, traced, one = on_app(AppServer(Engine()), go)
    assert {k: without_trace(a) for k, a in traced.items()} == plain
    for name, a in traced.items():
        assert a["trace"]["action"] == "answer" and a["trace"]["chosen"] == a.get("choice", "true")
        assert a["trace"]["probabilities"] == a["probabilities"] and a["trace"]["reason"]
    assert without_trace(one) == plain["late"] and one["trace"] == traced["late"]["trace"]


def test_a_question_skipped_by_ask_if_answers_none_and_request_has_its_trace():
    qs = {"dept": C.choice("Which?", ["a", "b"]), "pay": dict(C.yes_no("Pay?"), ask_if={"dept": ["b"]})}

    async def go(b):
        return (await b.decide(STATE, qs, trace=True),
                await b.request({"state": STATE, "questions": qs, "trace": True}))
    answers, whole = on_app(AppServer(Engine()), go)
    assert answers["pay"] is None and answers["dept"]["trace"] == whole["trace"]["dept"]
    assert whole["trace"]["pay"]["action"] == "skip" and "trace" not in whole["answers"]["dept"]


# errors per question

def test_errors_per_question_answers_an_invalid_question_with_a_question_error():
    qs = {"dept": C.choice("Which?", ["a", "b"]), "x": {"type": "colour", "instructions": "?"}}

    async def go(b):
        try:
            await b.decide(STATE, qs)
        except InvalidRequest as e:
            whole = str(e)
        answers = await b.decide(STATE, qs, errors="per_question")
        traced = await b.decide(STATE, qs, errors="per_question", trace=True)
        one = await b.choice(STATE, "Which?", {"a": "A"}, errors="per_question")
        return whole, answers, traced, one, await b.decide(STATE, {"dept": qs["dept"]})
    whole, answers, traced, one, alone = on_app(AppServer(Engine()), go)
    assert "unknown type 'colour'" in whole  # (without it the whole call fails, as before)
    x = answers["x"]
    assert isinstance(x, QuestionError) and isinstance(x, dict) and x.code == "INVALID_REQUEST"
    assert x.message == x["error"] == "question 'x': unknown type 'colour'" and set(x) == {"error", "code"}
    assert answers["dept"] == alone["dept"] and not isinstance(answers["dept"], QuestionError)
    assert isinstance(traced["x"], QuestionError) and traced["x"]["trace"]["action"] == "error"
    assert isinstance(one, QuestionError) and "1 options" in one.message


def test_a_question_error_is_an_answer_so_fail_open_does_not_see_it():
    seen = []
    _, b = recording({"model": "m", "usage": {}, "answers": {"x": {"error": "bad", "code": "INVALID_REQUEST"}}})
    b.fail_open = lambda e, qs: seen.append(e) or {}
    assert isinstance(b.decide(STATE, {"x": C.yes_no("?")}, errors="per_question")["x"], QuestionError) and not seen


# files: media as multipart/form-data

def image():
    return base64.b64decode(png())


def test_files_are_answered_as_the_same_request_with_base64_media(tmp_path):
    data = image()
    path = tmp_path / "receipt.png"
    path.write_bytes(data)
    as_json = [{"type": "image", "data": base64.b64encode(data).decode()}]

    async def go(b):
        out = [await b.decide("", RECEIPT, media=as_json)]
        for files in ([path], [str(path)], [data], [io.BytesIO(data)], [(data, "image/png")]):
            out.append(await b.decide("", RECEIPT, files=files))
        return out
    srv = MediaApp()
    first, *rest = on_app(srv, go, mode="eager")
    assert first["q"]["type"] == "noul" and all(r == first for r in rest)
    assert len(srv.calls) == 6 and all(c == srv.calls[0] for c in srv.calls)  # (the same prompt and image each time)


def test_request_takes_files_and_media_parts_follow_the_jsons_media():
    data = image()

    async def go(b):
        return await b.request({"state": "", "questions": RECEIPT,
                                "media": [{"type": "image", "data": base64.b64encode(data).decode()}]},
                               files=[data, data])
    r = on_app(MediaApp(), go, mode="eager")
    assert r["usage"]["media"]["images"] == 3


def test_the_parts_sent_and_a_retry_sends_the_same_bytes():
    sent, b = recording(statuses=(503,))
    b.retries = 1
    f = io.BytesIO(b"\x89PNG\r\n\x1a\nrest")
    f.name = "/some/where/photo.png"
    b.decide(STATE, {"a": C.yes_no("Receipt?")}, files=[f, (b"RIFF\0\0\0\0WAVEfmt ", "audio/x-wav")], lang="en")
    assert len(sent) == 2 and sent[0].content != sent[1].content  # (a new boundary for each attempt)
    bodies = [multipart_body(r.content, r.headers["content-type"]) for r in sent]
    assert bodies[0] == bodies[1]
    assert {k: v for k, v in bodies[0].items() if k != "media"} == {"state": STATE, "lang": "en",
                                                                      "questions": {"a": C.yes_no("Receipt?")}}
    assert [m["type"] for m in bodies[0]["media"]] == ["image", "audio"]
    assert base64.b64decode(bodies[0]["media"][0]["data"]) == b"\x89PNG\r\n\x1a\nrest"
    assert b'filename="photo.png"' in sent[0].content and b"Content-Type: audio/x-wav" in sent[0].content


@pytest.mark.parametrize("head,ctype", [
    (b"\x89PNG\r\n\x1a\n", "image/png"), (b"\xff\xd8\xff\xe0", "image/jpeg"), (b"GIF89a", "image/gif"),
    (b"RIFF\0\0\0\0WEBPVP8 ", "image/webp"), (b"BM", "image/bmp"), (b"II*\0", "image/tiff"),
    (b"RIFF\0\0\0\0WAVEfmt ", "audio/wav"), (b"fLaC", "audio/flac"), (b"OggS", "audio/ogg"), (b"ID3\x04", "audio/mpeg"),
    (b"\xff\xfb\x90", "audio/mpeg")])
def test_the_type_of_bytes_without_a_name(head, ctype):
    assert C.media_type(None, head + b"\0" * 16) == ctype


@pytest.mark.parametrize("brand,ctype", [("avif", "image/avif"), ("avis", "image/avif"), ("heic", "image/heic"),
                                         ("heix", "image/heic"), ("mif1", "image/heif"), ("isom", None)])
def test_avif_and_heif_bytes_without_a_name(brand, ctype):
    """An AVIF or HEIF image (an ISO base media file: the major brand of its "ftyp" box) sent as bytes, which the
    server takes, raised "its type is not known"; an MP4 video's brand (isom) is still unknown."""
    assert C.media_type(None, b"\0\0\0\x1cftyp" + brand.encode() + b"\0" * 16) == ctype
    assert C.media_type(None, b"\0\0\0\x1cjunk" + brand.encode() + b"\0" * 16) is None


def test_the_type_from_a_file_name_comes_first():
    assert C.media_type("clip.mp3", b"\x89PNG\r\n\x1a\n") == "audio/mpeg"
    assert C.media_type("notes.txt", b"\x89PNG\r\n\x1a\n") == "image/png"  # (a name that is no media type: the bytes)


@pytest.mark.parametrize("files,error,said", [
    ([b"just some bytes"], ValueError, "its type is not known"),
    ([io.StringIO("text")], TypeError, "binary mode"),
    ([42], TypeError, "a path, bytes"),
    ([(b"x", "image/png", "extra")], TypeError, "a tuple is"),
    (b"\x89PNG\r\n\x1a\n", TypeError, "a list of files"),
    (["/no/such/file.png"], FileNotFoundError, "file.png"),
])
def test_files_that_cannot_be_sent_raise_before_any_request(files, error, said):
    sent, b = recording()
    b.fail_open = lambda e, qs: {}
    with pytest.raises(error, match=said):
        b.decide(STATE, {"a": C.yes_no("Receipt?")}, files=files)
    assert sent == []


def test_no_files_is_a_json_request():
    sent, b = recording()
    b.decide(STATE, {"a": C.yes_no("Late?")}, files=[])
    assert sent[0].headers["content-type"] == "application/json"
