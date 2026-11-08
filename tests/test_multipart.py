"""POST /v1/systemone as multipart/form-data (3.0): a "request" part (the JSON request) and "media" parts (images,
audio) read into the same media items as base64 in JSON, so the answer, every media check and limit, and the decision
log key are those of the JSON request; malformed bodies answer 422 with what is wrong; /v1/decisions refuses it;
basal-router passes it on. Bodies built by httpx's own multipart encoder, through basal-serve's app."""
import asyncio
import base64
import io
import json

import httpx
import pytest
from starlette.testclient import TestClient
from test_media import MediaServer, png

from basal import router as R
from basal.request import RequestError, multipart_body, read_multipart
from basal.server import http_app

Q = {"q": {"type": "noul", "instructions": "Is there a receipt in the picture?"}}


class Log:
    def __init__(self):
        self.lines = []

    def write(self, text):
        self.lines.append(text)


class MediaApp(MediaServer):
    """MediaServer behind basal-serve's app (the attributes the app and its worker read)."""

    def __init__(self, pos_probs=(0.8, 0.2)):
        super().__init__(list(pos_probs))
        self.max_batch, self.wait, self.long_tokens = 8, 0.0, None
        self.context, self.overflow, self.trunc_head = (8192, "model context"), "refuse", 1 / 3
        self.cal, self.cal_mismatch, self.temps = {}, None, {}
        self.queue = asyncio.Queue()


def call(srv, *posts):
    """Each post: (path, kwargs of httpx's post) -> the responses."""
    async def go():
        worker = asyncio.get_running_loop().create_task(srv.worker())
        try:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=http_app(srv, "eager")),
                                         base_url="http://basal") as c:
                return [await c.post(path, **kw) for path, kw in posts]
        finally:
            worker.cancel()
    return asyncio.run(go())


def parts(request, *media, request_type="application/json"):
    """httpx files: the request part, then one media part per (bytes, content type)."""
    out = [("request", (None, json.dumps(request).encode(), request_type))]
    out += [("media", (f"f{i}", data, ctype)) for i, (data, ctype) in enumerate(media)]
    return {"files": out}


def image():
    return base64.b64decode(png())


def gif(frames=3):
    from PIL import Image
    ims = [Image.new("RGB", (16, 16), c) for c in [(255, 0, 0), (0, 255, 0), (0, 0, 255)][:frames]]
    b = io.BytesIO()
    ims[0].save(b, "GIF", save_all=True, append_images=ims[1:], duration=100, loop=0)
    return b.getvalue()


def without_latency(r):
    d = r.json()
    d["usage"].pop("latency_ms", None)
    return d


def test_a_multipart_image_is_answered_as_the_same_request_in_json():
    data = image()
    as_json = {"state": "", "lang": "en", "media": [{"type": "image", "data": base64.b64encode(data).decode()}],
               "questions": Q}
    a, b = MediaApp(), MediaApp()
    a.log, b.log = Log(), Log()
    (j,) = call(a, ("/v1/systemone", {"json": as_json}))
    (m,) = call(b, ("/v1/systemone", parts({"state": "", "lang": "en", "questions": Q}, (data, "image/png"))))
    assert j.status_code == m.status_code == 200 and without_latency(m) == without_latency(j)
    assert a.calls == b.calls  # (the engine got the same prompt, image and soft tokens)
    key = [json.loads(x.log.lines[0])["request_sha256"] for x in (a, b)]
    assert key[0] == key[1]  # (the decision log key of the JSON request)


def test_media_parts_follow_the_jsons_media_in_order_and_audio_parts_too():
    first = base64.b64encode(image()).decode()
    body = multipart_body(*encoded(parts({"state": "s", "media": [{"type": "image", "data": first}], "questions": Q},
                                         (b"IMG", "image/jpeg"), (b"WAV", "audio/wav"))))
    assert [m["type"] for m in body["media"]] == ["image", "image", "audio"]
    assert body["media"][0]["data"] == first and base64.b64decode(body["media"][2]["data"]) == b"WAV"


def encoded(kw):
    """(body bytes, Content-Type) of an httpx multipart request."""
    req = httpx.Request("POST", "http://basal/v1/systemone", **kw)
    return req.read(), req.headers["content-type"]


def test_the_image_checks_hold_for_parts():
    """An animated image and bytes that are no image answer the 422 of the same request in base64."""
    for data, said in ((gif(), "animated"), (b"not an image", "image")):
        as_json = {"state": "", "media": [{"type": "image", "data": base64.b64encode(data).decode()}], "questions": Q}
        (j,) = call(MediaApp(), ("/v1/systemone", {"json": as_json}))
        (m,) = call(MediaApp(), ("/v1/systemone", parts({"state": "", "questions": Q}, (data, "image/gif"))))
        assert j.status_code == m.status_code == 422 and m.json()["error"] == j.json()["error"]
        assert said in m.json()["error"]


def test_more_media_than_a_request_holds():
    (r,) = call(MediaApp(), ("/v1/systemone", parts({"state": "", "questions": Q}, *[(image(), "image/png")] * 9)))
    assert r.status_code == 422 and "at most 8" in r.json()["error"]


def test_the_body_limit_applies_before_the_parts_are_read():
    srv = MediaApp()
    srv.max_body = 1000
    (r,) = call(srv, ("/v1/systemone", parts({"state": "", "questions": Q}, (b"x" * 2000, "image/png"))))
    assert r.status_code == 413 and r.json()["code"] == "PAYLOAD_TOO_LARGE" and srv.calls == []


@pytest.mark.parametrize("kw,said", [
    ({"files": [("media", ("a", b"x", "image/png"))]}, 'needs a part named "request"'),
    ({"files": [("request", (None, b"[1]", "application/json"))]}, "must be a JSON object"),
    ({"files": [("request", (None, b"{", "application/json"))]}, "not valid JSON"),
    ({"files": [("request", (None, b"{}", "image/png"))]}, "the request as JSON"),
    ({"files": [("request", (None, b"{}", "application/json")), ("request", (None, b"{}", "application/json"))]},
     'one part named "request"'),
    ({"files": [("request", (None, b"{}", "application/json")), ("file", ("a", b"x", "image/png"))]},
     'not \'file\''),
    ({"files": [("request", (None, json.dumps({"state": "", "questions": Q}).encode(), "application/json")),
                ("media", ("a.txt", b"x", "text/plain"))]}, "image/... or audio/..."),
    ({"files": [("request", (None, json.dumps({"state": "", "images": ["x"], "questions": Q}).encode(),
                             "application/json")), ("media", ("a", b"x", "image/png"))]}, "media or images"),
])
def test_a_malformed_multipart_request_says_what_is_wrong(kw, said):
    (r,) = call(MediaApp(), ("/v1/systemone", kw))
    assert r.status_code == 422 and said in r.json()["error"], r.text


@pytest.mark.parametrize("raw,ctype,said", [
    (b"--b\r\nX: y\r\n\r\nz\r\n--b--", "multipart/form-data", "needs a boundary"),
    (b"no parts here", "multipart/form-data; boundary=b", "no part"),
    (b"--b\r\nContent-Disposition: form-data; name=\"request\"\r\n\r\n{}", "multipart/form-data; boundary=b",
     "no closing boundary"),
    (b"--b\r\nContent-Disposition: form-data; name=\"request\"\r\n{}\r\n--b--", "multipart/form-data; boundary=b",
     "no blank line"),
    (b"--b\r\nContent-Disposition: attachment\r\n\r\n{}\r\n--b--", "multipart/form-data; boundary=b",
     "form-data"),
])
def test_the_reader_refuses_what_is_no_multipart_body(raw, ctype, said):
    with pytest.raises(RequestError, match=said):
        read_multipart(raw, ctype)


def test_the_reader_takes_a_preamble_quoted_names_and_binary_data():
    data = bytes(range(256)) * 4 + b"\r\n--notb\r\n"
    raw = (b"preamble\r\n--XyZ\r\nContent-Disposition: form-data; name=\"request\"\r\n\r\n{\"a\": 1}\r\n"
           b"--XyZ\r\ncontent-disposition: form-data; name=media; filename=\"p q.png\"\r\nContent-Type: image/png\r\n"
           b"\r\n" + data + b"\r\n--XyZ--\r\nepilogue")
    got = read_multipart(raw, 'multipart/form-data; boundary="XyZ"')
    assert got == [("request", None, b'{"a": 1}'), ("media", "image/png", data)]


def test_decisions_refuses_multipart():
    (r,) = call(MediaApp(), ("/v1/decisions", parts({"input": "x", "questions": []})))
    assert r.status_code == 400 and "/v1/systemone" in r.json()["error"]["message"]


def test_the_router_passes_a_multipart_body_on_as_it_came():
    seen = []

    def handler(req):
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        seen.append((req.headers["content-type"], req.content))
        return httpx.Response(200, json={"answers": {"q": {"type": "noul", "noul": 0.8}}})
    rt = R.Router(["http://a"], transport=httpx.MockTransport(handler), escalate=["http://big"], below=0.9)
    raw, ctype = encoded(parts({"state": "", "questions": Q}, (image(), "image/png")))
    with TestClient(R.app(rt, poll_s=60)) as c:
        asyncio.run(rt.poll())
        r = c.post("/v1/systemone", content=raw, headers={"content-type": ctype})
    assert r.status_code == 200 and seen == [(ctype, raw)]  # (by load, no cascade: the router reads no parts)


def test_the_response_cache_keys_a_multipart_request_by_its_parts():
    """--response-cache-mb: the same multipart bytes again are a hit, and so is the same request with another boundary
    (httpx picks one at random for each request), as it reads into the same request (tests/test_response_cache.py)."""
    from basal.response_cache import ResponseCache
    srv = MediaApp()
    srv.response_cache = ResponseCache(2**20, 600, "test")
    raw, ctype = encoded(parts({"state": "", "questions": Q}, (image(), "image/png")))
    other, ctype2 = encoded(parts({"state": "", "questions": Q}, (image(), "image/png")))
    send = {"content": raw, "headers": {"content-type": ctype}}
    a, b, c = call(srv, ("/v1/systemone", send), ("/v1/systemone", send),
                   ("/v1/systemone", {"content": other, "headers": {"content-type": ctype2}}))
    assert ctype != ctype2  # (two boundaries)
    assert [x.headers["x-basal-cache"] for x in (a, b, c)] == ["miss", "hit", "hit"]
    assert b.content == a.content == c.content and len(srv.calls) == 1
