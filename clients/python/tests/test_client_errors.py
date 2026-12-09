"""The Python client's errors name what happened: 401 / 403 an AuthError, a 503 of a server still starting (or a
router with no replica ready) NotReady, an out-of-memory 503 OutOfMemory; an OpenAI-style error body gives its
message (and type) as text. Both new classes are subclasses of the ones raised before (ServerError, OutOfMemory), so
existing handlers still catch them, and NotReady is retried as OutOfMemory is."""
import httpx
import pytest

from basal_sdk import client as C


def basal(responses, **kw):
    sent = []

    def handler(req):
        sent.append(req)
        status, body = responses[min(len(sent), len(responses)) - 1]
        return httpx.Response(status, json=body)
    return C.Basal("http://basal", http=httpx.Client(transport=httpx.MockTransport(handler)), **kw), sent


@pytest.mark.parametrize("status", [401, 403])
def test_auth_errors(status):
    b, _ = basal([(status, {"error": "missing or invalid API key", "code": "UNAUTHORIZED"})])
    with pytest.raises(C.AuthError) as e:
        b.yes_no("s", "Late?")
    assert isinstance(e.value, C.ServerError) and e.value.status == status
    assert str(e.value) == "missing or invalid API key"


def test_auth_error_in_the_openai_shape_gives_its_message():
    b, _ = basal([(401, {"error": {"message": "missing or invalid API key", "type": "authentication_error",
                                   "param": None, "code": "UNAUTHORIZED"}})])
    with pytest.raises(C.AuthError) as e:
        b.yes_no("s", "Late?")
    assert str(e.value) == "authentication_error: missing or invalid API key"


@pytest.mark.parametrize("body", [{"status": "starting"}, {"error": "no basal replica is ready"}])
def test_a_server_that_is_starting_is_not_ready_and_retried(body):
    ok = {"answers": {"q": {"type": "noul", "noul": 0.9}}}
    b, sent = basal([(503, body), (200, ok)], retries=1, backoff=0)
    assert b.yes_no("s", "Late?")["noul"] == 0.9 and len(sent) == 2
    b, _ = basal([(503, body)])
    with pytest.raises(C.NotReady) as e:
        b.yes_no("s", "Late?")
    assert isinstance(e.value, C.OutOfMemory) and e.value.status == 503


def test_out_of_memory_stays_out_of_memory():
    b, _ = basal([(503, {"error": "CUDA out of memory", "code": "OUT_OF_MEMORY"})])
    with pytest.raises(C.OutOfMemory) as e:
        b.yes_no("s", "Late?")
    assert not isinstance(e.value, C.NotReady) and str(e.value) == "CUDA out of memory"


@pytest.mark.parametrize("body, expected", [
    ({"error": {"message": "out of GPU memory: retry later, or send a shorter request or fewer questions; "
                           "the server's log has the details", "type": "server_error", "code": 503}}, C.OutOfMemory),
    ({"error": {"message": "CUDA out of memory", "type": "server_error", "code": 503}}, C.OutOfMemory),
    ({"error": {"message": "this server has 8 requests in flight, the most it takes at once (--max-requests 8); "
                           "retry later", "type": "server_error", "code": 503}}, C.NotReady),
    ({"error": {"message": "this router has 8 requests in flight, the most it takes at once (--max-requests 8); "
                           "retry later", "type": "server_error", "code": 503}}, C.NotReady),
    ({"error": {"message": "no basal replica is ready", "type": "server_error", "param": None, "code": None}},
     C.NotReady),
    ({"error": {"message": "server is warming up", "type": "server_error", "code": 503}}, C.NotReady),
    ({"error": {"message": "server is busy", "type": "server_error", "code": 503}}, C.NotReady),
    ({"error": {"message": "the engine call serving this request has run 310 s, past its limit of 300 s (--stall-s); "
                           "retry on another server", "type": "server_error", "code": 503}}, C.EngineStalled),
    ({"error": {"message": "upstream unavailable", "type": "server_error", "code": 503}}, C.ServerError),
])
def test_openai_503_errors_classify_by_message(body, expected):
    err = C._error(httpx.Response(503, json=body))
    assert type(err) is expected
    assert err.status == 503 and err.code is None and err.retryable


@pytest.mark.parametrize("body, expected", [
    ({"error": "server is busy", "code": "OUT_OF_MEMORY"}, C.OutOfMemory),
    ({"error": "out of GPU memory", "code": "OVERLOADED"}, C.NotReady),
    ({"error": "out of GPU memory", "code": "STARTING"}, C.NotReady),
    ({"error": "out of GPU memory", "code": "SERVICE_UNAVAILABLE"}, C.NotReady),
    ({"error": "out of GPU memory", "code": "ENGINE_STALLED"}, C.EngineStalled),
])
def test_basal_503_code_takes_precedence_over_message(body, expected):
    err = C._error(httpx.Response(503, json=body))
    assert type(err) is expected
    assert err.code == body["code"]


def test_real_server_openai_error_body_503_mapping():
    server = pytest.importorskip("basal.server")
    torch = pytest.importorskip("torch")

    oom_body, oom_status = server.error_body(torch.OutOfMemoryError("CUDA out of memory"), "openai")
    assert oom_status == 503
    oom_err = C._error(httpx.Response(oom_status, json=oom_body))
    assert type(oom_err) is C.OutOfMemory and oom_err.code is None and oom_err.retryable

    overloaded = server.Overloaded(
        "this server has 4 requests in flight, the most it takes at once (--max-requests 4); retry later"
    )
    ov_body, ov_status = server.error_body(overloaded, "openai")
    assert ov_status == 503
    ov_err = C._error(httpx.Response(ov_status, json=ov_body))
    assert type(ov_err) is C.NotReady and ov_err.code is None and ov_err.retryable

    stalled = server.EngineStalled(
        "the engine call serving this request has run 310 s, past its limit of 300 s (--stall-s); "
        "retry on another server"
    )
    st_body, st_status = server.error_body(stalled, "openai")
    assert st_status == 503
    st_err = C._error(httpx.Response(st_status, json=st_body))
    assert type(st_err) is C.EngineStalled and st_err.code is None and st_err.retryable


@pytest.mark.parametrize("noul", [None, "0.9", True, 1.5, -0.1])
def test_a_noul_answer_without_a_probability_is_a_server_error_that_fails_open(noul):
    """Another server's noul answer whose "noul" is no probability raised a TypeError (null) or gave probabilities
    outside 0..1, outside fail_open. It is now a ServerError (status 200), raised as such and answered by fail_open."""
    import asyncio
    reply = {"answers": {"q": {"type": "noul", "noul": noul}}}
    b, _ = basal([(200, reply)])
    with pytest.raises(C.ServerError) as e:
        b.yes_no("s", "Late?")
    assert e.value.status == 200 and "not a probability" in str(e.value)
    b, _ = basal([(200, reply)], fail_open=lambda e, qs: {"q": None})
    assert b.yes_no("s", "Late?") is None

    async def go():
        a = C.AsyncBasal("http://basal", http=httpx.AsyncClient(transport=httpx.MockTransport(
            lambda req: httpx.Response(200, json=reply))), fail_open=lambda e, qs: {"q": None})
        async with a:
            return await a.yes_no("s", "Late?")
    assert asyncio.run(go()) is None
