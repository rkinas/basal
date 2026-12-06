"""Acceptance tests for the security hardening items of the second 3.0.5 review (MINOR, MK-L36 to MK-L45), written
from the review's description of each problem: the evidence head unpickled without weights_only, the "publisher is not
trusted" nudge for every Hub model, the think sidecar without a key of its own, driver details in 503 replies, the
router page's key memo, redact(), the pages' security headers, /ui/state for every client key, and the two clients'
handling of a malformed URL and of a malformed noul answer."""
import asyncio
import base64
import builtins
import hashlib
import json
import os
import re
import subprocess
import sys
import types
from pathlib import Path

import httpx
import pytest
import torch
from starlette.testclient import TestClient

REPO = Path(__file__).resolve().parents[2]


# -- MK-L36: evidence_head.pt is loaded with weights_only=True --------------------------------------------------------
class _Opens:
    """A pickle that, when unpickled with weights_only=False, creates the file `marker` (builtins.open): proof that
    loading the file ran code from it."""

    def __init__(self, marker):
        self.marker = str(marker)

    def __reduce__(self):
        return (builtins.open, (self.marker, "w"))


def test_mk_l36__evidence_head_is_never_unpickled_as_code_even_with_the_torch_override(tmp_path, monkeypatch):
    """A model directory whose evidence_head.pt holds a pickle that runs code: with TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
    (or a looser torch pin) a torch.load without weights_only=True runs it. The head must be loaded as weights only."""
    from basal.evidence import Evidence
    marker = tmp_path / "code-ran"
    torch.save(_Opens(marker), tmp_path / "evidence_head.pt")
    monkeypatch.setenv("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    with pytest.raises(Exception):  # (a file that is not an evidence head is refused either way)
        Evidence(tmp_path, torch.nn.Linear(2, 2), None)
    assert not marker.exists(), "loading evidence_head.pt ran code from the file (torch.load without weights_only)"


# -- MK-L37: the "publisher is not trusted" line only for a repository that ships prepared kernels --------------------
def _hub(monkeypatch, tmp_path, fields, has_manifest):
    """The Hugging Face Hub as seen by basal.prepared, offline: a repository with or without prepared/<key>/."""
    import huggingface_hub

    from basal import prepared
    k = prepared.key(fields)
    man = tmp_path / "hub" / "manifest.json"
    man.parent.mkdir(parents=True, exist_ok=True)
    man.write_text(json.dumps({"fields": fields, "files": ["inductor.bin", "manifest.json"]}), encoding="utf-8")
    files = ["config.json", "model.safetensors"] + ([f"prepared/{k}/manifest.json", f"prepared/{k}/inductor.bin"]
                                                    if has_manifest else [])

    def download(repo_id, filename, *a, **kw):
        if has_manifest and filename.startswith(f"prepared/{k}/"):
            if filename.endswith("manifest.json"):
                return str(man)
            p = man.parent / Path(filename).name
            p.write_bytes(b"")
            return str(p)
        raise huggingface_hub.errors.EntryNotFoundError(f"{filename} not in {repo_id}")

    def exists(repo_id, filename, *a, **kw):
        return filename in files

    def listing(repo_id, *a, **kw):
        return list(files)

    for mod in (huggingface_hub, prepared):
        monkeypatch.setattr(mod, "hf_hub_download", download, raising=mod is huggingface_hub)
        monkeypatch.setattr(mod, "file_exists", exists, raising=mod is huggingface_hub)
        monkeypatch.setattr(mod, "list_repo_files", listing, raising=mod is huggingface_hub)
    monkeypatch.setattr(huggingface_hub.HfApi, "file_exists", lambda self, *a, **kw: exists(*a, **kw))
    monkeypatch.setattr(huggingface_hub.HfApi, "list_repo_files", lambda self, *a, **kw: listing(*a, **kw))


def test_mk_l37__untrusted_publisher_line_only_when_the_repository_ships_prepared_kernels(tmp_path, monkeypatch,
                                                                                            capsys):
    """A third-party Hub model without prepared kernels must not get "publisher is not trusted
    (BASAL_PREPARED_TRUST=... trusts it)": it nudges users to trust arbitrary publishers for nothing. A repository
    that does ship them still gets the line."""
    from basal import prepared
    monkeypatch.setenv("BASAL_PREPARED_DIR", str(tmp_path / "cache"))  # (an empty user cache)
    monkeypatch.delenv("BASAL_PREPARED_TRUST", raising=False)
    fields = {"basal": prepared.PREPARED_ENGINE, "gpu": "GPU-X", "architecture": "a" * 64, "mode": "fast"}
    _hub(monkeypatch, tmp_path, fields, has_manifest=False)
    assert prepared.startup(tmp_path / "model", fields, "auto", model="someone-else/some-model") is None
    out = capsys.readouterr()
    assert "BASAL_PREPARED_TRUST" not in out.out + out.err, out.out + out.err

    # still said when there is something to trust: the repository's kernels for these fields in its snapshot (the
    # reviewer asks for the line only when the repository has a manifest; where the fix looks for it, on the Hub or
    # on this disk, is its choice, and a snapshot holding it counts either way)
    _hub(monkeypatch, tmp_path, fields, has_manifest=True)
    man = tmp_path / "model" / "prepared" / prepared.key(fields) / "manifest.json"
    man.parent.mkdir(parents=True, exist_ok=True)
    man.write_text(json.dumps({"fields": fields}), encoding="utf-8")
    assert prepared.startup(tmp_path / "model", fields, "auto", model="someone-else/some-model") is None
    out = capsys.readouterr()
    assert "BASAL_PREPARED_TRUST" in out.out + out.err


# -- MK-L38: the think sidecar's vLLM server gets a key of its own, sent with every request, and must be its own -----
class _Proc:
    pid, returncode = 4_000_000, None

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        return 0

    def kill(self):
        pass

    terminate = kill


@pytest.fixture
def started(monkeypatch, tmp_path):
    """subprocess.Popen recorded (no vLLM is started), exit hooks and process-group signals made inert."""
    import atexit

    from basal import signals, think
    calls = []

    def popen(cmd, *a, **kw):
        calls.append({"cmd": cmd, "env": kw.get("env")})
        return _Proc()
    monkeypatch.setattr(subprocess, "Popen", popen)
    monkeypatch.setattr(atexit, "register", lambda *a, **k: None)
    monkeypatch.setattr(signals, "on_hard_exit", lambda fn: None)
    monkeypatch.setattr(think, "on_hard_exit", lambda fn: None, raising=False)
    monkeypatch.setattr(os, "killpg", lambda *a: None, raising=False)
    monkeypatch.setattr(os, "kill", lambda *a: None)
    return calls


def _key_sent(monkeypatch, sc):
    """The Authorization header of the sidecar's /v1/completions request (a stub server answers it)."""
    seen = []

    def handler(req):
        seen.append(req.headers.get("authorization"))
        return httpx.Response(200, json={"choices": [{"text": "because"}], "usage": {"completion_tokens": 1}})
    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda *a, **kw: real(*a, **{**kw, "transport": httpx.MockTransport(handler)}))
    assert asyncio.run(sc.reason([1, 2, 3], 4)) == ("because", 1)
    return seen[0]


@pytest.mark.parametrize("inherited", [None, "key-of-the-environment"])
def test_mk_l38__started_think_server_has_a_key_of_its_own_and_every_request_sends_it(started, monkeypatch, tmp_path,
                                                                                        inherited):
    """The chat sidecar gives its vLLM server a key made at start-up and sends it; the think sidecar had none, and a
    VLLM_API_KEY of the environment reached vLLM without being sent, so every question got "skipped": "error"."""
    from basal.think import Sidecar
    if inherited is None:
        monkeypatch.delenv("VLLM_API_KEY", raising=False)
    else:
        monkeypatch.setenv("VLLM_API_KEY", inherited)
    sc = Sidecar("model-dir", log=str(tmp_path / "think.log"))
    env = started[-1]["env"] or {}
    key = env.get("VLLM_API_KEY")
    assert key and key != inherited, "the think server was started without a key of its own"
    assert _key_sent(monkeypatch, sc) == f"Bearer {key}"


def test_mk_l38__think_sidecar_takes_only_its_own_server_on_its_port(started, monkeypatch, tmp_path):
    """A server of another process on the port given to the think server answers /health but not the start's key:
    it must not be taken as the think server (the chat sidecar checks GET /v1/models with its key). The server started
    here (it lists the model for the start's key) is ready."""
    from basal import think
    box = {"foreign": True}

    def get(url, *a, headers=None, **kw):
        if url.endswith("/health"):
            return httpx.Response(200, json={"status": "ok"})
        if url.endswith("/v1/models"):
            ok = not box["foreign"] and (headers or {}).get("authorization") == f"Bearer {box['key']}"
            return httpx.Response(200, json={"data": [{"id": "base"}, {"id": "think"}]}) if ok else httpx.Response(401)
        return httpx.Response(404)
    monkeypatch.setattr(httpx, "get", get)
    monkeypatch.setattr(think.time, "sleep", lambda s: None)
    sc = think.Sidecar("model-dir", log=str(tmp_path / "think.log"))
    with pytest.raises(SystemExit):
        sc.wait_ready(timeout=2)

    box["foreign"] = False
    sc = think.Sidecar("model-dir", log=str(tmp_path / "think.log"))
    box["key"] = (started[-1]["env"] or {}).get("VLLM_API_KEY")
    sc.wait_ready(timeout=2)


# -- MK-L39: a 503 out-of-memory reply does not carry the driver's message --------------------------------------------
CUDA_OOM = ("CUDA out of memory. Tried to allocate 20.00 GiB. GPU 0 has a total capacity of 79.10 GiB of which 3.12 GiB "
            "is free. Including non-PyTorch memory, this process has 75.97 GiB memory in use. Of the allocated memory "
            "70.21 GiB is allocated by PyTorch, and 4.88 GiB is reserved by PyTorch but unallocated.")
DRIVER_WORDS = ("GiB", "capacity", "allocated", "reserved", "Tried to allocate", "GPU 0")


def test_mk_l39__out_of_memory_reply_hides_the_drivers_capacity_and_allocation_figures():
    from tests.test_http_status import BODY, AppServer, Engine, post
    r = post(AppServer(Engine(torch.OutOfMemoryError(CUDA_OOM))), BODY)
    assert r.status_code == 503 and r.json().get("code") == "OUT_OF_MEMORY", r.text
    leaked = [w for w in DRIVER_WORDS if w in r.text]
    assert not leaked, f"the 503 reply carries the driver's message ({leaked}): {r.text}"


@pytest.mark.parametrize("fmt", ["basal", "openai"])
def test_mk_l39__error_body_of_an_out_of_memory_error_hides_the_drivers_message(fmt):
    from basal.server import error_body
    for e in (torch.OutOfMemoryError(CUDA_OOM), RuntimeError("MPS backend out of memory (MPS allocated: 17.5 GiB, "
                                                             "other allocations: 1.2 GiB, max allowed: 18.13 GiB)")):
        body, status = error_body(e, fmt)
        assert status == 503
        text = json.dumps(body)
        assert not [w for w in ("GiB", "capacity", "allocated", "allocations", "max allowed") if w in text], text


# -- MK-L40: key headers sent by one client do not lock the router page's other viewers out ---------------------------
def test_mk_l40__new_key_headers_from_one_client_do_not_lock_other_viewers_out(monkeypatch):
    """Without router --api-keys, a client sending 8 different key headers within a second filled the snapshot memo,
    and every real viewer of the router page then got 429."""
    from basal import router as R
    from basal import router_ui as RU
    monkeypatch.setattr(RU, "MEMO_S", 30.0)  # (the requests below stay within one memo period however slow the machine)
    names = [f"http://r{i}" for i in range(2)]

    def handler(req):
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        return httpx.Response(404, json={"error": "not found"})
    rt = R.Router(names, transport=httpx.MockTransport(handler))
    app = R.app(rt, poll_s=3600, ui=RU.RouterUI(rt))
    with TestClient(app, client=("203.0.113.9", 40000)) as noisy:
        asyncio.run(rt.poll())
        for i in range(RU.MEMO_KEYS + 3):
            noisy.get("/ui/state", headers={"X-API-Key": f"bsl_made_up_{i}"})
        viewer = TestClient(app, client=("198.51.100.7", 50000))
        r = viewer.get("/ui/state")
        assert r.status_code == 200, f"a viewer of the router page got {r.status_code}: {r.text}"
        assert "replicas" in r.json()


# -- MK-L41: redact() --------------------------------------------------------------------------------------------------
def test_mk_l41__redact_hides_the_password_of_a_url_inside_a_composite_value():
    from basal.ui import redact
    for value in ("a=http://u:hunter2@h/x", "upstream=https://admin:hunter2@example.com:8443/v1?token=abc"):
        shown = redact("upstream", value)
        assert "hunter2" not in json.dumps(shown), shown
        assert "token=abc" not in json.dumps(shown), shown


def test_mk_l41__redact_keeps_the_brackets_of_an_ipv6_host():
    from basal.ui import redact
    assert redact("url", "http://[::1]:8080/x") == "http://[::1]:8080/x"
    assert redact("url", "https://user:pw@[2001:db8::7]/v1?q=1") == "https://[2001:db8::7]/v1"


# -- MK-L42: the pages' security headers -------------------------------------------------------------------------------
def _directive(csp, name):
    for part in csp.split(";"):
        bits = part.split()
        if bits and bits[0].lower() == name:
            return bits[1:]
    return None


def _scripts_run_under(csp, html):
    """Whether every <script> of the page may run under the CSP without 'unsafe-inline': inline ones by their sha256
    or a nonce the policy names, others from 'self'."""
    src = _directive(csp, "script-src") or _directive(csp, "default-src") or []
    for attrs, body in re.findall(r"<script([^>]*)>(.*?)</script>", html, flags=re.S | re.I):
        if "src=" in attrs:
            if "'self'" not in src:
                return False
            continue
        digest = "'sha256-" + base64.b64encode(hashlib.sha256(body.encode()).digest()).decode() + "'"
        nonce = re.search(r'nonce="([^"]+)"', attrs)
        if digest not in src and not (nonce and f"'nonce-{nonce.group(1)}'" in src):
            return False
    return True


@pytest.mark.parametrize("page", ["ui.html", "router_ui.html"])
def test_mk_l42__ui_pages_csp_has_no_unsafe_inline_scripts_and_the_page_still_runs(page):
    from starlette.responses import PlainTextResponse

    from basal.ui import with_page
    app = with_page(PlainTextResponse("next"), page)
    r = TestClient(app).get("/ui")
    csp = r.headers.get("content-security-policy", "")
    script_src = _directive(csp, "script-src") or _directive(csp, "default-src") or []
    assert "'unsafe-inline'" not in script_src, csp
    assert _scripts_run_under(csp, r.text), "the page's scripts would be blocked by its own policy"


def _viz_app(monkeypatch):
    """basal-viz's app as its main() builds it, with the model's explainer stubbed and uvicorn.run captured."""
    import uvicorn

    from basal import viz
    box = {}

    class Explainer:
        def __init__(self, a):
            self.name, self.dev, self.info = "basal-test", "cpu", {"model": "basal-test"}

            async def worker():
                await asyncio.sleep(3600)
            self.srv = types.SimpleNamespace(worker=worker, decide=None)
    monkeypatch.setattr(viz, "Explainer", Explainer)
    monkeypatch.setattr(viz, "examples", lambda *a, **k: [])
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: box.setdefault("app", app))
    monkeypatch.setattr(sys, "argv", ["basal-viz", "--model", "Remek/basal-3.0-mini"])  # (--model: required since 3.0.5)
    viz.main()
    return box["app"]


def test_mk_l42__viz_page_is_served_with_csp_nosniff_and_no_referrer(monkeypatch):
    """The viz page was served with no Content-Security-Policy, nosniff or no-referrer header."""
    app = _viz_app(monkeypatch)
    r = TestClient(app, base_url="http://127.0.0.1:8080").get("/")
    assert r.status_code == 200 and "<script" in r.text
    h = r.headers
    assert h.get("x-content-type-options") == "nosniff", dict(h)
    assert h.get("referrer-policy") == "no-referrer", dict(h)
    assert h.get("content-security-policy"), f"the viz page is served without a Content-Security-Policy: {dict(h)}"


def test_mk_l42__viz_page_csp_has_no_unsafe_inline_scripts_and_the_page_still_runs(monkeypatch):
    app = _viz_app(monkeypatch)
    r = TestClient(app, base_url="http://127.0.0.1:8080").get("/")
    csp = r.headers.get("content-security-policy", "")
    assert csp, f"the viz page is served without a Content-Security-Policy: {dict(r.headers)}"
    assert "'unsafe-inline'" not in (_directive(csp, "script-src") or _directive(csp, "default-src") or []), csp
    assert _scripts_run_under(csp, r.text), "the viz page's scripts would be blocked by its own policy"


# -- MK-L43: /ui/state with --api-keys is not open to every client key ------------------------------------------------
KEYS = {"alice": ("bsl_alice-secret", False), "bob": ("bsl_bob-secret", False), "ops": ("bsl_ops-secret", True)}


def _ui_state_by_key(tmp_path):
    """/ui/state read with each key of KEYS after alice made one decision request -> {key name: response}."""
    from tests.test_http_status import BODY
    from tests.test_ui import app_of, on
    keys = tmp_path / "keys.json"
    keys.write_text(json.dumps({"keys": [{"name": n, "sha256": hashlib.sha256(s.encode()).hexdigest(), "admin": a}
                                         for n, (s, a) in KEYS.items()]}))
    srv, _, app = app_of(["--api-keys", str(keys)], keys=keys)

    async def go(c):
        await c.post("/v1/systemone", json=BODY, headers={"Authorization": f"Bearer {KEYS['alice'][0]}"})
        return {n: await c.get("/ui/state", headers={"Authorization": f"Bearer {KEYS[n][0]}"}) for n in KEYS}
    return asyncio.run(on(srv, app, go)), keys


def test_mk_l43__a_client_key_does_not_see_other_clients_request_metadata(tmp_path):
    """With --api-keys, any client key read the request metadata of every key in GET /ui/state ("recent"). A
    non-admin key must not see another client's requests; an admin key still sees them."""
    got, _ = _ui_state_by_key(tmp_path)
    ops, bob = got["ops"], got["bob"]
    assert ops.status_code == 200 and ops.json().get("recent"), "the admin key no longer sees the recent requests"
    assert bob.status_code == 200, bob.status_code  # (the page itself stays readable: see the next test)
    assert not bob.json().get("recent"), f"bob's key sees alice's requests: {bob.json().get('recent')}"


def test_mk_l43__configuration_and_telemetry_stay_readable_by_any_key_with_secrets_hidden(tmp_path):
    """Not a bug (decided): the configuration, with its secrets hidden, and the telemetry are readable by any client
    key, as SERVING.md says (`GET /ui/state` needs a key, like the API); the page needs them. Pinned so a change is
    seen: a non-admin key gets both, and the snapshot holds no key, key digest or key-file path."""
    got, keys = _ui_state_by_key(tmp_path)
    bob = got["bob"]
    assert bob.status_code == 200
    state = bob.json()
    assert "telemetry" in state and state.get("config", {}).get("options")
    options = {o[0]: o[1] for o in state["config"]["options"]}
    assert options.get("api_keys") == "(set)", options.get("api_keys")
    text = bob.text
    for _, (secret, _) in KEYS.items():
        assert secret not in text and hashlib.sha256(secret.encode()).hexdigest() not in text
    assert str(keys) not in text


# -- MK-L44, MK-L45: the clients ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("url", ["http://exa mple.com:8000", "127.0.0.1:8000", "http://127.0.0.1:99999"])
def test_mk_l44__typescript_client_does_not_fail_open_on_a_malformed_url(url):
    """A malformed URL is a permanent configuration error: Python raises; the TypeScript client turned it into a
    retried network error and answered failOpen on every call."""
    from mk_minor_ts import run
    got = run(f"""
const real = globalThis.fetch;
let calls = 0, opened = 0, threw = null;
globalThis.fetch = (input, init) => {{ calls++; return real(input, init); }};
try {{
  const b = new C.Basal({{ url: {json.dumps(url)}, retries: 2, backoff: 0,
                          failOpen: () => {{ opened++; return {{ q: null }}; }} }});
  await b.decide("s", {{ q: {{ type: "noul", instructions: "Paid?" }} }});
}} catch (e) {{ threw = String(e && e.name) + ": " + String(e && e.message); }}
out({{ calls, opened, threw }});
""")
    assert got["opened"] == 0, f"failOpen answered a malformed URL: {got}"
    assert got["threw"], got
    assert got["calls"] <= 1, f"a malformed URL was retried: {got}"


def test_mk_l45__typescript_noul_null_is_not_turned_into_a_certain_no():
    """Number(null) === 0: an answer {"type": "noul", "noul": null} (another server's) became probabilities
    {true: 0, false: 1} and confidence 1, a fabricated certain "no"."""
    from mk_minor_ts import run
    got = run("""
let direct, threw = null;
try { direct = C.complete({ type: "noul", noul: null }); } catch (e) { threw = String(e); }
const fetch = async () => new Response(JSON.stringify({ model: "other", answers: { q: { type: "noul", noul: null } } }),
                                       { status: 200, headers: { "content-type": "application/json" } });
let viaDecide, decideThrew = null, opened = 0;
try {
  const b = new C.Basal({ url: "http://127.0.0.1:9", fetch, failOpen: () => { opened++; return { q: "failed open" }; } });
  viaDecide = (await b.decide("s", { q: { type: "noul", instructions: "Paid?" } })).q;
} catch (e) { decideThrew = String(e); }
out({ direct: direct ?? null, threw, viaDecide: viaDecide ?? null, decideThrew, opened });
""")

    def fabricated(a):
        return isinstance(a, dict) and (a.get("confidence") == 1 or (a.get("probabilities") or {}).get("false") == 1)
    assert not fabricated(got["direct"]), f"complete() made a certain no of noul: null: {got}"
    assert not fabricated(got["viaDecide"]), f"decide() answered a certain no for noul: null: {got}"


def test_mk_l45__python_malformed_noul_answer_does_not_escape_fail_open():
    """complete() raised TypeError (float(None)) after the reply, outside fail_open: a client with fail_open got an
    exception instead of its fail-open answer. Either fail_open answers, or the answer comes back without
    fabricated probabilities; never a bare TypeError."""
    from basal_sdk import Basal

    def handler(req):
        return httpx.Response(200, json={"model": "other", "answers": {"q": {"type": "noul", "noul": None}}})
    opened = []
    with Basal("http://127.0.0.1:9", transport=httpx.MockTransport(handler),
               fail_open=lambda e, qs: opened.append(e) or {"q": "failed open"}) as b:
        got = b.decide("s", {"q": {"type": "noul", "instructions": "Paid?"}})["q"]
    assert got == "failed open" or (isinstance(got, dict) and got.get("confidence") != 1.0), got

    with Basal("http://127.0.0.1:9", transport=httpx.MockTransport(handler)) as b:
        try:
            got = b.decide("s", {"q": {"type": "noul", "instructions": "Paid?"}})["q"]
        except (TypeError, ValueError, KeyError) as e:
            pytest.fail(f"a malformed noul answer raised a bare {type(e).__name__}: {e}")
        except Exception as e:  # noqa: BLE001  (the client's own error: a ServerError is what the server deserves)
            assert type(e).__module__.startswith("basal_sdk"), e
        else:
            assert isinstance(got, dict) and got.get("confidence") != 1.0, got
