"""basal-selfcheck: does this server (this GPU, this build, this quantisation) answer like the reference?

  basal-selfcheck --url http://127.0.0.1:8000 --reference basal-omni-pico-Q8_0         # a reference file we ship
  basal-selfcheck --url http://127.0.0.1:8000 --reference ref.json --note "GTX 1060 6GB, Vulkan, Q8_0"

A reference file holds a few dozen requests (short, medium and long states, Polish and English, choice / noul / score
questions) and the probabilities that basal's own PyTorch engine (fp32) gave for them. The check sends the same
requests to your server and prints, over all readouts:

  top-1 agreement     the share of questions whose most probable option is the reference's. A disagreement where the
                      server's top option was within 0.02 of the reference's top, in the reference, counts as
                      agreeing ("outside near ties"): any change of rounding can flip those
  max |dp|            the largest change of any option's probability, and the mean
  seconds             wall time per request

The exit status is 0 when the agreement outside near ties is at least --gate (default 0.98), 1 otherwise. Start the
server without calibration (basal-serve ... --no-calibration), as the reference was made: the check compares raw
probabilities. Requests the server had to cut (usage.truncated: the context is too short) are left out and counted; the check
fails (exit 1) when fewer than half of the requests were compared, when a request failed or when a question came back
unanswered.

Make a reference file for a model (a maintainer's step; run it against a server of the native engine, fp32):

  basal-serve --model Remek/basal-2.0-mini --dtype float32 --no-calibration --port 8000
  basal-selfcheck --make-reference basal-2.0-mini.json --url http://127.0.0.1:8000"""
import argparse
import json
import math
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from . import __version__, synth
from .auth import proxied
from .cli import add_api_key, headers, refused
from .jsonl import JSONLError, write_json
from .textio import read_text
from .urlutil import join_url, normalize_base_url

TIE = 0.02
SHAPES = ((12, 200), (6, 800), (2, 1500))  # (requests, state tokens)
EXAMPLES = Path(__file__).parent / "examples"

QUESTIONS = {
    "pl": {"urgent": ("noul", "Czy klient potrzebuje odpowiedzi jeszcze dziś?", None),
           "tone": ("score", "Jaki jest ton ostatniego zgłoszenia?", ["spokojny", "zniecierpliwiony", "wzburzony"])},
    "en": {"urgent": ("noul", "Does the customer need an answer today?", None),
           "tone": ("score", "What is the tone of the latest ticket?", ["calm", "impatient", "angry"])},
}


def build_requests():
    """The reference requests: one state with a choice question (the unit that should handle the latest entry, 2..10
    options), a yes/no question and a three-level score question. Deterministic (basal.synth)."""
    reqs = []
    for k, (n, tokens) in enumerate(SHAPES):
        for it in synth.items(n, tokens, seed=100 + k):
            lang = "pl" if any(c in "ąćęłńóśźż" for c in it["state"]) else "en"
            qs = {"unit": {"type": "choice", "instructions": it["question"],
                           "criteria": {f"o{i}": o for i, o in enumerate(it["options"])}}}
            for name, (kind, text, levels) in QUESTIONS[lang].items():
                qs[name] = {"type": kind, "instructions": text, **({"criteria": levels} if levels else {})}
            reqs.append({"id": f"{len(reqs):02d}-{tokens}-{lang}", "state": it["state"], "questions": qs})
    return reqs


def _safe_url(url):
    from .ui import redact
    return redact("url", url)


def _base_url(url):
    try:
        return normalize_base_url(url, strip_endpoints=("/v1/systemone", "/v1/basal"))
    except ValueError as e:
        raise SystemExit(f"basal-selfcheck: {e}") from None


def _question_spec(name, qspec):
    """Derive (expected_type, expected_prob_keys) from a request question spec, or (None, None) when qspec is an empty
    stub dict. Raises ValueError for invalid or unsupported question specs."""
    from .request import json_key
    if not isinstance(qspec, dict):
        raise ValueError("question spec must be an object")
    if not qspec:
        return None, None
    qtype = qspec.get("type", "choice")
    if qtype == "noul":
        return "noul", {"true", "false"}
    if qtype == "score":
        crit = qspec.get("criteria") or qspec.get("levels")
        if isinstance(crit, dict) and crit:
            return "score", {json_key(k) for k in crit}
        if isinstance(crit, list) and crit:
            return "score", {str(i) for i in range(len(crit))}
        raise ValueError("score question has no criteria or levels")
    if qtype in ("choice", "multi"):
        crit = qspec.get("criteria")
        if isinstance(crit, dict) and crit:
            return qtype, {json_key(k) for k in crit}
        if isinstance(crit, list) and crit and not any(isinstance(x, (dict, list)) for x in crit):
            return qtype, {json_key(x) for x in crit}
        raise ValueError(f"{qtype} question has no criteria")
    if qtype == "act":
        crit = qspec.get("criteria") or {}
        if (isinstance(crit, dict) and set(crit) <= {"true", "false"}) or qspec.get("base") == "noul":
            return "act", {"true", "false"}
        if isinstance(crit, dict) and crit:
            return "act", {json_key(k) for k in crit}
        if isinstance(crit, list) and crit and not any(isinstance(x, (dict, list)) for x in crit):
            return "act", {json_key(x) for x in crit}
        raise ValueError("act question has no criteria")
    if qtype == "tool":
        from .tools import parse as parse_tools
        keys, _, _ = parse_tools(name, qspec, "en")
        return "tool", {json_key(k) for k in keys}
    raise ValueError(f"unsupported question type {qtype!r}")


def call(url, path, body=None, timeout=300, key=None):
    """GET (body None) or POST url + path -> the JSON answer; key: the server's API key (basal.cli.headers)."""
    target = join_url(_base_url(url), path)
    req = urllib.request.Request(target, data=None if body is None else json.dumps(body).encode(),
                                 headers={"content-type": "application/json", **headers(key)},
                                 method="GET" if body is None else "POST")
    # (a server on this machine directly: urllib reads HTTP_PROXY / ALL_PROXY otherwise, and a proxy's error page
    # came back for 127.0.0.1)
    fetch = urllib.request.urlopen if proxied(target) else urllib.request.build_opener(urllib.request.ProxyHandler({})).open
    try:
        with fetch(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        safe_target = _safe_url(target)
        raise SystemExit(refused(safe_target, e.code, key)
                         or f"{safe_target}: HTTP {e.code}: {e.read().decode(errors='replace')[:300]}") from None
    except OSError as e:
        raise SystemExit(f"{_safe_url(target)}: {_safe_url(str(e))} (is the server running?)") from None
    except ValueError as e:  # a 200 that is not JSON (a proxy's error page)
        raise SystemExit(f"{_safe_url(target)}: the reply is not JSON ({e})") from None


def uncalibrated(entry):
    """Whether a GET /v1/models entry serves raw probabilities: every temperature 1.0, the per-type ones and the
    per-option-count ones of a format-2 calibration (including a dual model's prefix calibration, as basal-calibrate
    checks a server)."""
    temps = list((entry.get("temperature_per_prim") or {}).values())
    for per_bucket in (entry.get("temperature_per_bucket") or {}).values():
        temps += list((per_bucket or {}).values())
    has_prefix_temps = (
        entry.get("prefix_temperature_per_prim") is not None
        or entry.get("prefix_temperature_per_bucket") is not None
    )
    if entry.get("prefix_calibration_sha256") is not None and not has_prefix_temps:
        return False
    temps += list((entry.get("prefix_temperature_per_prim") or {}).values())
    for per_bucket in (entry.get("prefix_temperature_per_bucket") or {}).values():
        temps += list((per_bucket or {}).values())
    return all(float(t) == 1.0 for t in temps)


def _models_routing(raw, models):
    """Active routing/blending/multi-model signals in a GET /v1/models payload, or []."""
    reasons = []
    if isinstance(raw, dict):
        if raw.get("blend"):
            reasons.append("router blend")
        rm = raw.get("router_models")
        if isinstance(rm, dict) and any(rm.values()):
            reasons.append(", ".join(k for k, v in rm.items() if v))
    if isinstance(models, list) and len(models) > 1:
        reasons.append(f"multiple models ({len(models)})")
    return reasons


def _active_routing(caps):
    """Active multi-model routing/blending/pooling advertised by GET /v1/capabilities, or []."""
    if not isinstance(caps, dict):
        return []
    reasons = []
    rinfo = caps.get("router")
    if isinstance(rinfo, dict):
        if rinfo.get("blend_models"):
            reasons.append(f"router blend ({rinfo['blend_models']} models)")
        if rinfo.get("cascade_levels"):
            reasons.append(f"cascade escalation ({rinfo['cascade_levels']} levels)")
        if rinfo.get("fallback"):
            reasons.append("LLM fallback")
        routes = rinfo.get("routes")
        if routes:
            desc = ", ".join(map(str, routes)) if isinstance(routes, (list, tuple)) else str(routes)
            reasons.append(f"script routes ({desc})")
        replicas = rinfo.get("replicas")
        if isinstance(replicas, int) and not isinstance(replicas, bool) and replicas > 1:
            reasons.append(f"multi-replica router ({replicas} replicas)")
    if not reasons:
        rm = caps.get("router_models")
        if isinstance(rm, dict) and any(rm.values()):
            reasons.append(", ".join(k for k, v in rm.items() if v))
    return reasons


def _think_response_reason(res):
    """Why a /v1/systemone response contains post-think reasoned probabilities instead of raw base-model readouts, or None."""
    if not isinstance(res, dict):
        return None
    answers = res.get("answers")
    if isinstance(answers, dict):
        for qn, ans in answers.items():
            if not isinstance(ans, dict):
                continue
            meta = ans.get("meta")
            meta_think = meta.get("think") if isinstance(meta, dict) else None
            if isinstance(meta_think, dict) and meta_think.get("used"):
                return (f"question {qn!r}: the server replaced raw base-model probabilities with reasoned "
                        "probabilities (meta.think.used is true)")
            if meta_think is True:
                return (f"question {qn!r}: the server replaced raw base-model probabilities with reasoned "
                        "probabilities (meta.think is true)")
            th = ans.get("think")
            if isinstance(th, dict):
                if th.get("used") or th.get("no_think") or th.get("tokens") or th.get("text"):
                    return (f"question {qn!r}: the server replaced raw base-model probabilities with reasoned "
                            'probabilities ("think" replaced base readout)')
            elif th:
                return (f"question {qn!r}: the server replaced raw base-model probabilities with reasoned "
                        'probabilities ("think" in answer)')
    usage = res.get("usage")
    if isinstance(usage, dict):
        tq = usage.get("think_questions")
        if isinstance(tq, (int, float)) and not isinstance(tq, bool) and tq > 0:
            return (f"the server replaced raw base-model probabilities with reasoned probabilities "
                    f"(usage.think_questions={tq})")
    return None


def _routed_response_reason(res, expected_model=None):
    """Why a /v1/systemone response cannot be recorded as a single-model reference, or None."""
    if not isinstance(res, dict):
        return None
    exp = expected_model if isinstance(expected_model, str) and expected_model else None
    resp_model = res.get("model")
    if exp and isinstance(resp_model, str) and resp_model and resp_model != exp:
        return f"the server answered with model {resp_model!r} instead of {exp!r} (routed to another replica)"
    if res.get("fallback"):
        return 'the server returned a fallback-routed response ("fallback" in reply)'
    if res.get("cascade"):
        return 'the server returned a cascade-escalated response ("cascade" in reply)'
    answers = res.get("answers")
    if not isinstance(answers, dict):
        return None
    for qn, ans in answers.items():
        if not isinstance(ans, dict):
            continue
        if "blend" in ans:
            return f'question {qn!r}: the server returned blended answers ("blend" in answer)'
        answered_by = ans.get("answered_by")
        if answered_by is not None and answered_by != "first":
            return f'question {qn!r}: the server returned a replaced answer ("answered_by": {answered_by!r})'
        if "basal" in ans:
            return f'question {qn!r}: the server returned a fallback-replaced answer ("basal" in answer)'
        ans_model = ans.get("model")
        if exp and isinstance(ans_model, str) and ans_model and ans_model != exp:
            return f"question {qn!r}: the server answered with model {ans_model!r} instead of {exp!r}"
    return None


def server_info(url, key=None):
    base = _base_url(url)
    raw = call(base, "/v1/models", key=key)
    models = raw.get("models") if isinstance(raw, dict) else None
    if not isinstance(models, list) or not models or not isinstance(models[0], dict):  # (a KeyError before)
        raise SystemExit(
            f"{_safe_url(join_url(base, '/v1/models'))}: not the answer of a basal server (no \"models\" list): check --url"
        )
    m = models[0]
    return {"name": m.get("name"), "mode": m.get("mode"), "uncalibrated": uncalibrated(m),
            "routing": _models_routing(raw, models)}


def find(reference):
    """A reference given by a model name -> the file shipped with basal, else a path."""
    for p in (Path(reference), EXAMPLES / f"selfcheck_{reference}.json", EXAMPLES / reference):
        if p.is_file():
            return p
    shipped = sorted(f.stem.removeprefix("selfcheck_") for f in EXAMPLES.glob("selfcheck_*.json"))
    raise SystemExit(f"reference {reference!r}: not a file; shipped references: {', '.join(shipped) or 'none'}")


def make_reference(url, out, note="", key=None):
    out_p = Path(out)
    if out_p.exists() and out_p.is_dir():
        raise SystemExit(f"basal-selfcheck: --make-reference {out}: is a directory")
    base = _base_url(url)
    info = server_info(base, key)
    if not info["uncalibrated"]:
        raise SystemExit("the reference needs raw probabilities: start the server with --no-calibration")
    routing = list(info.get("routing") or ())
    if routing:
        raise SystemExit(
            f"basal-selfcheck: --make-reference: {_safe_url(base)} uses {', '.join(routing)}; "
            "a reference file must be collected from a single served model, not a routed or blended pool"
        )
    if not out_p.absolute().parent.is_dir():
        raise SystemExit(f"basal-selfcheck: --make-reference {out}: directory {out_p.absolute().parent} does not exist")
    try:
        caps = call(base, "/v1/capabilities", key=key)
    except (SystemExit, Exception):  # noqa: BLE001 (older server or mock without /v1/capabilities)
        caps = None
    cap_routing = _active_routing(caps)
    if cap_routing:
        raise SystemExit(
            f"basal-selfcheck: --make-reference: {_safe_url(base)} uses {', '.join(cap_routing)}; "
            "a reference file must be collected from a single served model, not a routed or blended pool"
        )
    items = []
    for req in build_requests():
        res = call(
            base,
            "/v1/systemone",
            {"state": req["state"], "questions": req["questions"], "think": "off"},
            key=key,
        )
        why_think = _think_response_reason(res)
        if why_think:
            raise SystemExit(
                f"basal-selfcheck: --make-reference: {req['id']}: {why_think}; "
                "a reference file must record raw base-model readouts, not post-think reasoned probabilities "
                "(start the server with --think off)"
            )
        why = _routed_response_reason(res, info.get("name"))
        if why:
            raise SystemExit(
                f"basal-selfcheck: --make-reference: {req['id']}: {why}; "
                "a reference file must be collected from a single served model, not a routed or blended pool"
            )
        if isinstance(res, dict) and isinstance(res.get("usage"), dict) and res["usage"].get("truncated"):
            raise SystemExit(f"basal-selfcheck: {req['id']}: the server truncated the request (usage.truncated); "
                             "a reference needs the full prompt (increase the server's context limit)")
        ans = res.get("answers") if isinstance(res, dict) else None
        if not isinstance(ans, dict):
            raise SystemExit(f"basal-selfcheck: {req['id']}: the reply has no answers object")
        missing = [k for k in req["questions"] if k not in ans]
        if missing:
            raise SystemExit(f"basal-selfcheck: {req['id']}: missing question(s) {', '.join(missing)} in reply")
        out_answers = {}
        for k, qspec in req["questions"].items():
            a = ans[k]
            probs = a.get("probabilities") if isinstance(a, dict) else None
            if not isinstance(a, dict) or "type" not in a or not isinstance(probs, dict) or not probs:
                raise SystemExit(f"basal-selfcheck: {req['id']} {k}: malformed answer in reply")
            try:
                exp_type, exp_keys = _question_spec(k, qspec)
            except ValueError as e:
                raise SystemExit(f"basal-selfcheck: {req['id']} {k}: invalid question spec ({e})") from None
            if exp_type is not None and a["type"] != exp_type:
                raise SystemExit(f"basal-selfcheck: {req['id']} {k}: malformed answer in reply "
                                 f"(expected type {exp_type!r}, got {a['type']!r})")
            has_nonfinite = any(isinstance(v, float) and not math.isfinite(v) for v in probs.values())
            if any(not _valid_prob(v) and not (isinstance(v, float) and not math.isfinite(v)) for v in probs.values()):
                raise SystemExit(f"basal-selfcheck: {req['id']} {k}: malformed answer in reply "
                                 "(probabilities must be finite numbers in [0, 1])")
            if not has_nonfinite and exp_keys is not None and set(probs) != exp_keys:
                miss_k = sorted(exp_keys - set(probs))
                extra_k = sorted(set(probs) - exp_keys)
                detail = []
                if miss_k:
                    detail.append(f"missing keys {miss_k}")
                if extra_k:
                    detail.append(f"extra keys {extra_k}")
                raise SystemExit(f"basal-selfcheck: {req['id']} {k}: malformed answer in reply "
                                 f"({', '.join(detail)})")
            out_answers[k] = {"type": a["type"], "probabilities": probs}
        items.append({**req, "answers": out_answers})
    ref = {"format": 1, "model": (info["name"] or "").removesuffix("-GGUF"), "engine": info["mode"], "basal": __version__,
           "note": note or "probabilities of basal's native engine, uncalibrated", "items": items}
    try:  # whole or not at all
        write_json(out, ref, separators=(",", ":"))
    except JSONLError as e:  # a NaN probability: no reference to compare with
        raise SystemExit(f"basal-selfcheck: no reference written: {e}") from None
    print(f"wrote {out}: {len(items)} requests, {sum(len(i['answers']) for i in items)} readouts", file=sys.stderr)


def _valid_prob(x):
    """Whether x is a finite real number in [0, 1] (excluding booleans)."""
    return not isinstance(x, bool) and isinstance(x, (int, float)) and math.isfinite(x) and 0.0 <= x <= 1.0


def compare(ref, got):
    """Probability dicts of one question -> (top-1 agrees, agrees outside near ties, max |dp|, sum |dp|, options).
    Requires identical non-empty option key sets."""
    if not isinstance(ref, dict) or not isinstance(got, dict) or not ref or not got or set(ref) != set(got):
        raise ValueError(f"option key mismatch: ref={sorted(ref) if isinstance(ref, dict) else ref!r}, "
                         f"got={sorted(got) if isinstance(got, dict) else got!r}")
    keys = list(ref)
    r, g = [ref[k] for k in keys], [got[k] for k in keys]
    if any(not _valid_prob(x) for x in g + r):  # out-of-range, NaN, inf, or non-number: never an agreement
        return False, False, 1.0, float(len(keys)), len(keys)
    a, b = max(range(len(r)), key=r.__getitem__), max(range(len(g)), key=g.__getitem__)
    dps = [abs(x - y) for x, y in zip(r, g)]
    # near tie: the server's top option is within TIE of the reference's top, in the reference's probabilities (a
    # three-way tie counts), so a flip to an option the reference ranked clearly lower is still a disagreement
    return a == b, a == b or r[a] - r[b] < TIE, max(dps), sum(dps), len(keys)


def _validate_reference(ref, ref_path):
    """Validate required fields of a loaded reference dict, raising SystemExit on malformed or missing fields."""
    if not isinstance(ref.get("model"), str):
        raise SystemExit(f"basal-selfcheck: {ref_path}: invalid reference file (missing or invalid 'model')")
    if not isinstance(ref.get("basal"), str):
        raise SystemExit(f"basal-selfcheck: {ref_path}: invalid reference file (missing or invalid 'basal')")
    items = ref.get("items")
    if not isinstance(items, list):
        raise SystemExit(f"basal-selfcheck: {ref_path}: invalid reference file (missing or invalid 'items' list)")
    for idx, it in enumerate(items):
        if not isinstance(it, dict):
            raise SystemExit(f"basal-selfcheck: {ref_path}: invalid reference file (items[{idx}] must be an object)")
        if not isinstance(it.get("id"), str):
            raise SystemExit(
                f"basal-selfcheck: {ref_path}: invalid reference file (items[{idx}] missing or invalid 'id')"
            )
        if "state" not in it or it["state"] is None:
            raise SystemExit(
                f"basal-selfcheck: {ref_path}: invalid reference file (items[{idx}] missing 'state')"
            )
        if not isinstance(it.get("questions"), dict):
            raise SystemExit(
                f"basal-selfcheck: {ref_path}: invalid reference file (items[{idx}] missing or invalid 'questions')"
            )
        if not isinstance(it.get("answers"), dict):
            raise SystemExit(
                f"basal-selfcheck: {ref_path}: invalid reference file (items[{idx}] missing or invalid 'answers')"
            )


def check(url, reference, gate, note, key=None):
    base = _base_url(url)
    ref_path = find(reference)
    try:
        ref = json.loads(read_text(ref_path))
    except (OSError, UnicodeError, ValueError) as e:
        raise SystemExit(f"basal-selfcheck: {ref_path}: invalid reference file ({e})") from None
    if not isinstance(ref, dict):
        raise SystemExit(f"basal-selfcheck: {ref_path}: invalid reference file (expected a JSON object)")
    info = server_info(base, key)
    _validate_reference(ref, ref_path)
    if info["name"] and ref["model"] and info["name"].removesuffix("-GGUF") != ref["model"].removesuffix("-GGUF"):
        print(f"warning: the server reports model {info['name']!r}, the reference is for {ref['model']!r}", file=sys.stderr)
    if not info["uncalibrated"]:
        print("warning: the server applies a calibration; start it with --no-calibration, or the probabilities are "
              "tempered and the |dp| below is not the engine's", file=sys.stderr)
    rows, cut, errors, missing, malformed, times = [], 0, 0, 0, 0, []
    for it in ref["items"]:
        t = time.perf_counter()
        try:
            res = call(
                base,
                "/v1/systemone",
                {"state": it["state"], "questions": it["questions"], "think": "off"},
                key=key,
            )
        except SystemExit as e:
            errors += 1
            print(f"{it['id']}: {e}", file=sys.stderr)
            continue
        times.append(time.perf_counter() - t)
        if not isinstance(res, dict) or not isinstance(res.get("answers"), dict):
            # a 200 that is JSON but not an answer ({"error": ...}, null, a list): a failed request
            errors += 1
            print(f"{it['id']}: the reply is not an answer object ({str(res)[:100]})", file=sys.stderr)
            continue
        if (res.get("usage") or {}).get("truncated"):
            cut += 1
            continue
        ref_ans = it.get("answers") if isinstance(it.get("answers"), dict) else {}
        req_qs = it.get("questions") if isinstance(it.get("questions"), dict) else {}
        for name in dict.fromkeys((*req_qs, *ref_ans)):
            want = ref_ans.get(name)
            a = res["answers"].get(name)
            if not isinstance(want, dict):
                malformed += 1
                print(f"{it['id']} {name}: missing from reference answers", file=sys.stderr)
                continue
            if name not in req_qs:
                malformed += 1
                print(f"{it['id']} {name}: malformed readout (missing originating question in reference)",
                      file=sys.stderr)
                continue
            try:
                exp_type, exp_keys = _question_spec(name, req_qs[name])
            except ValueError as e:
                malformed += 1
                print(f"{it['id']} {name}: malformed readout (invalid reference question: {e})", file=sys.stderr)
                continue
            if not isinstance(a, dict) or not isinstance(a.get("probabilities"), dict):
                missing += 1  # unanswered or without probabilities: not a pass
                continue
            want_type, got_type = want.get("type"), a.get("type")
            if exp_type is not None:
                if want_type != exp_type:
                    malformed += 1
                    print(f"{it['id']} {name}: malformed readout (reference type {want_type!r}, expected {exp_type!r})",
                          file=sys.stderr)
                    continue
                if got_type != exp_type:
                    malformed += 1
                    print(f"{it['id']} {name}: malformed readout (reply type {got_type!r}, expected {exp_type!r})",
                          file=sys.stderr)
                    continue
            else:
                if not isinstance(want_type, str) or not want_type:
                    malformed += 1
                    print(f"{it['id']} {name}: malformed readout (invalid reference type {want_type!r})",
                          file=sys.stderr)
                    continue
                if "type" in a and got_type != want_type:
                    malformed += 1
                    print(f"{it['id']} {name}: malformed readout (reply type {got_type!r}, expected {want_type!r})",
                          file=sys.stderr)
                    continue
            ref_p, got_p = want.get("probabilities"), a["probabilities"]
            ref_keys = set(ref_p) if isinstance(ref_p, dict) else set()
            got_keys = set(got_p)
            if (not isinstance(ref_p, dict) or not ref_p or not got_p
                    or (exp_keys is not None and ref_keys != exp_keys)
                    or ref_keys != got_keys):
                malformed += 1
                detail = []
                if not got_p:
                    detail.append("empty probabilities")
                if not isinstance(ref_p, dict) or not ref_p:
                    detail.append("invalid reference")
                elif exp_keys is not None and ref_keys != exp_keys:
                    ref_miss = sorted(exp_keys - ref_keys)
                    ref_extra = sorted(ref_keys - exp_keys)
                    if ref_miss:
                        detail.append(f"reference missing keys {ref_miss}")
                    if ref_extra:
                        detail.append(f"reference extra keys {ref_extra}")
                target_keys = exp_keys if exp_keys is not None else ref_keys
                miss_k = sorted(target_keys - got_keys)
                extra_k = sorted(got_keys - target_keys)
                if miss_k:
                    detail.append(f"missing keys {miss_k}")
                if extra_k:
                    detail.append(f"extra keys {extra_k}")
                print(f"{it['id']} {name}: malformed readout ({', '.join(detail)})", file=sys.stderr)
                continue
            if not (all(_valid_prob(v) for v in ref_p.values()) and all(_valid_prob(v) for v in got_p.values())):
                malformed += 1
                print(f"{it['id']} {name}: malformed readout (probabilities must be finite numbers in [0, 1])",
                      file=sys.stderr)
                continue
            rows.append((it["id"], name, want_type, *compare(ref_p, got_p)))
    if not rows:
        raise SystemExit("no readouts compared (every request failed, was cut or came back without answers: "
                         f"{errors} failed, {cut} cut, {missing} answers missing"
                         + (f", {malformed} malformed" if malformed else "") + ")")
    n = len(rows)
    top1 = sum(r[3] for r in rows) / n
    agree = sum(r[4] for r in rows) / n
    worst = max(rows, key=lambda r: r[5])
    options = sum(r[7] for r in rows)
    times.sort()
    print(
        f"basal-selfcheck {__version__}  reference {ref['model']} "
        f"({ref.get('engine', '')}, basal {ref['basal']}): {ref.get('note', '')}"
    )
    print(f"server       {info['name']} ({info['mode']})" + (f"   {note}" if note else ""))
    print(f"requests     {len(ref['items'])}: {len(ref['items']) - cut - errors} compared, {cut} cut by the context "
          f"(usage.truncated), {errors} failed, {missing} answers missing"
          + (f", {malformed} malformed" if malformed else ""))
    print(f"readouts     {n}")
    print(f"top-1        {top1:.4f}   outside near ties (server's top within {TIE} of the reference's top) {agree:.4f}")
    print(f"|dp|         mean {sum(r[6] for r in rows) / options:.4f}   max {worst[5]:.4f} ({worst[0]} {worst[1]})")
    print(f"seconds      p50 {times[len(times) // 2]:.2f}   max {times[-1]:.2f} per request" if times else "")
    for t in ("choice", "noul", "score", "multi", "act", "tool"):
        sub = [r for r in rows if r[2] == t]
        if sub:
            print(f"  {t:<7}    {len(sub):>4} readouts  top-1 {sum(r[3] for r in sub) / len(sub):.4f}  "
                  f"max |dp| {max(r[5] for r in sub):.4f}")
    ok = (agree >= gate and not errors and not missing and not malformed
          and len(ref["items"]) - cut - errors >= len(ref["items"]) / 2)
    print(f"{'PASS' if ok else 'FAIL'}  (gate: agreement outside near ties >= {gate}, no failed request, no missing "
          "or malformed answer, at least half of the requests compared)")
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8000", help="the basal-serve (any --mode) to check")
    ap.add_argument("--reference", help="a reference file, or the name of one shipped with basal")
    ap.add_argument("--gate", type=float, default=0.98)
    ap.add_argument("--note", default="", help="what you test, printed with the result (GPU, driver, quantisation); "
                    "with --make-reference: how the reference was made")
    ap.add_argument("--make-reference", dest="make", metavar="FILE", help="write a reference file from this server")
    add_api_key(ap)
    a = ap.parse_args(argv)
    if a.make:
        return make_reference(a.url, a.make, a.note, a.api_key)
    if not a.reference:
        ap.error("--reference is required (or --make-reference FILE)")
    sys.exit(check(a.url, a.reference, a.gate, a.note, a.api_key))


if __name__ == "__main__":
    main()
