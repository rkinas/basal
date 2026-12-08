"""basal-fit-decisions (experimental): fit decision rules on your own labelled requests, as a running basal-serve
answers them, and report how they do on data the fit never saw.

  basal-fit-decisions fit labelled.jsonl --url http://127.0.0.1:8000 --out RULES.json --report REPORT.json
  basal-fit-decisions fit train.jsonl --test test.jsonl --url http://127.0.0.1:8000 --save-rows rows.jsonl
  basal-fit-decisions fit --from-rows rows.jsonl                  # again, offline, from the saved probabilities
  basal-fit-decisions evaluate RULES.json new.jsonl --url http://127.0.0.1:8000

Input (JSONL): basal-calibrate's labelled requests, one /v1/systemone request per line, whose questions are noul or
score questions with their correct answer in "gold" and the answer space they belong to in "answer_space":
  {"id": "t-17", "state": "...", "group": "customer-17",
   "questions": {"late": {"type": "noul", "instructions": "...", "answer_space": "late-payment", "gold": "yes"},
                 "urg":  {"type": "score", "instructions": "...", "criteria": ["low", "mid", "high"],
                          "answer_space": "urgency", "gold": 2}}}
  An answer space is one question asked of many states (its rule is fitted on all of them); every question of a space
  must be the same question (type, language, instructions, options and option_keys: decision_rules.schema_hash) asked
  the same way (facts, early_exit): two schemas in one space are an error, and a space asked in two ways gets no rule.
  gold and group read as basal-calibrate reads them (group: on the question or the line, else the line's id, else
  the line). Refused, so that nothing is dropped quietly: another question type, ask_if / depends_on, media, think,
  a question without answer_space or gold, and any request the server does not answer.

Collection (--url): every request is sent to the server as it will be served (the probabilities after its option
orders and temperatures, so a server with its calibration, without --think), --concurrency 1 by default; the
inference signature of GET /v1/models (decision_rules.inference_signature) is read before and after, and must not
change. A server whose weights it cannot identify is refused before any request (--mode ollama / llamacpp, or a GGUF
file without its content digest: decision_rules.check_backend). A server without --deterministic can answer a
request slightly differently under load: warned, and recorded in the file, as are its serving numerics (the GPU and
the resolved graph shapes, which are not in the signature: evaluate warns when they differ). --save-rows keeps the
collected probabilities; --from-rows fits or evaluates from them without a server.

Method (fit):
  * split by a hash of the group (a group is never on two sides; the labels play no part): FIT / GATE / FINAL
    60 / 20 / 20, or with --test FIT / GATE 80 / 20 of the training file and FINAL = the test file, which must share
    no id and no group with it;
  * per answer space, on FIT: a noul space needs at least 20 groups and both answers among its golds; a threshold
    from an exact sweep of every breakpoint between its P(true) values (accuracy; equally good thresholds: the one
    nearest 0.5) is compared with the baseline (P(true) >= P(false)) in 5 grouped folds (each fold's threshold swept on
    the other four); a score space needs at least 20 groups, and the expected level rounded half up is compared with
    the argmax level the same way. The change is chosen only with strictly more correct out-of-fold decisions (a tie
    keeps the baseline), and its rule is then fitted on the whole of FIT;
  * retention, on GATE: a one-sided paired bootstrap of the accuracy gain (--draws resamples of whole groups,
    p_boot = (1 + #{gain* <= 0}) / (draws + 1)) paired with a group-level sign-flip test (exact up to 16 groups,
    else --draws random sign patterns), using p = max(p_boot, p_sign_flip) with Holm across the tests at --alpha.
    --retention bundle (default): one test per type over the GATE decisions of all its changed spaces, all kept or all
    back to the baseline; per-space: one test per changed space. A refused change keeps the baseline, with the reason in
    its "fit";
  * the rules file is written, read back (decision_rules.load) and then reported once on FINAL: per space and in
    total the decisions, groups, baseline and rules accuracy, the paired gain with its two-sided 95% bootstrap interval,
    wins and losses (score: also the mean absolute error of each and of the expected level).
"""
import argparse
import asyncio
import datetime
import hashlib
import json
import math
import os
import secrets
import sys
import zlib
from collections import defaultdict
from pathlib import Path

from . import __version__
from . import decision_rules as dr
from .auth import env_certs, proxied
from .cli import add_api_key, headers, pool, positive, refused
from .jsonl import JSONLError, read_lines, write, write_json

ROWS_FORMAT = "basal.decision_rows/1"
REPORT_FORMAT = "basal.decision_rules.report/1"
METRIC = "accuracy"
MIN_GROUPS = 20  # FIT groups an answer space needs to be fitted
FOLDS = 5
SPLIT = (0.6, 0.8)  # FIT below the first, GATE below the second, FINAL above (no --test)
SPLIT_TEST = 0.8  # with --test: FIT below, GATE above
DRAWS, ALPHA = 10_000, 0.05
LABELLED = ("gold", "group", "family", "answer_space", "decision_rule")  # question fields that are not sent
LINE_FIELDS = ("id", "group", "family")  # line fields that are not sent
ROW_KEYS = ("part", "line", "id", "question", "answer_space", "type", "schema_hash", "keys", "gold", "group",
            "explicit_group", "request", "p")


class FitError(ValueError):
    """Input, data or a server answer the fitter refuses: the run stops with its message."""


def problems(errors, what):
    more = f"\n  ... and {len(errors) - 20} more" if len(errors) > 20 else ""
    return FitError(f"{what}: {len(errors)} problem(s)\n  " + "\n  ".join(errors[:20]) + more)


# -- input ---------------------------------------------------------------------------------------------------------
def strict_json(line):
    """One JSON line; a key given twice in an object is a ValueError (json keeps the last one: a labelled question
    or a row's field would be dropped without a word)."""
    return json.loads(line, object_pairs_hook=dr._no_duplicates)


def space_ok(s):
    return dr._id_ok(s) and not s.startswith(dr.BUILTIN_PREFIX)


def served_state(rec):
    """The state basal-serve reads the request's questions over: with "facts": "auto", the facts appended (the
    language of its questions is detected on the state before facts are appended)."""
    state = rec["state"]
    if rec.get("facts") != "auto":
        return state
    from .facts import MAX_CHARS, inject
    text = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)
    return inject(text) if len(text) <= MAX_CHARS else text  # (longer: the server refuses it)


def read_labelled(path, part):
    """Labelled JSONL -> (requests to send, decisions). Raises FitError listing every problem with its line."""
    from .calibrate import gold_index
    from .prompt import lang_of
    from .server import to_items
    errors, bodies, decisions = [], [], []
    for n, line in enumerate(read_lines(path), 1):
        if not line.strip():
            continue
        try:
            rec = strict_json(line)
        except ValueError as e:
            errors.append(f"line {n}: not JSON ({getattr(e, 'msg', e)})")
            continue
        if not isinstance(rec, dict) or "state" not in rec or not isinstance(rec.get("questions"), dict) \
                or not rec["questions"]:
            errors.append(f'line {n}: a request needs "state" and a non-empty "questions" object')
            continue
        where = f"line {n}" + (f" (id {rec['id']})" if rec.get("id") is not None else "")
        if rec.get("facts", "off") not in dr.FACTS:
            errors.append(f'{where}: facts must be "off" or "auto"')
            continue
        if rec.get("media") is not None or rec.get("images") is not None:
            errors.append(f"{where}: requests with media are not supported by decision rules")
            continue
        if rec.get("think", "off") != "off":
            errors.append(f'{where}: decision rules are fitted on answers without think ("think": "off")')
            continue
        body = {k: v for k, v in rec.items() if k not in LINE_FIELDS}
        body["questions"] = {}
        raw_state = rec["state"]
        raw_text = raw_state if isinstance(raw_state, str) else json.dumps(raw_state, ensure_ascii=False)
        state_pl = (lang_of(raw_text) == "pl") if not rec.get("lang") else None
        try:
            state = served_state(rec)
        except Exception as e:  # noqa: BLE001 (a state the facts cannot read: the server would refuse it too)
            errors.append(f"{where}: {e}")
            continue
        for name, q in rec["questions"].items():
            at = f"{where}, question {name!r}"
            if not isinstance(q, dict):
                errors.append(f"{at}: not an object")
                continue
            t = q.get("type", "choice")
            if t not in dr.TYPES:
                errors.append(f"{at}: type {t!r} (decision rules apply to noul and score questions)")
                continue
            if "ask_if" in q or "depends_on" in q:
                errors.append(f"{at}: ask_if / depends_on are not supported by decision rules")
                continue
            if "gold" not in q:
                errors.append(f'{at}: no "gold" answer')
                continue
            space = q.get("answer_space")
            if not isinstance(space, str) or not space_ok(space):
                errors.append(f'{at}: "answer_space" must name its answer space (a non-empty printable string of at '
                              f"most {dr.MAX_ID} characters, not starting with {dr.BUILTIN_PREFIX!r})")
                continue
            clean = {k: v for k, v in q.items() if k not in LABELLED}
            try:
                item = to_items(state, {name: clean}, 255, force_lang=rec.get("lang"), state_pl=state_pl)[0]
                gold = gold_index(q, item)
            except (ValueError, KeyError, TypeError) as e:
                errors.append(f"{at}: {str(e).removeprefix(f'question {name!r}: ')}")
                continue
            body["questions"][name] = clean
            explicit = next((x for x in (q.get("group"), rec.get("group"), rec.get("id")) if x is not None), None)
            decisions.append(dict(part=part, line=n, id=None if rec.get("id") is None else str(rec["id"]),
                                  question=name, answer_space=space, type=t, schema_hash=dr.schema_hash(item),
                                  keys=[str(k) for k in item["keys"]], gold=gold,
                                  group=str(n) if explicit is None else str(explicit),
                                  explicit_group=explicit is not None, req=len(bodies)))
        bodies.append(body)
    if errors:
        raise problems(errors, path)
    if not decisions:
        raise FitError(f"{path}: no labelled questions")
    return bodies, decisions


# -- collection ----------------------------------------------------------------------------------------------------
def base_url(url):
    return url.rstrip("/").removesuffix("/v1/systemone").removesuffix("/v1/basal")


def model_entry(base, api_key):
    """GET /v1/models of the server -> its first model entry; refuses a blending router."""
    import httpx
    try:
        r = httpx.get(base + "/v1/models", timeout=30, headers=headers(api_key), trust_env=proxied(base),
                      **env_certs(base))
        why = refused(base, r.status_code, api_key)
        if why:
            raise FitError(why)
        r.raise_for_status()
        data = r.json()
        if isinstance(data, dict) and data.get("blend"):
            raise FitError(f"{base}: the server blends multiple models (router blend): decision rules cannot bind "
                           "blended probabilities to a single replica's inference signature (collect from each "
                           "replica directly)")
        return data["models"][0]
    except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as e:
        if isinstance(e, FitError):
            raise
        raise FitError(f"{base}: no basal server answers GET /v1/models ({e})") from None


def _active_routing(caps):
    """Names of active multi-model routing features advertised by GET /v1/capabilities, or []."""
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
    if not reasons:
        rm = caps.get("router_models")
        if isinstance(rm, dict) and any(rm.values()):
            reasons.append(", ".join(k for k, v in rm.items() if v))
    return reasons


def check_no_blend(base, api_key):
    """Refuse a routing router (blend, cascade, fallback, script routes) via GET /v1/capabilities when served."""
    import httpx
    try:
        r = httpx.get(base + "/v1/capabilities", timeout=30, headers=headers(api_key), trust_env=proxied(base),
                      **env_certs(base))
        if getattr(r, "status_code", None) == 200:
            reasons = _active_routing(r.json())
            if reasons:
                raise FitError(f"{base}: the server uses {', '.join(reasons)}: decision rules cannot bind routed or "
                               "replaced probabilities to a single replica's inference signature (collect from each "
                               "replica directly)")
    except FitError:
        raise
    except Exception:  # noqa: BLE001 (server may not serve /v1/capabilities)
        pass


async def post_all(endpoint, bodies, concurrency, api_key):
    """Every request to the server -> its JSON answer, or the error (an Exception) it got."""
    import httpx
    sem, done, step = asyncio.Semaphore(concurrency), 0, max(1, len(bodies) // 10)
    async with httpx.AsyncClient(timeout=600, headers=headers(api_key), trust_env=proxied(endpoint),
                                 **env_certs(endpoint), limits=pool(concurrency)) as c:
        async def one(b):
            nonlocal done
            async with sem:
                try:
                    r = await c.post(endpoint, json=b)
                    out = r.json() if r.status_code == 200 else RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
                except Exception as e:  # noqa: BLE001 (every failure is reported, none dropped)
                    out = e
            done += 1
            if done % step == 0 or done == len(bodies):
                print(f"  {done}/{len(bodies)} requests", file=sys.stderr, flush=True)
            return out
        return await asyncio.gather(*(one(b) for b in bodies))


def is_probability(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and 0 <= x <= 1


def deterministic_warning(entry):
    d = entry.get("deterministic")
    if d is True:
        return None
    how = "does not run --deterministic" if d is False else "does not say whether it runs --deterministic"
    return (f"warning: the server {how}: requests batched together can get slightly different probabilities, so the "
            "rules are fitted on noisy answers (start basal-serve with --deterministic to collect)")


def collect(url, parts, concurrency, api_key):
    """The labelled requests of each part ({part: (bodies, decisions)}) through the server -> (header, rows)."""
    base = base_url(url)
    before = model_entry(base, api_key)
    check_no_blend(base, api_key)
    sig = dr.inference_signature(before)
    try:
        dr.check_backend(sig)
    except dr.DecisionRulesError as e:
        raise FitError(f"{base}: {e}") from None
    if sig["think"] not in (None, "off"):
        raise FitError(f"{base}: the server runs --think, so requests without \"think\" reason before they are "
                       "answered: decision rules are fitted on answers without think (start it without --think)")
    warning = deterministic_warning(before)
    if warning:
        print(warning, file=sys.stderr)
    expected_model = before.get("name") if isinstance(before.get("name"), str) and before.get("name") else None
    rows, errors = [], []
    for part, (bodies, decisions) in parts.items():
        print(f"{part}: {len(bodies)} requests, {len(decisions)} labelled decisions", file=sys.stderr)
        answers = asyncio.run(post_all(base + "/v1/systemone", bodies, concurrency, api_key))
        rows += answer_rows(decisions, bodies, answers, before.get("early_exit_default"), errors,
                            expected_model=expected_model)
    after = dr.inference_signature(model_entry(base, api_key))
    diff = dr.signature_diff(sig, after)
    if diff:
        raise FitError(f"{base}: the server's inference signature changed during the collection ({', '.join(diff)}): "
                       "collect again on a server that keeps its setup")
    if errors:
        raise problems(errors, f"{base}: requests without a usable answer")
    header = {"format": ROWS_FORMAT, "experimental": True, "basal_version": __version__, "inference_signature": sig,
              "deterministic": before.get("deterministic"), "serving_numerics": before.get("serving_numerics")}
    return header, rows


def _routed_response_reason(r, expected_model=None):
    """Why a server response cannot bind to one replica's inference signature (blend, cascade escalation, fallback,
    or another replica's model name), or None."""
    if not isinstance(r, dict):
        return None
    exp = expected_model if isinstance(expected_model, str) and expected_model else None
    resp_model = r.get("model")
    if exp and isinstance(resp_model, str) and resp_model and resp_model != exp:
        return f"the server answered with model {resp_model!r} instead of {exp!r} (routed to another replica)"
    answers = r.get("answers")
    if not isinstance(answers, dict):
        return None
    has_resp_routing = bool(r.get("fallback")) or bool(r.get("cascade"))
    for qn, ans in answers.items():
        if not isinstance(ans, dict):
            continue
        if "blend" in ans:
            return f'question {qn!r}: the server returned a blended answer ("blend" in answer)'
        answered_by = ans.get("answered_by")
        if answered_by is not None and answered_by != "first":
            return f'question {qn!r}: the server returned a replaced answer ("answered_by": {answered_by!r})'
        if "basal" in ans:
            return f'question {qn!r}: the server returned a fallback-replaced answer ("basal" in answer)'
        ans_model = ans.get("model")
        if exp and isinstance(ans_model, str) and ans_model and ans_model != exp:
            return f"question {qn!r}: the server answered with model {ans_model!r} instead of {exp!r}"
        if ans.get("calibrated") is False and (
                has_resp_routing or answered_by is not None or isinstance(ans_model, str)):
            return f'question {qn!r}: the server returned an uncalibrated replaced answer ("calibrated": false)'
    return None


def answer_rows(decisions, bodies, answers, early_exit_default, errors, expected_model=None):
    """Decisions + the server's answers -> rows (probabilities over the decision's keys, in order); a failed request or
    an answer without finite probabilities for exactly its keys goes to errors."""
    rows, failed = [], set()
    for d in decisions:
        r, at = answers[d["req"]], f"{d['part']} line {d['line']}, question {d['question']!r}"
        if isinstance(r, Exception):
            if d["req"] not in failed:
                failed.add(d["req"])
                errors.append(f"{d['part']} line {d['line']}: {r}")
            continue
        why = _routed_response_reason(r, expected_model)
        if why:
            raise FitError(f"{d['part']} line {d['line']}: {why}: decision rules cannot bind routed or replaced "
                           "probabilities to a single replica's inference signature (collect from each replica directly)")
        a = (r.get("answers") or {}).get(d["question"]) if isinstance(r, dict) else None
        p = a.get("probabilities") if isinstance(a, dict) else None
        if not isinstance(p, dict) or set(p) != set(d["keys"]) or not all(
                is_probability(p[k]) for k in d["keys"]):
            errors.append(f"{at}: no probabilities over its keys {d['keys']} in the answer")
            continue
        cond = dr.request_conditions(bodies[d["req"]], early_exit_default)
        rows.append({**{k: d[k] for k in ROW_KEYS if k in d}, "request": cond,
                     "p": [float(p[k]) for k in d["keys"]]})
    return rows


# -- rows ----------------------------------------------------------------------------------------------------------
def row_problem(r):
    """Why a saved row is not one (None when it is)."""
    if not isinstance(r, dict) or set(r) != set(ROW_KEYS):
        return f"a row has the fields {', '.join(ROW_KEYS)}"
    if r["part"] not in ("train", "test") or not isinstance(r["line"], int) or not isinstance(r["question"], str):
        return "part (train / test), line and question"
    if not (r["id"] is None or isinstance(r["id"], str)) or not isinstance(r["group"], str) \
            or not isinstance(r["explicit_group"], bool):
        return "id, group and explicit_group"
    if not isinstance(r["answer_space"], str) or not space_ok(r["answer_space"]) or r["type"] not in dr.TYPES:
        return "answer_space and type"
    if not dr._is_sha256(r["schema_hash"]):
        return "schema_hash"
    keys, p, g = r["keys"], r["p"], r["gold"]
    if not isinstance(keys, list) or len(keys) < 2 or not all(isinstance(k, str) for k in keys) \
            or len(set(keys)) != len(keys) or (r["type"] == "noul" and keys != ["true", "false"]):
        return "keys"
    if not isinstance(p, list) or len(p) != len(keys) or not all(is_probability(x) for x in p):
        return "p (a probability per key, 0 to 1)"
    if isinstance(g, bool) or not isinstance(g, int) or not 0 <= g < len(keys):
        return "gold (the index of the correct key)"
    if not dr._conditions_ok(r["request"]) or r["request"]["media"] is not False:
        return "request (facts, early_exit, media: false)"
    return None


def save_rows(path, header, rows):
    write(path, [header] + rows)


def load_rows(path):
    """A --save-rows file -> (header, rows); FitError naming every bad line."""
    lines = [x for x in enumerate(read_lines(path), 1) if x[1].strip()]
    if not lines:
        raise FitError(f"{path}: empty")
    try:
        header = strict_json(lines[0][1])
    except ValueError as e:
        raise FitError(f"{path}: line {lines[0][0]}: not JSON ({getattr(e, 'msg', e)})") from None
    if isinstance(header, dict) and isinstance(header.get("inference_signature"), dict):
        header["inference_signature"] = dr.with_added_fields(header["inference_signature"])
    if not isinstance(header, dict) or header.get("format") != ROWS_FORMAT \
            or not isinstance(header.get("inference_signature"), dict) \
            or any(k not in header["inference_signature"] for k in dr.SIGNATURE_FIELDS):
        raise FitError(f"{path}: not a rows file of basal-fit-decisions (its first line: format {ROWS_FORMAT!r} and "
                       "the inference_signature)")
    rows, errors = [], []
    for n, line in lines[1:]:
        try:
            r = strict_json(line)
        except ValueError as e:
            errors.append(f"line {n}: not JSON ({getattr(e, 'msg', e)})")
            continue
        why = row_problem(r)
        if why:
            errors.append(f"line {n}: {why}")
            continue
        rows.append(r)
    if errors:
        raise problems(errors, path)
    if not rows:
        raise FitError(f"{path}: no rows")
    return header, rows


# -- split ---------------------------------------------------------------------------------------------------------
def unit(salt, group):
    """A number in [0, 1) from the group alone (sha256): the same group always lands on the same side."""
    return int.from_bytes(hashlib.sha256(f"{salt}\0{group}".encode("utf-8")).digest()[:8], "big") / 2.0**64


def group_key(r):
    """The group a row is resampled and split with: its given group (or id), else its line, apart from given ones."""
    return ("g:" if r["explicit_group"] else "line:") + r["group"]


def split_of(r, with_test):
    if r["part"] == "test":
        return "final"
    u = unit("basal.decision_rules/split", group_key(r))
    if with_test:
        return "fit" if u < SPLIT_TEST else "gate"
    return "fit" if u < SPLIT[0] else "gate" if u < SPLIT[1] else "final"


def fold_of(r):
    return int.from_bytes(hashlib.sha256(f"basal.decision_rules/fold\0{group_key(r)}".encode("utf-8")).digest()[:8],
                          "big") % FOLDS


def check_overlap(rows):
    """Training and test rows that share an id or a given group: FitError."""
    ids, groups = defaultdict(set), defaultdict(set)
    for r in rows:
        if r["id"] is not None:
            ids[r["part"]].add(r["id"])
        if r["explicit_group"]:
            groups[r["part"]].add(r["group"])
    both_ids, both_groups = ids["train"] & ids["test"], groups["train"] & groups["test"]
    if both_ids or both_groups:
        what = []
        if both_ids:
            what.append(f"{len(both_ids)} id(s) ({', '.join(sorted(both_ids)[:5])})")
        if both_groups:
            what.append(f"{len(both_groups)} group(s) ({', '.join(sorted(both_groups)[:5])})")
        raise FitError(f"the training and the test data share {' and '.join(what)}: the test must be data the fit "
                       "never saw")


def spaces_of(rows):
    """Rows by answer space -> {space: rows}; FitError for a space with two schemas (or types, or keys)."""
    by, errors = defaultdict(list), []
    for r in rows:
        by[r["answer_space"]].append(r)
    for space, rs in by.items():
        schemas = {(r["schema_hash"], r["type"], tuple(r["keys"])) for r in rs}
        if len(schemas) > 1:
            lines = ", ".join(sorted({f"{r['part']} line {r['line']}" for r in rs})[:6])
            errors.append(f"answer space {space!r} holds {len(schemas)} different questions ({lines}): a space is one "
                          "question (type, language, instructions, options and option_keys)")
    if errors:
        raise problems(errors, "answer spaces")
    return dict(by)


# -- decisions -----------------------------------------------------------------------------------------------------
def probs_of(r):
    return dict(zip(r["keys"], r["p"]))


def correct(rule, r):
    key, _ = dr.decide(rule, r["keys"], probs_of(r))
    return int(r["keys"].index(key) == r["gold"])


def baseline_rule(t):
    return dr.Rule("baseline", t, "baseline")


def midpoint(a, b):
    """A threshold between two adjacent P(true) values a < b that splits them as they are: a < t <= b."""
    m = a + (b - a) / 2
    return m if a < m <= b else b


def sweep(rows):
    """The exact breakpoint sweep of a noul space: every threshold that splits its P(true) values differently ->
    the most accurate one (rule "true" iff P(true) >= t); equally accurate ones: the nearest to 0.5, then the lower."""
    pts = sorted((r["p"][0], 1 - r["gold"]) for r in rows)  # (P(true), 1 when the gold is true)
    vals = sorted({p for p, _ in pts})
    pos_below, neg_below, i = {}, {}, 0
    pos = neg = 0
    for v in vals:  # the golds below each distinct value
        while i < len(pts) and pts[i][0] < v:
            pos, neg, i = pos + pts[i][1], neg + 1 - pts[i][1], i + 1
        pos_below[v], neg_below[v] = pos, neg
    total_pos = sum(y for _, y in pts)
    cands = []
    for k, v in enumerate(vals):  # "true" iff p >= v: right on the true golds at or above, the false ones below
        t = v / 2 if k == 0 else midpoint(vals[k - 1], v)
        cands.append((total_pos - pos_below[v] + neg_below[v], t))
    if vals[-1] < 1.0:  # every answer "false"
        cands.append((len(pts) - total_pos, midpoint(vals[-1], 1.0)))
    best = max(c for c, _ in cands)
    return min((abs(t - 0.5), t) for c, t in cands if c == best)[1]


def candidate(space_type, fit_rows):
    """The changed rule a space's FIT rows propose (noul: the swept threshold; score: round)."""
    if space_type == "noul":
        return dr.Rule("candidate", "noul", "threshold", sweep(fit_rows))
    return dr.Rule("candidate", "score", "round")


def cross_validate(space_type, fit_rows):
    """5 grouped folds within FIT -> (correct out-of-fold decisions of the baseline, of the change, per fold)."""
    base, folds = baseline_rule(space_type), defaultdict(list)
    for r in fit_rows:
        folds[fold_of(r)].append(r)
    per_fold = []
    for f in range(FOLDS):
        held = folds.get(f, [])
        if not held:
            continue
        train = [r for g, rs in folds.items() if g != f for r in rs]
        rule = candidate(space_type, train) if train else base
        per_fold.append({"fold": f, "n": len(held), "candidate": rule.parameters,
                         "baseline": sum(correct(base, r) for r in held), "changed": sum(correct(rule, r) for r in held)})
    return sum(x["baseline"] for x in per_fold), sum(x["changed"] for x in per_fold), per_fold


# -- bootstrap -----------------------------------------------------------------------------------------------------
def gains(rule, rows):
    """Per decision: correct under the rule minus correct under the baseline (the paired gain), and its group."""
    base = baseline_rule(rows[0]["type"]) if rows else None
    return [correct(rule, r) - correct(base, r) for r in rows], [group_key(r) for r in rows]


def bootstrap(delta, groups, draws, seed, label):
    """The paired gain (mean over decisions) of `draws` resamples of whole groups -> (gain, resampled gains)."""
    import numpy as np
    uniq, inv = np.unique(np.array(groups, dtype=object).astype(str), return_inverse=True)
    s = np.bincount(inv, weights=np.asarray(delta, dtype=float), minlength=len(uniq))
    n = np.bincount(inv, minlength=len(uniq)).astype(float)
    G = len(uniq)
    rng = np.random.default_rng([seed, zlib.crc32(label.encode("utf-8"))])
    out, chunk = np.empty(draws), max(1, min(draws, 2_000_000 // G))
    for start in range(0, draws, chunk):
        w = rng.multinomial(G, np.full(G, 1.0 / G), size=min(chunk, draws - start)).astype(float)
        out[start:start + len(w)] = (w @ s) / (w @ n)
    return float(s.sum() / n.sum()), out


FLIP_EXACT = 16  # GATE groups up to which every sign pattern is enumerated (2^16); above, `draws` random ones


def sign_flip_p(delta, groups, draws, seed, label):
    """The one-sided p of a group-level sign-flip test of no gain: the share of sign patterns of the groups' summed
    gains whose total reaches the observed one. Exact (every pattern, 2^-G at the least) up to FLIP_EXACT groups, else
    (1 + #) / (draws + 1) over seeded random patterns. Valid with few groups, where the bootstrap is not: one or two
    groups whose gains are all positive give a bootstrap p of 1 / (draws + 1)."""
    import numpy as np
    uniq, inv = np.unique(np.array(groups, dtype=object).astype(str), return_inverse=True)
    s = np.bincount(inv, weights=np.asarray(delta, dtype=float), minlength=len(uniq))
    G, total = len(uniq), float(s.sum())
    tol = 1e-9 * max(1.0, float(np.abs(s).sum()))
    if G <= FLIP_EXACT:
        signs = 1 - 2 * ((np.arange(2 ** G)[:, None] >> np.arange(G)) & 1)
        return float(np.mean(signs @ s >= total - tol))
    rng = np.random.default_rng([seed, zlib.crc32(label.encode("utf-8")), 1])
    hits, chunk = 0, max(1, min(draws, 2_000_000 // G))
    for start in range(0, draws, chunk):
        signs = 1 - 2 * rng.integers(0, 2, size=(min(chunk, draws - start), G))
        hits += int(np.sum(signs @ s >= total - tol))
    return (1 + hits) / (draws + 1)


def summary_of(delta, groups, draws, seed, label):
    """The paired gain, its two-sided 95% interval and the one-sided p of no gain: the larger of the bootstrap's,
    (1 + #{gain* <= 0}) / (B + 1), and the group-level sign-flip test's (sign_flip_p), which holds with few GATE groups
    (the bootstrap alone kept rules on noise there: about 40% of the time with one group at alpha 0.05)."""
    if not delta:
        return {"n": 0, "groups": 0, "gain": None, "ci95": None, "p": 1.0}
    import numpy as np
    gain, boot = bootstrap(delta, groups, draws, seed, label)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p_boot = float((1 + int(np.sum(boot <= 0))) / (draws + 1))
    return {"n": len(delta), "groups": len(set(groups)), "gain": gain, "ci95": [float(lo), float(hi)],
            "p": max(p_boot, sign_flip_p(delta, groups, draws, seed, label))}


def holm(ps):
    """Holm's step-down adjusted p-values, in the order given."""
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


# -- fit -----------------------------------------------------------------------------------------------------------
def conditions_of(rs):
    """The request conditions of a space's FIT and GATE rows -> (the one value, None) or (None, why: they differ, or
    there are none). FINAL rows never take part: they are checked against it once the fit is done (check_final)."""
    if not rs:
        return None, "no FIT or GATE decisions"
    seen = {json.dumps(r["request"], sort_keys=True) for r in rs}
    if len(seen) == 1:
        return rs[0]["request"], None
    return None, ("its FIT and GATE requests differ in " + ", ".join(
        k for k in dr.REQUEST_FIELDS if len({json.dumps(r["request"][k]) for r in rs}) > 1)
        + " (a rule applies to requests asked one way)")


def check_final(records):
    """FINAL rows asked otherwise than their space's FIT and GATE rows (another facts mode, early-exit policy or media):
    its rule could never be served on them, so FINAL cannot report it -> FitError listing them."""
    errors = []
    for space, rec in sorted(records.items()):
        for r in rec["parts"]["final"]:
            diff = [k for k in dr.REQUEST_FIELDS if r["request"][k] != rec["request"][k]]
            if diff:
                errors.append(f"{r['part']} line {r['line']}, question {r['question']!r} (answer space {space!r}): "
                              + ", ".join(f"{k} {json.dumps(r['request'][k])}" for k in diff)
                              + ", its FIT and GATE requests: " + ", ".join(f"{k} {json.dumps(rec['request'][k])}"
                                                                          for k in diff))
    if errors:
        raise problems(errors, "FINAL decisions asked otherwise than their rule was fitted on (it could never be "
                               "served on them)")


def fit_spaces(rows, a):
    """Rows (train and test) -> (per space: its fit record, kept rules, the GATE tests, refused spaces)."""
    with_test = any(r["part"] == "test" for r in rows)
    if with_test:
        check_overlap(rows)
        trained = {r["answer_space"] for r in rows if r["part"] == "train"}
        only = sorted({r["answer_space"] for r in rows if r["part"] == "test"} - trained)
        if only:
            raise FitError(f"answer space(s) {', '.join(map(repr, only[:10]))} are in the test data only")
    spaces, records, refused = spaces_of(rows), {}, {}
    for space, rs in sorted(spaces.items()):
        parts = {p: [r for r in rs if split_of(r, with_test) == p] for p in ("fit", "gate", "final")}
        cond, why = conditions_of(parts["fit"] + parts["gate"])
        if why:
            refused[space] = why
            continue
        t = rs[0]["type"]
        fit_rows = parts["fit"]
        n_groups, golds = len({group_key(r) for r in fit_rows}), {r["gold"] for r in fit_rows}
        rec = {"type": t, "schema_hash": rs[0]["schema_hash"], "keys": rs[0]["keys"], "request": cond, "parts": parts,
               "fit": {"n": len(fit_rows), "groups": n_groups}}
        records[space] = rec
        small = n_groups < MIN_GROUPS or (t == "noul" and golds != {0, 1})
        if small:
            need = f"at least {MIN_GROUPS} FIT groups" + (" with both answers among the golds" if t == "noul" else "")
            rec.update(status="too_small", method="baseline", reason=f"needs {need}: has {n_groups} group(s)"
                       + (f", golds {sorted('true' if g == 0 else 'false' for g in golds)}" if t == "noul" else ""))
            continue
        b, c, per_fold = cross_validate(t, fit_rows)
        rec["cv"] = {"folds": FOLDS, "baseline_correct": b, "changed_correct": c, "per_fold": per_fold}
        if c <= b:
            rec.update(status="unchanged", method="baseline" if t == "noul" else "argmax",
                       reason=f"the change was not better out of fold on FIT ({c} vs {b} correct; a tie keeps the "
                              "baseline)")
            continue
        rule = candidate(t, fit_rows)
        rec.update(status="tested", candidate=rule)
    tests = retention(records, a)
    return records, tests, refused, with_test


def retention(records, a):
    """GATE tests of the spaces whose change won on FIT: per type (bundle) or per space; Holm across the tests. Sets
    each tested space's status to kept or refused."""
    tested = sorted(s for s, r in records.items() if r["status"] == "tested")
    if a.retention == "bundle":
        groups_ = [(f"bundle:{t}", [s for s in tested if records[s]["type"] == t]) for t in dr.TYPES]
        groups_ = [g for g in groups_ if g[1]]
    else:
        groups_ = [(s, [s]) for s in tested]
    tests = []
    for label, members in groups_:
        delta, grp = [], []
        for s in members:
            d, g = gains(records[s]["candidate"], records[s]["parts"]["gate"])
            delta += d
            grp += g
        tests.append(dict(name=label, spaces=members, **summary_of(delta, grp, a.draws, a.seed, label)))
    for test, adj in zip(tests, holm([x["p"] for x in tests])):
        test["p_holm"] = adj
        test["kept"] = adj <= a.alpha and test["gain"] is not None and test["gain"] > 0
        for s in test["spaces"]:
            rec = records[s]
            gate = {k: test[k] for k in ("name", "n", "groups", "gain", "ci95", "p", "p_holm")}
            if a.retention == "bundle":
                gate["space"] = summary_of(*gains(rec["candidate"], rec["parts"]["gate"]), a.draws, a.seed, s)
            rec["gate"] = gate
            if test["kept"]:
                rule = rec["candidate"]
                rec.update(status="kept", method=rule.method, reason=f"a gain on GATE ({test['name']}: p_holm "
                                                                     f"{adj:.4g} <= {a.alpha})")
            else:
                why = "no GATE decisions" if test["n"] == 0 else f"p_holm {adj:.4g} > {a.alpha}" if adj > a.alpha \
                    else "no gain"
                rec.update(status="refused", method="baseline", reason=f"refused on GATE ({test['name']}: {why})")
    return tests


def rule_entry(space, rec):
    """A space's fit record -> its entry of the rules file."""
    cand = rec.get("candidate")
    params = cand.parameters if rec["status"] == "kept" else {}
    fit = {"status": rec["status"], "reason": rec["reason"], "fit": rec["fit"]}
    if "cv" in rec:
        fit["cv"] = {k: rec["cv"][k] for k in ("folds", "baseline_correct", "changed_correct")}
    if cand is not None:
        fit["candidate"] = {"method": cand.method, "parameters": cand.parameters}
    if "gate" in rec:
        fit["gate"] = {k: v for k, v in rec["gate"].items() if k != "space"}
    return {"answer_space": space, "type": rec["type"], "schema_hash": rec["schema_hash"], "method": rec["method"],
            "parameters": params, "request": rec["request"], "fit": fit}


def sha256_of(paths):
    return {k: hashlib.sha256(Path(p).read_bytes()).hexdigest() for k, p in paths.items() if p}


def rules_data(records, header, a, sources, tests, refused, with_test):
    rules = {s: rule_entry(s, rec) for s, rec in records.items()}
    if not rules:
        raise FitError("no answer space can take a rule: " + "; ".join(f"{s}: {w}" for s, w in refused.items()))
    sig = header["inference_signature"]
    rid = a.id or "decision-rules-" + hashlib.sha256(dr._canonical([sig, rules]).encode("utf-8")).hexdigest()[:12]
    if not dr._id_ok(rid):
        raise FitError(f"--id {rid!r}: a non-empty printable string of at most {dr.MAX_ID} characters")
    created = datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    prov = {"tool": "basal-fit-decisions", "sources_sha256": sources, "deterministic": header.get("deterministic"),
            "serving_numerics": header.get("serving_numerics"),
            "split": ("FIT / GATE 80 / 20 of the training data, FINAL = the test data" if with_test else
                      "FIT / GATE / FINAL 60 / 20 / 20"),
            "grouping": "sha256 of the group", "folds": FOLDS, "min_groups": MIN_GROUPS, "retention": a.retention,
            "alpha": a.alpha, "draws": a.draws, "seed": a.seed,
            "tests": [{k: t[k] for k in ("name", "spaces", "n", "groups", "gain", "ci95", "p", "p_holm", "kept")}
                      for t in tests],
            "refused_spaces": refused}
    return {"format": dr.FORMAT, "id": rid, "experimental": True, "created": created, "basal_version": __version__,
            "inference_signature": sig, "metric": METRIC, "rules": rules, "provenance": prov}


# -- evaluation ----------------------------------------------------------------------------------------------------
def rule_of(rules, r):
    """The frozen file's rule for a row, as basal-serve resolves it (the schema, the request conditions)."""
    rule = rules.rules.get(r["answer_space"])
    if rule is None:
        raise dr.DecisionRulesError("unknown_rule", f"answer space {r['answer_space']!r} has no rule in "
                                                    f"{rules.id!r}")
    if rule.schema_hash != r["schema_hash"] or rule.type != r["type"]:
        raise dr.DecisionRulesError("schema_mismatch", f"answer space {r['answer_space']!r}: the rule was fitted on "
                                                       "another question")
    dr.check_request(rule, r["request"], {"name": r["question"]})
    return rule


def measure(rows, rule_for, draws, seed, label):
    """Rows and their rules -> n, groups, baseline and rules accuracy, the paired gain with its 95% interval, wins and
    losses (score: the mean absolute errors)."""
    if not rows:
        return {"n": 0}
    base_c, rule_c, err = [], [], defaultdict(float)
    for r in rows:
        rule, base = rule_for(r), baseline_rule(r["type"])
        b, c = correct(base, r), correct(rule, r)
        base_c.append(b)
        rule_c.append(c)
        if r["type"] == "score":
            p = probs_of(r)
            for name, rl in (("baseline", base), ("rules", rule)):
                err[name] += abs(r["keys"].index(dr.decide(rl, r["keys"], p)[0]) - r["gold"])
            err["expected_level"] += abs(sum(i * x for i, x in enumerate(r["p"])) - r["gold"])
    delta = [c - b for b, c in zip(base_c, rule_c)]
    s = summary_of(delta, [group_key(r) for r in rows], draws, seed, label)
    out = {"n": len(rows), "groups": s["groups"], "baseline": sum(base_c) / len(rows), "rules": sum(rule_c) / len(rows),
           "gain": s["gain"], "ci95": s["ci95"], "wins": delta.count(1), "losses": delta.count(-1)}
    n_score = sum(r["type"] == "score" for r in rows)
    if n_score:
        out["mae"] = {k: v / n_score for k, v in err.items()}
    return out


def evaluate_rows(rules, rows, draws, seed, no_rule=()):
    """Every row under the frozen file -> {spaces: {space: measures}, total}. The rows of the spaces in no_rule (the
    fit gave them none) are decided as without a rule, the baseline (their gain 0) and count in the total; another
    row without a rule is a FitError."""
    def rule_for(r):
        return baseline_rule(r["type"]) if r["answer_space"] in no_rule else rule_of(rules, r)
    errors = []
    for r in rows:
        try:
            rule_for(r)
        except dr.DecisionRulesError as e:
            errors.append(f"{r['part']} line {r['line']}, question {r['question']!r}: {e}")
    if errors:
        raise problems(errors, f"decision rules {rules.id!r}")
    by = defaultdict(list)
    for r in rows:
        by[r["answer_space"]].append(r)
    spaces = {s: measure(rs, rule_for, draws, seed, f"final:{s}") for s, rs in sorted(by.items())}
    return {"spaces": spaces, "total": measure(rows, rule_for, draws, seed, "final:total")}


# -- report --------------------------------------------------------------------------------------------------------
def pct(x):
    return "-" if x is None else f"{100 * x:.1f}%"


def signed(x):
    return "-" if x is None else f"{100 * x:+.1f}"


def text_summary(report, out, report_path):
    lines = [f"decision rules {report['rules_id']} (experimental), on {report['evaluated_on']}:"]
    spaces = report["spaces"]
    w = max([len(s) for s in spaces] + [len("answer space"), len("total")])
    lines.append(f"  {'answer space':<{w}}  type   rule            status      n      baseline  rules   gain [95% CI]")
    for s, sp in spaces.items():
        m = sp.get("final") or {"n": 0}
        rule = (sp["method"] or "no rule") + (f" {sp['parameters']['threshold']:.4g}" if sp.get("parameters") else "")
        ci = f" [{signed(m['ci95'][0])}, {signed(m['ci95'][1])}]" if m.get("ci95") else ""
        lines.append(f"  {s:<{w}}  {sp['type']:<5}  {rule:<14}  {sp['status']:<10}  {m['n']:<5}  "
                     f"{pct(m.get('baseline')):<8}  {pct(m.get('rules')):<6}  {signed(m.get('gain'))}{ci}")
    t = report["total"]
    if t.get("n"):
        ci = f" [{signed(t['ci95'][0])}, {signed(t['ci95'][1])}]" if t.get("ci95") else ""
        lines.append(f"  {'total':<{w}}  {'':<5}  {'':<14}  {'':<10}  {t['n']:<5}  {pct(t['baseline']):<8}  "
                     f"{pct(t['rules']):<6}  {signed(t['gain'])}{ci}  ({t['wins']} wins, {t['losses']} losses)")
    for s, why in report.get("refused_spaces", {}).items():
        lines.append(f"  {s}: no rule ({why}): its decisions count as the baseline's")
    lines.append("  (gain: points of accuracy; baseline: the MAP answer the calibration certifies)")
    written = [x for x in (out, report_path) if x]
    if written:
        lines.append("  written: " + ", ".join(map(str, written)))
    return "\n".join(lines)


def space_report(space, rec):
    out = {"type": rec["type"], "method": rec["method"],
           "parameters": rec["candidate"].parameters if rec["status"] == "kept" else {},
           "status": rec["status"], "reason": rec["reason"], "request": rec["request"], "fit": rec["fit"]}
    for k in ("cv", "gate"):
        if k in rec:
            out[k] = rec[k]
    if rec.get("candidate") is not None:
        out["candidate"] = {"method": rec["candidate"].method, "parameters": rec["candidate"].parameters}
    return out


# -- commands ------------------------------------------------------------------------------------------------------
def gather(a, parts):
    """The rows to fit or evaluate: from --from-rows, else collected from --url (and saved with --save-rows)."""
    if a.from_rows:
        if any(parts.values()) or a.url or a.save_rows:
            raise FitError("--from-rows replaces the labelled files, --url and --save-rows")
        header, rows = load_rows(a.from_rows)
        try:
            dr.check_backend(header["inference_signature"])
        except dr.DecisionRulesError as e:
            raise FitError(f"{a.from_rows}: {e}") from None
        return header, rows, sha256_of({"rows": a.from_rows})
    if not a.url:
        raise FitError("give --url (a running basal-serve) or --from-rows")
    if not next(iter(parts.values())):
        raise FitError("give the labelled JSONL file")
    labelled = {p: read_labelled(path, p) for p, path in parts.items() if path}
    header, rows = collect(a.url, labelled, a.concurrency, a.api_key)
    if a.save_rows:
        save_rows(a.save_rows, header, rows)
        print(f"rows: {a.save_rows}", file=sys.stderr)
    return header, rows, sha256_of(parts)


def _swap_ascii(name):
    return "".join(ch.swapcase() if ch.isascii() and ch.isalpha() else ch for ch in name)


def _dir_case_insensitive_readonly(parent):
    """Read-only fallback: probe case-insensitivity via existing entries or same-device ancestors without writing."""
    def _probe_entries(d):
        try:
            with os.scandir(d) as it:
                for e in it:
                    swapped = _swap_ascii(e.name)
                    if swapped == e.name:
                        continue
                    p = d / e.name
                    try:
                        os.stat(p)
                    except OSError:
                        continue
                    try:
                        return os.path.samefile(p, d / swapped)
                    except OSError:
                        return False
        except OSError:
            pass
        return None

    res = _probe_entries(parent)
    if res is not None:
        return res
    try:
        dev = os.stat(parent).st_dev
    except OSError:
        return False
    cur = parent
    while cur.parent != cur:
        try:
            p_st = os.stat(cur.parent)
        except OSError:
            break
        if p_st.st_dev != dev:
            break
        swapped = _swap_ascii(cur.name)
        if swapped != cur.name:
            try:
                return os.path.samefile(cur, cur.parent / swapped)
            except OSError:
                return False
        cur = cur.parent
    if cur != parent:
        res = _probe_entries(cur)
        if res is not None:
            return res
    return False


def _dir_case_insensitive(parent):
    """Probe whether an existing directory treats ASCII filename case identically."""
    parent = Path(parent)
    for _ in range(16):
        token = f".{os.getpid()}.{secrets.token_hex(8)}"
        lo = parent / (token + "a")
        hi = parent / (token + "A")
        try:
            fd_num = os.open(lo, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            continue
        except OSError:
            return _dir_case_insensitive_readonly(parent)
        try:
            os.close(fd_num)
            try:
                return hi.exists() and os.path.samefile(lo, hi)
            except OSError:
                return False
        finally:
            try:
                lo.unlink()
            except OSError:
                pass
    return _dir_case_insensitive_readonly(parent)


def _ci_equal(a, b):
    """Simple 1-to-1 case-insensitive name equality (avoids full Unicode casefold expansions like 'ß' -> 'ss')."""
    return len(a) == len(b) and a.lower() == b.lower()


def _split_existing(p):
    """Split a path into (deepest existing ancestor Path, tuple of trailing non-existent path parts)."""
    cur = Path(p)
    rel = []
    while True:
        try:
            if cur.exists():
                return cur, tuple(reversed(rel))
        except OSError:
            pass
        parent = cur.parent
        if parent == cur:
            return None, tuple(reversed(rel))
        rel.append(cur.name)
        cur = parent


def _common_existing(ra, rb):
    """Return (deepest common existing ancestor, tail_a, tail_b) for two resolved paths, or (None, (), ())."""
    def _chain(p):
        anc, rel = _split_existing(p)
        if anc is None:
            return []
        chain = []
        tail = list(rel)
        cur = anc
        while True:
            chain.append((cur, tuple(tail)))
            parent = cur.parent
            if parent == cur:
                break
            tail.insert(0, cur.name)
            cur = parent
        return chain

    chain_a = _chain(ra)
    chain_b = _chain(rb)
    for anc_a, tail_a in chain_a:
        for anc_b, tail_b in chain_b:
            try:
                if anc_a == anc_b or os.path.samefile(anc_a, anc_b):
                    return anc_a, tail_a, tail_b
            except OSError:
                continue
    return None, (), ()


def same_destination(a, b):
    """Whether two paths resolve to the same file (including symlinks, hard-link aliases, and case-insensitive
    directory aliases even when files or intermediate subdirectories do not exist yet)."""
    pa, pb = Path(a), Path(b)
    try:
        ra, rb = pa.resolve(), pb.resolve()
    except (OSError, RuntimeError):
        ra, rb = Path(os.path.abspath(pa)), Path(os.path.abspath(pb))
    if ra == rb:
        return True
    try:
        if pa.exists() and pb.exists() and os.path.samefile(pa, pb):
            return True
    except OSError:
        pass
    anc, tail_a, tail_b = _common_existing(ra, rb)
    if anc is not None:
        if tail_a == tail_b:
            return True
        if len(tail_a) == len(tail_b) and all(_ci_equal(x, y) for x, y in zip(tail_a, tail_b)):
            try:
                if anc.is_dir():
                    return _dir_case_insensitive(anc)
            except OSError:
                pass
    return False


def check_output_destinations(outputs, inputs=()):
    """Refuse colliding output flags (and outputs colliding with input files) before reading inputs or calling a server."""
    present_out = [(flag, path) for flag, path in outputs if path]
    for i, (f1, p1) in enumerate(present_out):
        for f2, p2 in present_out[i + 1:]:
            if same_destination(p1, p2):
                raise FitError(f"{f1} {p1} and {f2} {p2} point to the same file: give two different paths")
    present_in = [(flag, path) for flag, path in inputs if path]
    for in_flag, in_p in present_in:
        for out_flag, out_p in present_out:
            if same_destination(in_p, out_p):
                raise FitError(f"{out_flag} {out_p} and {in_flag} {in_p} point to the same file: give another output path")


def cmd_fit(a):
    check_output_destinations(
        [("--out", a.out), ("--report", a.report), ("--save-rows", a.save_rows)],
        [("data", a.data), ("--test", a.test), ("--from-rows", a.from_rows)],
    )
    header, rows, sources = gather(a, {"train": a.data, "test": a.test})
    if not any(r["part"] == "train" for r in rows):
        raise FitError("no training rows to fit on (rows of an evaluation hold test rows only)")
    records, tests, refused, with_test = fit_spaces(rows, a)
    check_final(records)
    data = rules_data(records, header, a, sources, tests, refused, with_test)
    try:
        raw = (json.dumps(data, indent=1, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    except (TypeError, ValueError) as e:
        raise JSONLError(f"{a.out}: {e}") from None
    dr.parse(raw, str(a.out))
    write_json(a.out, data, indent=1)
    frozen = dr.load(a.out)  # FINAL reads the file as served, once
    part = [split_of(r, with_test) for r in rows]  # (every input row: the spaces without a rule too)
    final_rows = [r for r, p in zip(rows, part) if p == "final"]
    final = evaluate_rows(frozen, final_rows, a.draws, a.seed, refused) if final_rows else \
        {"spaces": {}, "total": {"n": 0}}
    spaces = {}
    for s in sorted(set(records) | set(refused)):
        if s in records:
            spaces[s] = space_report(s, records[s])
        else:
            t = next(r["type"] for r in rows if r["answer_space"] == s)
            spaces[s] = {"type": t, "method": None, "parameters": {}, "status": "no_rule", "reason": refused[s]}
        spaces[s]["final"] = final["spaces"].get(s, {"n": 0})
    split = {p: {"n": part.count(p), "groups": len({group_key(r) for r, q in zip(rows, part) if q == p})}
             for p in ("fit", "gate", "final")}
    report = {"format": REPORT_FORMAT, "experimental": True, "rules_id": frozen.id, "rules_sha256": frozen.sha256,
              "basal_version": __version__, "metric": METRIC, "inference_signature": header["inference_signature"],
              "deterministic": header.get("deterministic"), "serving_numerics": header.get("serving_numerics"),
              "evaluated_on": "FINAL", "split": split,
              "retention": {"mode": a.retention, "alpha": a.alpha, "draws": a.draws, "seed": a.seed, "tests": [
                  {k: t[k] for k in ("name", "spaces", "n", "groups", "gain", "ci95", "p", "p_holm", "kept")}
                  for t in tests]},
              "spaces": spaces, "refused_spaces": refused, "total": final["total"]}
    if a.report:
        write_json(a.report, report, indent=1)
    print(text_summary(report, a.out, a.report))
    return report


def numerics_compared(fitted, evaluated):
    """The serving numerics (GET /v1/models serving_numerics: the GPU and the resolved graph shapes) of the fit and of
    the evaluating server -> {fitted, evaluated, differ: the keys that differ}, with a warning when they differ. They
    are not in the signature: like batching under load they move answers only at the level of numeric noise."""
    if fitted == evaluated:
        differ = []
    elif isinstance(fitted, dict) and isinstance(evaluated, dict):
        differ = sorted(k for k in set(fitted) | set(evaluated) if fitted.get(k) != evaluated.get(k))
    else:
        differ = ["unknown"]  # (one side does not report them)
    if differ:
        print(f"warning: the evaluating server's serving numerics differ from the fit's ({', '.join(differ)}): its "
              "answers can differ from the fit's at the level of numeric noise (as on another GPU, or under load)",
              file=sys.stderr)
    return {"fitted": fitted, "evaluated": evaluated, "differ": differ}


def cmd_evaluate(a):
    check_output_destinations(
        [("--report", a.report), ("--save-rows", a.save_rows)],
        [("rules", a.rules), ("data", a.data), ("--from-rows", a.from_rows)],
    )
    rules = dr.load(a.rules)
    header, rows, _ = gather(a, {"test": a.data})
    try:
        rules.check_signature(header["inference_signature"])
    except dr.DecisionRulesError as e:
        raise FitError(str(e)) from None
    numerics = numerics_compared(rules.data["provenance"].get("serving_numerics"), header.get("serving_numerics"))
    result = evaluate_rows(rules, rows, a.draws, a.seed)
    spaces = {}
    for s, m in result["spaces"].items():
        r = rules.rules[s]
        spaces[s] = {"type": r.type, "method": r.method, "parameters": r.parameters, "status": r.fit.get("status", "-"),
                     "request": r.request, "final": m}
    report = {"format": REPORT_FORMAT, "experimental": True, "rules_id": rules.id, "rules_sha256": rules.sha256,
              "basal_version": __version__, "metric": METRIC, "inference_signature": header["inference_signature"],
              "deterministic": header.get("deterministic"), "serving_numerics": numerics,
              "evaluated_on": "the given data",
              "draws": a.draws, "seed": a.seed, "spaces": spaces, "total": result["total"]}
    if a.report:
        write_json(a.report, report, indent=1)
    print(text_summary(report, None, a.report))
    return report


def probability(s):
    v = float(s)
    if not 0 < v < 1:
        raise argparse.ArgumentTypeError(f"{s}: must be between 0 and 1")
    return v


def nonnegative(s):
    """An argparse type: an integer >= 0 (numpy's generator, the bootstrap's, takes no negative seed)."""
    v = int(s)
    if v < 0:
        raise argparse.ArgumentTypeError(f"{s}: must be 0 or more")
    return v


def parser():
    ap = argparse.ArgumentParser(prog="basal-fit-decisions", description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("--url", help="a running basal-serve, serving as the rules will be served (its calibration)")
        p.add_argument("--from-rows", dest="from_rows", help="the rows of an earlier --save-rows, instead of a server")
        p.add_argument("--save-rows", dest="save_rows", help="write the collected probabilities here (JSONL)")
        p.add_argument("--report", help="REPORT.json: the full report")
        p.add_argument("--concurrency", type=positive, default=1, help="requests in flight (default 1)")
        p.add_argument("--draws", type=positive, default=DRAWS, help=f"bootstrap resamples (default {DRAWS})")
        p.add_argument("--seed", type=nonnegative, default=0, help="the bootstrap's seed (default 0)")
        add_api_key(p)

    f = sub.add_parser("fit", help="fit rules on labelled requests and report them on FINAL",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    f.add_argument("data", nargs="?", help="labelled JSONL (with --url)")
    f.add_argument("--test", help="labelled JSONL kept for FINAL (the training file is then split FIT / GATE 80 / 20)")
    f.add_argument("--out", default="RULES.json", help="the rules file (default RULES.json)")
    f.add_argument("--retention", choices=["bundle", "per-space"], default="bundle",
                   help="GATE tests: one per type over its changed spaces (bundle, default) or one per changed space")
    f.add_argument("--alpha", type=probability, default=ALPHA, help=f"the GATE tests' level after Holm (default {ALPHA})")
    f.add_argument("--id", help="the rules file's id (default: decision-rules-<hash of its rules>)")
    common(f)
    f.set_defaults(report="REPORT.json")
    e = sub.add_parser("evaluate", help="report a rules file on labelled requests",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    e.add_argument("rules", help="the rules file (RULES.json)")
    e.add_argument("data", nargs="?", help="labelled JSONL (with --url)")
    common(e)
    return ap


def run(argv=None):
    """The command of argv -> its report (SystemExit with the message of a refusal)."""
    a = parser().parse_args(argv)
    try:
        return cmd_fit(a) if a.command == "fit" else cmd_evaluate(a)
    except (FitError, JSONLError, dr.DecisionRulesError, OSError) as e:
        raise SystemExit(f"basal-fit-decisions: {e}") from None


def main(argv=None):
    """The console script (sys.exit(main())): None, exit status 0, once the command has run."""
    run(argv)


if __name__ == "__main__":
    sys.exit(main())
