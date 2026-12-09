"""The rank question type (experimental, 2.5): rank thousands of candidates in one request, beyond the 255 options of
a choice question.

  {"type": "rank", "instructions": "Does {candidate} contain information needed to answer the user's question?",
   "candidates": {key: text} | [text, ...] | [{"key": ..., "text": ..., "group": ...}, ...],   (10,000 per request)
   "label": "Passage", "list_title": "Passages", "chunk": 50, "top": 20, "choice_instructions": "Which passage ...?",
   "choice_context": "auto" | "screen" | "shortlist", "order": "state_first" | "candidates_first",
   "prior": {key: weight}, "limit": 100}

Screening: the candidates are numbered in a list ("Passage 7: <text>", under a "[<group>]" line when they have one; a
text of several lines keeps them, each line after the first indented by two spaces so that it cannot pass for an
entry, and a group name is put on one line) and packed, in their order, into requests of `chunk` candidates (a group
stays in one request when it fits). Each request's state is the request's own state and its list; every candidate in
it is one yes / no question ("{candidate}" in the instructions names it), so the request reads its state once (SOAM)
and judges its candidates side by side. The requests go through the server's queue together, at most PARALLEL at
once. A candidate's score is its calibrated P(yes), times its `prior` weight.

Final choice (`top` >= 2): one choice question over the top `top` candidates by score, whose options are their names in
the list; its probabilities reorder them, the others keep their score order. Its context is the screening request's
state when one request held every candidate (`screen`: with --state-cache-gb that state is cached, so only the question
is computed), or the request's state with a list of only the shortlisted candidates (`shortlist`); `auto` picks
`screen` when it can. `candidates_first` puts the list before the request's state, so requests about the same
candidates share a cached prefix (--state-cache-gb) across different states.

Answer: {"type": "rank", "ranking": [{"key", "score", "choice"?, "yes"?}, ...] (best first; "choice" on the shortlisted
ones, "yes" the P(yes) before the prior), "top": key, "candidates": N, "requests": n, "experimental": true}. Every other
question of the request is answered as usual over the request's state.
"""
import asyncio
import json
import math
import time

from .prompt import MAX_OPTIONS, RequestError, lang_of

MAX_CANDIDATES = 10_000  # per request, all its rank questions together (basal-serve --rank-max-candidates)
MAX_CHUNK = 1_000
TOP = 20  # shortlist of the final choice (at most the model's options per question)
CHUNK = 50  # candidates per request: the gain of a shared context levels off at about 50 (chunk 0 falls back to it)
CONTEXTS = ("auto", "screen", "shortlist")
ORDERS = ("state_first", "candidates_first")
LABEL = {"en": "Candidate", "pl": "Kandydat"}
CHOICE = {"en": "Which {label} is the best match?", "pl": "Która pozycja najlepiej pasuje?"}
MARGIN = 96  # tokens kept free for a question and its options when a whole list must fit one request (chunk 0)
# chunk 0: one shared context only while the list's state has at most this many tokens. Every question of the request
# reads the whole state, so past it requests of CHUNK answer the same list faster: a one-way model in --mode fast
# (RTX PRO 6000, 8 Nov 2026) took 1.08x the time of chunks at 8.7k tokens, 1.36x at 17.7k, 2.7x at 40k, 6.2x at 84k
SHARED_TOKENS = 16384
PARALLEL = 256  # a rank request's own requests in flight at once (the default chunk's 200 for 10,000 candidates: all)


def is_rank(q):
    return isinstance(q, dict) and q.get("type") == "rank"


def _text(x):
    return x if isinstance(x, str) else json.dumps(x, ensure_ascii=False)


def _int(name, q, k, default, lo, hi):
    v = q.get(k, default)
    if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
        raise RequestError(f"question {name!r}: {k} must be an integer from {lo} to {hi}")
    return v


def _weight(v):
    """A prior weight: a finite number >= 0 (an infinite one, 1e999 in JSON or an integer beyond the largest float, made
    the scores inf or NaN and the answer no JSON: HTTP 500)."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return False
    try:
        return math.isfinite(v) and v >= 0
    except OverflowError:
        return False


def parse(name, q, max_options, lang, max_candidates=MAX_CANDIDATES):
    """A rank question -> its spec; RequestError (HTTP 422) for an invalid one."""
    for k in ("ask_if", "depends_on", "coverage", "max_error", "evidence"):
        if q.get(k) is not None:
            raise RequestError(f"question {name!r}: {k} is not available on a rank question")
    instr = q.get("instructions")
    if not isinstance(instr, str) or "{candidate}" not in instr:
        raise RequestError(f"question {name!r}: a rank question needs instructions that name the candidate with "
                           "{candidate}, e.g. \"Does {candidate} answer the question?\"")
    c = q.get("candidates")
    if isinstance(c, dict):
        cands = [(str(k), _text(v), None) for k, v in c.items()]
    elif isinstance(c, list):
        cands = []
        for i, x in enumerate(c):
            if isinstance(x, dict):
                if "text" not in x:
                    raise RequestError(f"question {name!r}: candidate {i} has no text")
                g = x.get("group")
                cands.append((str(x.get("key", i)), _text(x["text"]), None if g is None else _text(g)))
            else:
                cands.append((str(i), _text(x), None))
    else:
        raise RequestError(f"question {name!r}: candidates must be an object {{key: text}} or a list")
    if not cands:
        raise RequestError(f"question {name!r}: no candidates")
    if len(cands) > max_candidates:
        raise RequestError(f"question {name!r}: {len(cands)} candidates, more than the {max_candidates} this server "
                           "takes per request (basal-serve --rank-max-candidates)")
    keys = [k for k, _, _ in cands]
    if len(set(keys)) != len(keys):
        raise RequestError(f"question {name!r}: candidate keys must be unique")
    top = _int(name, q, "top", min(TOP, max_options), 0, max_options)
    if top == 1:
        raise RequestError(f"question {name!r}: top must be 0 (no choice) or 2..{max_options}")
    ctx, order = q.get("choice_context", "auto"), q.get("order", "state_first")
    if ctx not in CONTEXTS:
        raise RequestError(f"question {name!r}: choice_context must be one of {', '.join(CONTEXTS)}")
    if order not in ORDERS:
        raise RequestError(f"question {name!r}: order must be one of {', '.join(ORDERS)}")
    prior = q.get("prior")
    prior = {} if prior is None else prior  # (null is no prior; [] was read as none too, and is refused)
    if not isinstance(prior, dict) or not all(_weight(v) for v in prior.values()):
        raise RequestError(f"question {name!r}: prior must be an object {{key: finite weight >= 0}}")
    unknown = set(map(str, prior)) - set(keys)
    if unknown:
        raise RequestError(f"question {name!r}: prior names unknown candidates: {sorted(unknown)[:5]}")
    label = q.get("label", LABEL[lang])
    title = q.get("list_title")
    choice = q.get("choice_instructions", CHOICE[lang].format(label=str(label).lower()))
    # (list_title alone may be null, no heading: a null label made the list "None 1" and the choice "Which none is
    # the best match?", and a null choice_instructions passed admission and failed the final choice after screening)
    for k, v in (("label", label), ("list_title", title), ("choice_instructions", choice)):
        if (v is not None or k != "list_title") and (not isinstance(v, str) or not v.strip()):
            raise RequestError(f"question {name!r}: {k} must be a non-empty string")
    chunk_explicit = "chunk" in q
    chunk = _int(name, q, "chunk", CHUNK, 0, MAX_CHUNK)
    if ctx == "screen" and min(top, len(cands)) >= 2 and chunk > 0:
        n_parts = len(chunks(cands, chunk))
        if n_parts > 1:
            raise RequestError(f"question {name!r}: choice_context screen needs every candidate in one request "
                               f"(they took {n_parts}; raise chunk or use shortlist)")
    return dict(name=name, instructions=instr, cands=cands, label=label, title=title, choice=choice, top=top,
                chunk=chunk, chunk_explicit=chunk_explicit, context=ctx, order=order,
                prior={str(k): float(v) for k, v in prior.items()},
                limit=_int(name, q, "limit", len(cands), 1, max_candidates))


def chunks(cands, size):
    """Candidate indices packed in order into requests of at most `size`; a group (consecutive candidates with the
    same group) starts a new request rather than being split, unless it is larger than a request itself."""
    out, cur, i = [], [], 0
    while i < len(cands):
        j = i + 1
        while j < len(cands) and cands[i][2] is not None and cands[j][2] == cands[i][2]:
            j += 1
        group = list(range(i, j))
        if cur and len(cur) + len(group) > size:
            out.append(cur)
            cur = []
        while len(group) > size:
            out.append(group[:size])
            group = group[size:]
        cur += group
        i = j
    if cur:
        out.append(cur)
    return out


def _flat(text):
    """One line: every line break str.splitlines knows becomes a space
    (\\n \\r \\x0b \\x0c \\x1c-\\x1e \\x85 U+2028 U+2029)."""
    return " ".join(text.splitlines())


def listing(cands, idx, label, title):
    """The numbered list of the candidates idx (1, 2, ... in this list) under their group lines -> text, {idx: name}.
    A candidate's lines after its first are indented (no line of its text can pass for an entry or a group line)."""
    lines, names, group = ([title + ":"] if title else []), {}, None
    for n, i in enumerate(idx, 1):
        g = cands[i][2]
        g = None if g is None else _flat(g)
        if g is not None and g != group:
            lines.append("[" + g + "]")
        group = g
        names[i] = f"{label} {n}"
        lines.append(f"{names[i]}: " + "\n  ".join(cands[i][1].splitlines()))
    return "\n".join(lines), names


def compose(state, text, order):
    if not state:
        return text
    return f"{text}\n\n{state}" if order == "candidates_first" else f"{state}\n\n{text}"


def questions(spec, idx, names):
    """The screening questions of the candidates idx: one yes / no question each."""
    return {str(n): {"type": "noul", "instructions": spec["instructions"].replace("{candidate}", names[i])}
            for n, i in enumerate(idx)}


def fits(srv, state, spec, fields=None):
    """Whether the whole list is read as one shared request (chunk 0): its candidates (a question each) within the
    server's --max-branches, its state at most SHARED_TOKENS tokens, within the server's context, and its prompts' text
    within its --max-prompt-mb, counted as Server.check_prompts counts it (every prompt holds the shared state, so a
    long list in one context can pass the context and not the text limit); True for a limit that is unknown."""
    from .server import MAX_BRANCHES, to_items  # (basal.server imports this module)
    if len(spec["cands"]) > getattr(srv, "max_branches", MAX_BRANCHES):
        return False
    idx = range(len(spec["cands"]))
    text, names = listing(spec["cands"], idx, spec["label"], spec["title"])
    whole = compose(state, text, spec["order"])
    limit, tok = getattr(srv, "context", None), getattr(srv, "tok", None)
    if tok is not None:
        n = len(tok(whole, add_special_tokens=False).input_ids)
        if n > SHARED_TOKENS:  # (every question reads the whole state: chunks of CHUNK are faster past this size)
            return False
        if limit and n + len(tok(spec["instructions"], add_special_tokens=False).input_ids) + MARGIN > limit[0]:
            return False
    check = getattr(srv, "check_prompts", None)
    if check is None:
        return True
    qs = to_items(whole, questions(spec, idx, names), getattr(srv, "max_options", MAX_OPTIONS),
                  force_lang=(fields or {}).get("lang"))
    try:
        check(qs)
    except RequestError:
        return False
    return True


async def every(aws):
    """The results of aws (a request's sub-requests), as asyncio.gather; when one fails, the others are cancelled
    before its error is raised: their queued work is dropped (Server.ask) and a preparation not started yet never
    runs, as for a client that disconnects. gather alone left them running for nobody after the client got its error,
    and every later request waited behind them."""
    tasks = [asyncio.ensure_future(a) for a in aws]
    try:
        return await asyncio.gather(*tasks)
    except BaseException:
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


async def sub(srv, body, review=None, part=None):
    """A sub-request through Server.decide, counted in flight (GET /health) like a client request; review: the client
    request's audit draw, which its sub-requests take; part: its place in the rank question, on its log line."""
    srv.in_flight += 1
    try:
        out = await srv.decide(body, review=review, part=part)
    except RequestError as e:
        if isinstance(part, dict) and "question" in part:
            e.questions = {part["question"]: str(e)}
            if hasattr(e, "codes"):
                e.codes = None
        raise
    finally:
        srv.in_flight -= 1
    if out["usage"].get("truncated"):
        err = RequestError("a rank request is longer than the context (--context-overflow truncate would cut its "
                           "list); lower chunk")
        if isinstance(part, dict) and "question" in part:
            err.questions = {part["question"]: str(err)}
        raise err
    return out


def parallel(srv):
    """How many rank requests' own requests run at once on the server: PARALLEL, and at most half the server's
    --max-requests, so a list in small chunks (10,000 requests at chunk 1) does not start them all at once."""
    from .server import MAX_REQUESTS  # (basal.server imports this module)
    return max(1, min(PARALLEL, getattr(srv, "max_requests", MAX_REQUESTS) // 2))


def shared_gate(srv):
    """The semaphore of parallel(srv) that the own requests of every rank request on the server share (one per event
    loop). They are not counted against --max-requests (Server.overloaded counts the clients' requests): counted
    there, each rank request took half the cap, so two of them filled it and other clients got 503. Shared, they
    still never hold more than half the cap's number of requests in flight together."""
    loop = asyncio.get_running_loop()
    held = getattr(srv, "_rank_gate", None)
    if held is None or held[0] is not loop:
        held = (loop, asyncio.Semaphore(parallel(srv)))
        srv._rank_gate = held
    return held[1]


def _effective_chunks(srv, state, spec, fields):
    from .server import MAX_BRANCHES
    chunk = spec["chunk"]
    auto_chunk = min(CHUNK, max(1, getattr(srv, "max_branches", MAX_BRANCHES)))
    if not spec.get("chunk_explicit", True):
        chunk = auto_chunk
    elif not chunk and getattr(srv, "dual", False):
        # a dual model reads a request of several questions in header groups of at most 4, each reading the whole
        # state again (its trained reading): one shared context of a long list would be read once per 4 candidates,
        # so chunk 0 reads requests of auto_chunk there (a chunk the client sets is kept)
        chunk = auto_chunk
    size = chunk or (len(spec["cands"]) if fits(srv, state, spec, fields) else auto_chunk)
    return chunks(spec["cands"], size)


def _check_screen_context(spec, n_parts, per_question=False):
    if spec["context"] == "screen" and min(spec["top"], len(spec["cands"])) >= 2 and n_parts > 1:
        err = RequestError(f"question {spec['name']!r}: choice_context screen needs every candidate in one request "
                           f"(they took {n_parts}; raise chunk or use shortlist)")
        if per_question:
            err.questions = {spec["name"]: str(err)}
        raise err


async def screen(srv, state, spec, fields, review=None, gate=None):
    """Every candidate's P(yes) -> (scores, the body of the one request when the list took one (for the choice step to
    reuse; else None), the requests' lists, their responses). gate: the semaphore every rank request's own requests
    share on the server (shared_gate, the default). A request's body, which holds the whole state, is built when it
    starts, under the gate: built up front, every chunk's copy of the state was held at once (a large state in small
    chunks could exhaust the server's memory)."""
    chunk_lists = _effective_chunks(srv, state, spec, fields)
    _check_screen_context(spec, len(chunk_lists), per_question=True)
    parts, texts, kept = [], [], []
    for idx in chunk_lists:
        text, names = listing(spec["cands"], idx, spec["label"], spec["title"])
        texts.append(text)
        parts.append((idx, names))
    shared = gate or shared_gate(srv)

    async def one(n, text):
        async with shared:
            idx, names = parts[n]
            body = dict(fields, state=compose(state, text, spec["order"]), questions=questions(spec, idx, names))
            if len(parts) == 1:
                kept.append(body)
            return await sub(srv, body, review, {"question": spec["name"], "step": "screen", "chunk": n,
                                                 "chunks": len(parts)})
    outs = await every(one(n, t) for n, t in enumerate(texts))
    yes = [0.0] * len(spec["cands"])
    for (idx, _), out in zip(parts, outs):
        for n, i in enumerate(idx):
            yes[i] = float(out["answers"][str(n)]["noul"])
    return yes, kept[0] if kept else None, parts, list(outs)


async def rank_one(srv, state, spec, fields, review=None, gate=None):
    """One rank question -> (its answer, its sub-responses). gate: as screen's."""
    yes, body1, parts, outs = await screen(srv, state, spec, fields, review, gate)
    cands, prior = spec["cands"], spec["prior"]
    score = [y * prior.get(k, 1.0) for y, (k, _, _) in zip(yes, cands)]
    order = sorted(range(len(cands)), key=lambda i: -score[i])  # stable: ties keep the candidates' order
    choice = {}
    k = min(spec["top"], len(cands))
    if k >= 2:
        short = sorted(order[:k])  # the list's order
        if spec["context"] == "screen" and len(parts) > 1:
            err = RequestError(f"question {spec['name']!r}: choice_context screen needs every candidate in one request "
                               f"(they took {len(parts)}; raise chunk or use shortlist)")
            err.questions = {spec["name"]: str(err)}
            raise err
        if spec["context"] != "shortlist" and len(parts) == 1:
            body, names = body1, parts[0][1]
        else:
            text, names = listing(cands, short, spec["label"], spec["title"])
            body = dict(fields, state=compose(state, text, spec["order"]))
        crit = {str(i): names[i] for i in short}
        q = {"type": "choice", "instructions": spec["choice"], "criteria": crit, "option_keys": "hide"}
        out = await sub(srv, dict(body, questions={"choice": q}), review,
                        {"question": spec["name"], "step": "choice"})
        outs.append(out)
        probs = out["answers"]["choice"]["probabilities"]
        choice = {i: float(probs[str(i)]) for i in short}
        head = sorted(order[:k], key=lambda i: -choice[i])
        order = head + order[k:]
    ranking = []
    for i in order[: spec["limit"]]:
        e = {"key": cands[i][0], "score": score[i]}
        if i in choice:
            e["choice"] = choice[i]
        if prior:
            e["yes"] = yes[i]
        ranking.append(e)
    ans = {"type": "rank", "ranking": ranking, "top": cands[order[0]][0], "candidates": len(cands),
           "requests": len(outs), "experimental": True}
    if getattr(srv, "think", "off") != "off":
        ans["meta"] = {"think": {"used": False, "tokens": 0}}
    return ans, outs


def admit(srv, body):
    """A request with rank questions, checked before any of its requests starts (Server.admit): no media, the
    language, every rank question, the candidate cap, and the other questions as their own request reads them ->
    (the state's text, the rank specs, the other questions)."""
    if body.get("media") is not None or body.get("images") is not None:
        raise RequestError("rank questions do not take media")
    state = _text(body["state"]) if body["state"] is not None else ""
    lang = body.get("lang") or lang_of(state)
    if lang not in ("pl", "en"):
        raise RequestError('lang must be "pl" or "en"')
    cap = getattr(srv, "rank_max", MAX_CANDIDATES)
    specs = [parse(n, q, srv.option_cap(), lang, cap) for n, q in body["questions"].items() if is_rank(q)]
    total = sum(len(s["cands"]) for s in specs)
    if total > cap:  # every 50 candidates are one request through the queue every client shares
        raise RequestError(f"{total} rank candidates in this request, more than the {cap} this server takes per "
                           "request (basal-serve --rank-max-candidates)")
    fields = {k: v for k, v in body.items() if k not in ("state", "questions")}
    for s in specs:
        if s["context"] == "screen" and min(s["top"], len(s["cands"])) >= 2:
            _check_screen_context(s, len(_effective_chunks(srv, state, s, fields)))
    rank_names = {s["name"] for s in specs}
    others = {}
    for n, q in body["questions"].items():
        if is_rank(q):
            continue
        if isinstance(q, dict):
            if "depends_on" in q and q["depends_on"] is not None:
                dep = q["depends_on"]
                if not isinstance(dep, list) or not all(isinstance(x, str) for x in dep):
                    raise RequestError(f"question {n!r}: depends_on must be a list of question names")
            if "ask_if" in q and q["ask_if"] is not None:
                ask = q["ask_if"]
                if not isinstance(ask, dict) or not all(isinstance(v, list) and v for v in ask.values()):
                    raise RequestError(f"question {n!r}: ask_if must map a question name to a non-empty list of its answers")
                for x in ask:
                    if x in rank_names:
                        raise RequestError(f"question {n!r}: ask_if names {x!r}, not a choice, noul or score question")
            if isinstance(q.get("depends_on"), list) and any(x in rank_names for x in q["depends_on"]):
                q = dict(q)
                kept = [x for x in q["depends_on"] if x not in rank_names]
                if kept:
                    q["depends_on"] = kept
                else:
                    q.pop("depends_on", None)
        others[n] = q
    if others:  # (decided alongside the rank requests: an invalid one would fail the request after they ran)
        srv.admit(dict(body, questions=others))
    return state, specs, others


async def decide(srv, body, review=None):
    """A request with rank questions (Server.decide sends it here): the rank questions through their own requests, the
    others as one request over the state; the usage sums them all. review: the client request's audit draw, which every
    request of it takes (its rank answers are marked by Server.decide)."""
    t0 = time.perf_counter()
    state, specs, others = admit(srv, body)
    fields = {k: v for k, v in body.items() if k not in ("state", "questions")}
    if getattr(srv, "think", "off") != "off":  # (--think auto: a rank question never thinks, docs/THINKING.md; its
        fields["think"] = "off"  # requests took the request's think, and their reasoning tokens went uncounted)
    shared = shared_gate(srv)  # (the server's: its rank requests share the bound)
    jobs = [rank_one(srv, state, s, fields, review, shared) for s in specs]
    if others:
        jobs.append(srv.decide(dict(body, questions=others), review=review))
    res = await every(jobs)
    answers, subs = {}, []
    if others:
        rest = res.pop()
        subs.append(rest)
    for s, (a, outs) in zip(specs, res):
        answers[s["name"]] = a
        subs += outs
    if others:
        answers.update(rest["answers"])
    answers = {n: answers[n] for n in body["questions"]}  # the request's order
    # (output tokens: the reasoning of the request's other questions on a think server; rank's own requests have none)
    usage = {"input_tokens": sum(o["usage"]["input_tokens"] for o in subs),
             "output_tokens": sum(o["usage"].get("output_tokens", 0) for o in subs),
             "questions": len(body["questions"]), "branches": sum(o["usage"]["branches"] for o in subs),
             "requests": len(subs), "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
             "longest_prompt_tokens": max(o["usage"].get("longest_prompt_tokens", 0) for o in subs)}
    if any("think_questions" in o["usage"] for o in subs):  # (a think server's count, as its other responses have)
        usage["think_questions"] = sum(o["usage"].get("think_questions", 0) for o in subs)
    if any("reasoning_tokens" in o["usage"] for o in subs):
        usage["reasoning_tokens"] = sum(o["usage"].get("reasoning_tokens", 0) for o in subs)
    if others and rest["usage"].get("skipped"):
        usage["skipped"] = list(rest["usage"]["skipped"])
    if others and rest["usage"].get("truncated"):
        trunc = rest["usage"]["truncated"]
        usage["truncated"] = dict(trunc) if isinstance(trunc, dict) else trunc
    return {"model": srv.name, "answers": answers, "usage": usage}
