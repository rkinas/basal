"""HTTP load test of a running basal server: sequential latency and throughput with concurrent clients.

  basal-loadtest --url http://127.0.0.1:8000/v1/systemone --questions basal/examples/questions.jsonl
  basal-loadtest --url http://127.0.0.1:8000/v1/systemone --synthetic 1500 --concurrency 16   # ~1.5k-token states
  basal-loadtest --url http://127.0.0.1:8000/v1/systemone --synthetic 1500 --determinism 100

--determinism N asks N requests one at a time, then the same N again mixed with N other requests at --concurrency, and
compares the returned probabilities exactly (a server started with --deterministic must return identical answers);
it exits 1 when an answer differs or a request under load failed, else 0.
"""
import argparse
import asyncio
import json
import math
import statistics
import sys
import time
from pathlib import Path

import httpx

from . import synth
from .bench import DEFAULT_QUESTIONS, questions_or_exit
from .auth import env_certs, proxied
from .cli import add_api_key, headers, non_negative, pool, positive, refused
from .jsonl import finite, write_json


def body(q, early_exit=None, questions=1):
    """One request: the item's question, or (questions > 1) that many fixed questions over the item's state (SOAM);
    past the 5 fixed ones they repeat, numbered ("... (2)"), so every question of a request has its own text."""
    if questions > 1:
        from .identity import QUESTIONS
        from .prompt import lang_of
        from .request import text_of
        bank = QUESTIONS[lang_of(text_of(q["state"]))]
        qs = [(t if i < len(bank) else f"{t} ({i // len(bank) + 1})", o)
              for i, (t, o) in ((i, bank[i % len(bank)]) for i in range(questions))]
    else:
        qs = [(q["question"], q["options"])]
    b = {"state": q["state"], "questions": {
        f"q{i}": {"type": "choice", "instructions": t, "option_keys": "hide",
                  "criteria": {f"option_{k + 1}": o for k, o in enumerate(opts)}} for i, (t, opts) in enumerate(qs)}}
    if early_exit:
        b["early_exit"] = early_exit
    return b


def request_bodies(a, n):
    """n request bodies: synthetic items, or the simple items of --questions (a small file reused); SystemExit when
    there is none (a file of full requests only, or an empty one), which would loop for ever doubling no bodies."""
    qs = synth.items(n, a.synthetic, a.seed, long_frac=a.long_frac) if a.synthetic else questions_or_exit(a.questions, n)
    bodies = [body(q, a.early_exit, a.questions_per_request) for q in qs]
    if not bodies and n > 0:
        raise SystemExit(f"basal-loadtest: no simple items in {' '.join(map(str, a.questions))} (lines with \"state\", "
                         "\"question\" and \"options\"; full requests with \"questions\" are not used)")
    while len(bodies) < n:  # small question files are reused
        bodies += bodies
    return bodies


def nonnegative(s):
    v = int(s)
    if v < 0:
        raise argparse.ArgumentTypeError(f"{s}: must be 0 or more")
    return v


async def run(a):
    if a.n_seq < 1:
        raise SystemExit("basal-loadtest: --n-seq must be at least 1")
    # warm-up, sequential and concurrent phases ask different requests (as far as the questions go), so an engine with
    # a prefix cache across requests (vLLM, SGLang, llama.cpp) cannot answer a timed request from an earlier phase
    n = 10 + a.n_seq + a.n_conc
    bodies = request_bodies(a, n)
    distinct = len({json.dumps(b, sort_keys=True) for b in bodies[:n]})
    if distinct < n:
        print(f"warning: {distinct} distinct requests for the {n} of this run (10 to warm up, --n-seq, --n-conc): the "
              "others repeat them, and a server that keeps states or prefixes answers a repeat faster (give more "
              "questions or --synthetic)", file=sys.stderr)
    async with httpx.AsyncClient(timeout=300, headers=headers(getattr(a, "api_key", None)),
                                 trust_env=proxied(a.url), **env_certs(a.url), limits=pool(a.concurrency)) as c:
        for b in bodies[:10]:  # warm-up
            r = await c.post(a.url, json=b)
            why = refused(a.url, r.status_code, getattr(a, "api_key", None))
            if why:
                raise SystemExit(f"basal-loadtest: {why}")
            r.raise_for_status()
        lat, seq_errors = [], 0
        for b in bodies[10: 10 + a.n_seq]:  # (a failed request is counted, as in the concurrent phase)
            t0 = time.perf_counter()
            try:
                r = await c.post(a.url, json=b)
            except httpx.HTTPError:
                seq_errors += 1
                continue
            if r.status_code != 200:
                seq_errors += 1
                continue
            lat.append(time.perf_counter() - t0)
        if not lat:
            raise SystemExit(f"basal-loadtest: none of the {a.n_seq} sequential requests was answered")
        lat.sort()
        sem = asyncio.Semaphore(a.concurrency)

        async def one(b):
            async with sem:
                t0 = time.perf_counter()
                try:
                    r = await c.post(a.url, json=b)
                except httpx.HTTPError:  # a timeout or a refused connection is an error, it does not end the run
                    return time.perf_counter() - t0, 0
                return time.perf_counter() - t0, r.status_code

        t0 = time.perf_counter()
        res = await asyncio.gather(*[one(b) for b in bodies[10 + a.n_seq: n]])
        wall = time.perf_counter() - t0
    ok = sorted(x for x, s in res if s == 200)  # p95: the nearest rank, ceil(0.95 n)-th smallest (as basal-bench)
    out = dict(url=a.url, p50_ms=statistics.median(lat) * 1000, p95_ms=lat[math.ceil(0.95 * len(lat)) - 1] * 1000,
               concurrency=a.concurrency, decisions_per_s=len(ok) * a.questions_per_request / wall,
               errors=len(res) - len(ok), sequential_errors=seq_errors)
    out.update(sequential_p50_ms=out["p50_ms"], sequential_p95_ms=out["p95_ms"],
               concurrent_p50_ms=statistics.median(ok) * 1000 if ok else None,
               concurrent_p95_ms=ok[math.ceil(.95 * len(ok)) - 1] * 1000 if ok else None,
               concurrent_p99_ms=ok[math.ceil(.99 * len(ok)) - 1] * 1000 if ok else None,
               requests_per_s=len(ok) / wall)
    if a.questions_per_request > 1:  # a request is several decisions; requests_per_s counts requests
        out.update(questions_per_request=a.questions_per_request,
                   questions_per_s=len(ok) * a.questions_per_request / wall)
    print(json.dumps({k: round(v, 2) if isinstance(v, float) else v for k, v in out.items()}))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        write_json(a.out, finite(out), indent=1)  # whole or not at all; a rate without a value: null


async def determinism(a, bodies):
    """The same requests alone and under load -> identical answers, max |dp|. A request of the load that fails (an
    HTTP error or a lost connection) is a load error; a probe that fails ends the run with a message (unreachable),
    not with httpx's traceback."""
    try:
        return await _determinism(a, bodies)
    except httpx.HTTPError as e:
        raise SystemExit(unreachable(a.url, e)) from None


async def _determinism(a, bodies):
    n = a.determinism
    probe, other = bodies[:n], bodies[n: 2 * n]

    _MISSING = object()

    def probs(r):
        r.raise_for_status()
        try:
            data = r.json()
        except ValueError as e:
            raise SystemExit(f"basal-loadtest: {a.url}: the reply is not JSON ({e})") from None
        if not isinstance(data, dict) or not isinstance(data.get("answers"), dict):
            return None
        out = {}
        for qname, ans in data["answers"].items():
            if isinstance(ans, dict) and isinstance(ans.get("probabilities"), dict):
                choice = ans["choice"] if "choice" in ans else _MISSING
                out[qname] = (dict(ans["probabilities"]), choice)
            else:
                out[qname] = None
        return out
    async with httpx.AsyncClient(timeout=300, headers=headers(getattr(a, "api_key", None)),
                                 trust_env=proxied(a.url), **env_certs(a.url), limits=pool(a.concurrency)) as c:
        first = await c.post(a.url, json=probe[0])
        why = refused(a.url, first.status_code, getattr(a, "api_key", None))
        if why:
            raise SystemExit(f"basal-loadtest: {why}")
        alone = [probs(first)] + [probs(await c.post(a.url, json=b)) for b in probe[1:]]
        sem = asyncio.Semaphore(a.concurrency)

        async def one(b):
            async with sem:
                try:
                    return await c.post(a.url, json=b)
                except httpx.HTTPError as e:  # (a lost connection of the load is counted, not the end of the run)
                    return e
        mixed = [x for pair in zip(probe, other) for x in pair]
        res = await asyncio.gather(*[one(b) for b in mixed])
    for r in res[::2]:  # a probe under load that failed: no answer to compare
        if isinstance(r, Exception):
            raise r
    loaded = [probs(r) for r in res[::2]]

    def valid_num(x):
        return not isinstance(x, bool) and isinstance(x, (int, float)) and math.isfinite(x) and 0.0 <= x <= 1.0

    def gap(x, y):
        return abs(x - y) if valid_num(x) and valid_num(y) else 1.0

    from .request import json_key

    def expected_options(qspec):
        if not isinstance(qspec, dict):
            return None
        qtype = qspec.get("type")
        if qtype not in (None, "choice", "noul", "score"):
            return None
        if qtype == "noul":
            return {"true", "false"}
        crit = qspec.get("criteria")
        if not crit and qtype == "score":
            crit = qspec.get("levels")
        if isinstance(crit, dict) and crit:
            return {json_key(k) for k in crit}
        if isinstance(crit, list) and crit:
            return {str(i) for i in range(len(crit))} if qtype == "score" else {json_key(x) for x in crit}
        return None

    def choice_differs(ca, cb):
        if ca is _MISSING or cb is _MISSING:
            return ca is not cb
        return ca != cb or isinstance(ca, bool) != isinstance(cb, bool)

    diffs, req_flips_list, flips = [], [], 0
    for req_body, p_map, q_map in zip(probe, alone, loaded):
        req_qs = req_body.get("questions") if isinstance(req_body, dict) and isinstance(req_body.get("questions"), dict) else {}
        expected = set(req_qs)
        if p_map is None or q_map is None:
            diffs.append(1.0)
            rf = max(1, len(expected))
            req_flips_list.append(rf)
            flips += rf
            continue
        all_qs = expected | set(p_map) | set(q_map)
        if not all_qs:
            diffs.append(0.0)
            req_flips_list.append(0)
            continue
        req_diff, req_flips = 0.0, 0
        for qn in all_qs:
            item_a, item_b = p_map.get(qn), q_map.get(qn)
            if item_a is None or item_b is None:
                req_diff = 1.0
                req_flips += 1
                continue
            pa, ca = item_a
            qa, cb = item_b
            exp_opts = expected_options(req_qs.get(qn))
            if (not isinstance(pa, dict) or not isinstance(qa, dict) or not pa or not qa or set(pa) != set(qa)
                    or (exp_opts is not None and set(pa) != exp_opts)):
                req_diff = 1.0
                req_flips += 1
                continue
            q_diff = max(gap(pa[k], qa[k]) for k in pa)
            req_diff = max(req_diff, q_diff)
            if all(valid_num(v) for v in pa.values()) and all(valid_num(v) for v in qa.values()):
                if ca is not _MISSING or cb is not _MISSING:
                    if choice_differs(ca, cb):
                        req_flips += 1
                elif max(pa, key=pa.__getitem__) != max(qa, key=qa.__getitem__):
                    req_flips += 1
            else:
                req_flips += 1
        diffs.append(req_diff)
        req_flips_list.append(req_flips)
        flips += req_flips
    identical = sum(d == 0.0 and rf == 0 for d, rf in zip(diffs, req_flips_list))
    out = dict(url=a.url, determinism=dict(requests=n, identical=identical, max_abs_diff=max(diffs),
                                           decision_flips=flips, concurrency=a.concurrency,
                                           load_errors=sum(isinstance(r, Exception) or r.status_code != 200
                                                           for r in res[1::2])))
    print(json.dumps(out))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        write_json(a.out, finite(out), indent=1)
    d = out["determinism"]
    return 0 if d["identical"] == d["requests"] and not d["decision_flips"] and not d["load_errors"] else 1  # (the exit status)


def unreachable(url, e):
    """The message for a server that does not answer or refuses a probe (a dropped connection, HTTP 429 / 503 / 500),
    instead of the traceback."""
    if isinstance(e, httpx.HTTPStatusError):
        return f"basal-loadtest: {url}: HTTP {e.response.status_code} on a probe request ({e.response.text[:200]})"
    return f"basal-loadtest: {url}: no answer ({type(e).__name__}: {e}); is the server running there?"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1/systemone")
    ap.add_argument("--questions", nargs="+", default=DEFAULT_QUESTIONS, help="JSONL file(s) with simple items")
    ap.add_argument("--synthetic", type=positive, default=None,
                    help="synthetic items with states of about this many tokens instead of --questions (basal.synth)")
    ap.add_argument("--long-frac", dest="long_frac", type=float, default=0.0,
                    help="--synthetic: share of long states (3k-10k tokens)")
    ap.add_argument("--seed", type=int, default=0,
                    help="--synthetic: the items' seed (a repeated run with another seed asks states that a server "
                         "with a prefix cache has not seen)")
    ap.add_argument("--questions-per-request", dest="questions_per_request", type=int, default=1,
                    choices=range(1, 65), metavar="1-64",
                    help="2-64: that many fixed questions over each item's state in one request (SOAM; past 5 the "
                         "fixed questions repeat, numbered)")
    ap.add_argument("--n-seq", dest="n_seq", type=positive, default=200)
    ap.add_argument("--n-conc", dest="n_conc", type=non_negative, default=1000)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--early-exit", dest="early_exit", default=None)
    ap.add_argument("--determinism", type=non_negative, default=0,
                    help="N: compare N answers given alone and under load (instead of the load test)")
    ap.add_argument("--out", default=None)
    add_api_key(ap)
    a = ap.parse_args()
    if a.concurrency < 1:
        raise SystemExit("basal-loadtest: --concurrency must be at least 1")
    if a.out:
        out_p = Path(a.out)
        if out_p.exists() and out_p.is_dir():
            raise SystemExit(f"basal-loadtest: --out {a.out}: is a directory; give a file path")
        parent = out_p.absolute().parent
        while not parent.exists() and parent != parent.parent:
            parent = parent.parent
        if parent.exists() and not parent.is_dir():
            raise SystemExit(f"basal-loadtest: --out {a.out}: {parent} is not a directory")
    if a.determinism:
        n = a.determinism
        bodies = request_bodies(a, 2 * n)
        if len({json.dumps(b, sort_keys=True) for b in bodies[:2 * n]}) < 2 * n:  # probe and mixed-in requests
            print("warning: fewer than 2 x N distinct requests: the mixed pass repeats requests of the probe "
                  "(a weaker test; give more questions or --synthetic)", file=sys.stderr)
        try:
            return asyncio.run(determinism(a, bodies))
        except httpx.HTTPError as e:
            raise SystemExit(unreachable(a.url, e)) from None
    try:
        asyncio.run(run(a))
    except httpx.HTTPError as e:
        raise SystemExit(unreachable(a.url, e)) from None
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
