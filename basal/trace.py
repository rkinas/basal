""""trace": true (3.0): why each question got its answer, in one object per question, beside the answers.

The response gains "trace": {question name: {"candidates", "probabilities", "chosen", "threshold", "action",
"reason"}}; the answers are the same bytes as without it. candidates are the options in their order and
probabilities the answer's own; chosen is the option, label set, action or tool the answer gives; threshold is the
confidence that max_error applied (the one certified for the question's type at that target; null without max_error
or without a certificate), or a multi question's label threshold; action is what basal did with the question:
answer, abstain, defer, act, select, skip (ask_if), error ("errors": "per_question"); reason says it in a sentence.
Task and rank answers, read from several decisions, have an action and a reason only."""
import json
import math

from . import decision_log
from .request import json_key

ACTIONS = ("answer", "abstain", "defer", "act", "select", "skip", "error")


def _f(x):
    return f"{x:.4f}" if isinstance(x, (int, float)) else str(x)


def _against(conf, thr, kind, target):
    """The reason of a max_error decision and whether it passed."""
    if thr is None:
        return False, f"no threshold is certified for {kind} questions at max_error {target:g}"
    if conf is not None and conf >= thr:
        return True, f"confidence {_f(conf)} reaches the threshold {_f(thr)} certified for {kind} at max_error {target:g}"
    return False, f"confidence {_f(conf)} is below the threshold {_f(thr)} certified for {kind} at max_error {target:g}"


def trace(questions, answers, cal, think_cal=None):
    """{name: trace object} of every question of the request (questions: as the request gave them); a thought answer
    (--think) is read under the second readout's calibration, as it was decided."""
    from .server import certified
    out = {}
    for name, q in questions.items():
        q = q if isinstance(q, dict) else {}
        a = answers.get(name)
        thought = isinstance(a, dict) and isinstance(a.get("think"), dict) and "tokens" in a["think"]
        try:
            out[name] = one(q, a, think_cal if thought and think_cal is not None else cal, certified)
        except (KeyError, TypeError, ValueError, AttributeError, OverflowError):  # (an answer shape this reader does not know)
            out[name] = {"candidates": None, "probabilities": None, "chosen": None, "threshold": None,
                         "action": "answer", "reason": "an answer of a kind the trace does not read"}
    return out


def skipped(q):
    """The trace of a question with the answer null (skipped by its ask_if)."""
    cond = q.get("ask_if") if isinstance(q, dict) else None
    return {"candidates": None, "probabilities": None, "chosen": None, "threshold": None, "action": "skip",
            "reason": f"ask_if {json.dumps(cond, ensure_ascii=False)} is not met by the answers it names" if cond
            else "not answered"}


def routed(a, reason, candidates=None, question=None):
    """The trace of an answer basal-router made or chose (a blend, the fallback LLM's, a cascade level's that came
    without one): the answer's options (else candidates) and probabilities and the option it gives; no threshold (no
    calibration certifies it)."""
    if "error" in a and "type" not in a:
        return {"candidates": None, "probabilities": None, "chosen": None, "threshold": None,
                "action": "error", "reason": str(a["error"])}
    probs = a.get("probabilities") if isinstance(a.get("probabilities"), dict) else None
    costs = a.get("expected_costs") if a.get("type") == "act" and isinstance(a.get("expected_costs"), dict) else None
    chosen = next((a[k] for k in ("choice", "tool", "tools", "action", "selected") if a.get(k) is not None), None)
    if chosen is None and probs and a.get("type") in ("noul", "score"):
        chosen = ("true" if probs.get("true", 0) >= probs.get("false", 0) else "false") if a["type"] == "noul" else \
            max(probs, key=probs.get)
    if a.get("type") == "multi" or a.get("multi"):
        action = "select"
    elif a.get("deferred"):
        action = "defer"
    elif a.get("type") == "act":
        if question is not None:
            q_act = question if isinstance(question, dict) and question.get("type") == "act" else (
                {**question, "type": "act"} if isinstance(question, dict) else None)
            action = "defer" if decision_log.deferred(a, q_act) else "act"
        else:
            action = "defer" if a.get("action") in ("defer", "human") else "act"
    elif a.get("abstain"):
        action = "abstain"
    else:
        action = "answer"
    cands = list(costs) if costs is not None else (list(probs) if probs else candidates)
    return {"candidates": cands, "probabilities": probs, "chosen": chosen,
            "threshold": None, "action": action, "reason": reason}


def one(q, a, cal, certified):
    t = q.get("type", "choice")
    empty = {"candidates": None, "probabilities": None, "chosen": None, "threshold": None}
    if a is None:
        return skipped(q)
    if "error" in a and "type" not in a:
        return {**empty, "action": "error", "reason": a["error"]}
    t = a.get("type", t)
    probs = a.get("probabilities") if isinstance(a.get("probabilities"), dict) else None
    base = {"candidates": list(probs) if probs else None, "probabilities": probs, "chosen": None, "threshold": None}
    raw_target = q.get("max_error")
    if t == "act" and raw_target is not None and not isinstance(raw_target, bool):
        try:
            v = float(raw_target)
        except (TypeError, ValueError, OverflowError):
            v = None
        target = v if v is not None and math.isfinite(v) and 0 < v < 1 else None
    elif isinstance(raw_target, (int, float)) and not isinstance(raw_target, bool):
        try:
            v = float(raw_target)
        except (TypeError, ValueError, OverflowError):
            v = None
        target = v if v is not None and math.isfinite(v) else None
    else:
        target = None
    if t in ("choice", "noul", "score"):
        rule = a.get("decision") if isinstance(a.get("decision"), dict) else None
        argmax = (a["choice"] if t == "choice" else (
            ("true" if probs["true"] >= probs["false"] else "false") if t == "noul" else max(probs, key=probs.get)))
        chosen = rule["key"] if rule is not None and "key" in rule else argmax
        base["chosen"], conf = chosen, a.get("confidence")
        extra = (f"; coverage {a['coverage']:g}: the answer set {a['answer_set']}" if "answer_set" in a else "")
        if target is None:
            if rule is not None and "key" in rule and (
                    chosen != argmax or rule.get("method") not in (None, "argmax", "baseline")):
                prob = rule.get("probability")
                if prob is None and probs is not None:
                    prob = probs.get(chosen)
                    if prob is None:
                        prob = probs.get(json_key(chosen))
                method, rid = rule.get("method"), rule.get("rule_id")
                by = (f"decision rule {rid!r} ({method})" if rid and method else
                      f"decision rule {rid!r}" if rid else
                      f"decision rule ({method})" if method else "decision rule")
                return {**base, "action": "answer",
                        "reason": f"{by} selected {chosen!r} at {_f(prob)} (no max_error){extra}"}
            return {**base, "action": "answer", "reason": f"the most probable option, {chosen!r} at {_f(conf)} (no "
                                                          f"max_error){extra}"}
        base["threshold"] = certified(cal, target, t)
        ok, why = _against(conf, base["threshold"], t, target)
        if a.get("abstain") and ok and rule is not None:  # (the threshold was reached: the rule's answer abstains)
            why = (f"{why}, but the answer is decision rule {rule.get('rule_id')!r}'s ({rule.get('key')!r}), whose "
                   f"certification is {rule.get('certification')!r}: the certified thresholds hold for the most "
                   "probable answer only")
        if a.get("abstain"):
            return {**base, "action": "abstain", "reason": f"{why}: abstain{extra}"}
        return {**base, "action": "answer", "reason": f"{why}: {chosen!r}{extra}"}
    if t == "multi":
        base["chosen"], base["threshold"] = a["selected"], a.get("threshold")
        how = (f"the labels with P >= {a['threshold']:g}" if a.get("threshold") is not None
               else f"the set of the highest expected {a.get('objective')} ({_f(a.get('expected_score'))})")
        if a.get("constraints_applied"):
            how += f"; constraints applied: {json.dumps(a['constraints_applied'], ensure_ascii=False)}"
        return {**base, "action": "select", "reason": f"{how}: {a['selected']}"}
    if t == "act":
        costs = a["expected_costs"]
        base.update(candidates=list(costs), chosen=a["action"])
        cheapest = a.get("refused", a["action"])
        cost_val = costs[cheapest] if cheapest in costs else costs[json_key(cheapest)]
        why = f"the lowest expected cost is {cheapest!r} ({_f(cost_val)})"
        if target is not None:
            crit = q.get("criteria") or {}
            kind = "noul" if (isinstance(crit, dict) and set(crit) <= {"true", "false"}) or q.get("base") == "noul" \
                else "choice"
            base["threshold"] = certified(cal, target, kind)
            if "refused" in a:  # (the cheapest action was automatic, and the confidence did not allow it)
                _, below = _against(a.get("confidence"), base["threshold"], kind, target)
                return {**base, "action": "defer", "reason": f"{why}, but {below}: deferred to {a['action']!r}"}
        q_act = q if q.get("type") == "act" else {**q, "type": "act"}
        if decision_log.deferred(a, q_act):  # (the defer action is the cheapest, with or without max_error)
            return {**base, "action": "defer", "reason": f"{why}: the defer action"}
        return {**base, "action": "act", "reason": f"{why}: {a['action']!r}"}
    if t == "tool":
        if a.get("multi"):
            base["chosen"] = a["tools"]
            return {**base, "action": "select", "reason": f"the set of tools {a['tools']}"}
        base["chosen"] = a.get("tool")
        if target is not None:
            base["threshold"] = certified(cal, target, "choice")
            if a.get("deferred"):
                _, below = _against(a.get("confidence"), base["threshold"], "choice", target)
                return {**base, "action": "defer", "reason": f"{below}: deferred (the model's choice was "
                                                            f"{a.get('refused')!r})"}
        call = "a tool call" if a.get("call") else "no tool call"
        return {**base, "action": "answer", "reason": f"the most probable option, {a.get('tool')!r} ({call})"}
    return {**empty, "action": "answer", "reason": f"a {t} answer, read from several decisions (see its fields)"}
