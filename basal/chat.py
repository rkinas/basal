"""POST /v1/chat/completions (basal-serve --chat-classify on, 3.0): the "pick 1..n or 0" call of an LLM gateway,
answered by one basal decision instead of a generated reply.

A gateway that routes, guards or tags text asks a chat model to "classify the text into one of these: 1. ..., 2. ...;
answer with the number, or 0 if none fits". This endpoint takes that OpenAI chat request and answers it with the
argmax of a calibrated `choice` question, in the shape of a chat completion whose message is the number:

  options       the numbered list of the system and user messages: one option per line ("1. text", "1) text",
                "1: text", "1 - text", "[1] text"), numbered 1..n without a gap (2 <= n <= 255, or what the model
                takes); a "0." line in it is the "none" option
  0 ("none")    also an option when the prompt says to answer 0 for none ("or 0 if none fits", "0 = none", "jeśli
                żadna, 0"), or with the request's "basal": {"none": true}; {"none": false} leaves it out
  state         the last user message (its text parts)
  question      the system messages, else "Which numbered option fits the text?"
  answer        "choices"[0].message.content: the chosen number as text ("0" for none); logprobs (with "logprobs":
                true, "top_logprobs" k <= 20) are the calibrated probabilities' logs; "basal" gives the probabilities
                and the options read; usage counts the prompt's tokens and 1 completion token

Refused with OpenAI's error object (HTTP 400): "stream", n > 1, tools or functions, a response_format other than text,
a message that is not system / user (one classification turn, no history), image or audio parts, a prompt without
such a list, and a user message with several lists when the system messages have none (which one is the options is
not clear: the text to classify may hold a list of its own). "model", temperature, top_p, max_tokens, seed, stop and user are accepted and do not matter: the
answer is the decision's argmax."""
import bisect
import math
import re
import time
import uuid

from .decisions import DecisionsError

# The item's text runs to the end of the line, and lists() strips its trailing whitespace. A lazy match followed by
# \s*$ rescanned the rest of the line from every character (quadratic in a long run of spaces).
ITEM = re.compile(r"^\s*(?:\[(\d{1,3})\]|\(?(\d{1,3})\s*[.):\-–]|(\d{1,3})\s*=)\s*(\S.*)$")
NONE_ALTS = (
    r"none", r"nothing", r"neither", r"others?",
    r"not\s+(?:listed|any|(?:find|see|match)\s+any)",
    r"no\s+\w+\s+(?:fits?|applies|matches)",
    r"żaden", r"żadn(?:a|e|y|ej|ego|ych|ym|ą)", r"nic", r"brak(?:u)?",
    r"inn(?:a|e|y|i|ej|ego|ych|ym|ą)",
)
NONE_WORDS = r"(?<!\w)(?:" + "|".join(NONE_ALTS) + r")(?!\w)"
# (whole words: "other" is no part of "mother", "inn" of "beginning"; the Polish words by their forms, so "brake" and
# "Innovation" are not read as "brak" or "inne")
ZERO_NUM = r"(?<![\w.,])0(?![\w]|[.,]\d)"  # a 0 on its own (not 0.5, 0,5, 10 or 01)
ZERO = re.compile(ZERO_NUM + r".{0,48}" + NONE_WORDS + "|" + NONE_WORDS + r".{0,48}" + ZERO_NUM, re.I)
# said_zero finds what ZERO finds from these: each 0, and each place a "none" word can match with its end (every
# alternative of NONE_WORDS on its own: its end at a word boundary is the only one it can have)
ZEROS = re.compile(ZERO_NUM, re.I)
NONE_AT = [re.compile(r"(?=(?<!\w)(" + alt + r")(?!\w))", re.I) for alt in NONE_ALTS]
# Clause boundaries that do not split common abbreviations (e.g., i.e., np., tzn., tj., etc., ex.)
CLAUSE_BREAK = re.compile(r"(?<!\w)(?:[a-z]\.[a-z]|np|tzn|tj|etc|ex)\.,?|([,.;:!?\n])", re.I)
_ACTION_VERBS = (
    r"answer\w*|reply\w*|repli\w*|respond\w*|return\w*|output\w*|use|used|using|"
    r"pick\w*|choos\w*|select\w*|giv\w*|emit\w*|say\w*|writ\w*|enter\w*|send\w*|"
    r"provid\w*|produc\w*|print\w*|report\w*|typ(?:e|ing|ed)|"
    r"odpowiadaj\w*|odpowiadać|odpowiadani\w*|odpowiedz\w*|odpowiedź\w*|odpowiedzieć|"
    r"zwracaj\w*|zwracać|zwróć\w*|zwrócić|używaj\w*|używać|użyj\w*|użyć|"
    r"wybieraj\w*|wybierać|wybierz\w*|wybrać|podawaj\w*|podawać|podaj\w*|podać|"
    r"wpisuj\w*|wpisywać|wpisz\w*|wpisać|pisz\w*|pisać|wysyłaj\w*|wysyłać|wyślij\w*"
)
_ZERO_FILLER = (
    r"(?:(?:[a-z]\.[a-z]|np|tzn|tj|etc|ex)\.,?|"
    r"with|as|the|a|an|option|number|digit|value|code|label|category|choice|"
    r"jako|cyfr\w*|liczb\w*|opcj\w*|wartoś\w*|kod\w*|numer\w*)"
)
ZERO_PRE_NEG = re.compile(
    r"(?<!\w)(?:"
    # Negator + optional short adverb + answer/action verb + short filler directly before 0
    r"(?:don['’]?t|do\s+not|mustn['’]?t|must\s+not|can['’]?t|cannot|"
    r"shouldn['’]?t|should\s+not|won['’]?t|will\s+not|may\s+not|"
    r"never|not|no\s+longer|nie(?:\s+(?:wolno|należy))?|nigdy(?:\s+nie)?)"
    r"(?:\s+(?:ever|just|simply|directly|only|also|even|be))?"
    r"\s+(?:" + _ACTION_VERBS + r")(?:\s+[\"'«„(\[`]*" + _ZERO_FILLER + r"){0,4}"
    # Explicit prohibitive word + up to 4 non-condition/non-conjunction tokens directly before 0
    r"|(?:never|forbid\w*|prohibit\w*|avoid\w*|disallow\w*|nigdy|zabroni\w*|unikaj\w*|nie\s+wolno|nie\s+należy)"
    r"(?:\s+[\"'«„(\[`]*(?!(?:if|when|unless|and|or|but|then|so|yet|jeśli|jeżeli|gdy|gdyby|i(?!\.)|oraz|ale|lecz)\b)"
    r"(?:(?:[a-z]\.[a-z]|np|tzn|tj|etc|ex)\.,?|\w+(?:['’-]\w+)*)){0,4}"
    # Direct "not 0" / "not option 0" / "nie 0"
    r"|(?:not|nie)(?:\s+[\"'«„(\[`]*" + _ZERO_FILLER + r"){0,3}"
    # Direct "no 0"
    r"|no"
    r")\s+[\"'«„“‘(\[`]*(?!\n)$",
    re.I,
)
_DIRECT_NEG_WORDS = frozenset({"not", "nie", "no", "never", "nigdy"})
_DIRECT_NEG_PREFIXES = ("avoid", "forbid", "prohibit", "disallow", "zabroni", "unikaj")
_POST_NO_PRED = (
    r"(?:allowed|valid|permitted|used|accepted|acceptable|"
    r"returned|chosen|selected|answered|supported|available|"
    r"(?:a[ \t]+(?:valid|permitted|allowed|legal|possible)|an[ \t]+(?:acceptable|allowed))[ \t]+"
    r"(?:answer|choice|reply|response|option|label|category|value)|"
    r"(?:an[ \t]+(?:option|answer)|a[ \t]+choice|the[ \t]+(?:answer|choice|reply|response|option))|"
    r"for[ \t]+none)"
)
ZERO_POST_NEG = re.compile(
    r"[\"'»”’)\]`]*[ \t]*(?:"
    # EN: explicit prohibition/disallowance after 0 (on the same line)
    r"(?:is|are|(?:should|must)[ \t]+be)[ \t]+"
    r"(?:(?:never|no[ \t]+longer|not)[ \t]+" + _POST_NO_PRED
    + r"|(?:(?:strictly|completely|explicitly)[ \t]+)?(?:forbidden|prohibited|disallowed|invalid|unacceptable))\b"
    r"|(?:isn|aren)['’]?t[ \t]+" + _POST_NO_PRED + r"\b"
    r"|(?:(?:should|must|can|will|may)[ \t]+(?:never|not)|(?:shouldn|mustn|can|won)['’]?t|cannot)[ \t]+"
    r"(?:be[ \t]+(?:used|returned|chosen|selected|answered|accepted|allowed|valid|permitted|acceptable|"
    r"(?:the|an?)[ \t]+(?:(?:valid|acceptable)[ \t]+)?(?:answer|choice|reply|response|option))|appear)\b"
    r"|(?:(?:does|do|must|should)[ \t]+not|(?:doesn|don|can|mustn|shouldn)['’]?t|cannot)[ \t]+"
    r"(?:mean|represent|stand[ \t]+for|indicate|signify|denote|be[ \t]+used)\b"
    # PL: explicit prohibition/disallowance after 0 (on the same line)
    r"|jest[ \t]+(?:zabroni\w*|niedozwol\w*|nieprawid\w*|nieważn\w*|niedopuszczaln\w*)(?!\w)"
    r"|nie[ \t]+(?:jest[ \t]+(?:dozwol\w*|prawid\w*|ważn\w*|dopuszczaln\w*|używan\w*|poprawn\w*|odpowiedzi\w*|opcj\w*)|"
    r"oznacza\w*|wolno|(?:może|powinn\w*)[ \t]+być)(?!\w)"
    r")",
    re.I,
)
QUESTION = {"en": "Which numbered option fits the text?", "pl": "Która z ponumerowanych opcji pasuje do tekstu?"}
NONE = {"en": "None of the options", "pl": "Żadna z opcji"}
REFUSED = {"stream": "streaming is not supported: send \"stream\": false",
           "tools": "tools are not supported: this endpoint answers a classification prompt with a number",
           "tool_choice": "tools are not supported: this endpoint answers a classification prompt with a number",
           "functions": "functions are not supported: this endpoint answers a classification prompt with a number",
           "function_call": "functions are not supported: this endpoint answers a classification prompt with a number",
           "audio": "audio output is not supported", "prediction": "predicted outputs are not supported"}


def _text(content, where):
    """A message's content -> its text (a string, or the text parts of a list); image / audio parts are refused."""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise DecisionsError("a message's content must be a string or a list of text parts", where)
    out = []
    for i, part in enumerate(content):
        if not isinstance(part, dict) or part.get("type") != "text" or not isinstance(part.get("text"), str):
            raise DecisionsError("only text parts are supported (no image or audio parts)", f"{where}[{i}]")
        out.append(part["text"])
    return "\n".join(out)


def lists(text):
    """Every numbered list of a text, in order: each a run of lines numbered 1, 2, ... without a gap (blank lines may
    stand between them; a "0" item may come first or last), with at least two numbered from 1 -> [[(line index,
    number, text), ...], ...]."""
    out, run = [], []
    for i, line in enumerate(text.split("\n") + ["<end>"]):
        if not line.strip():
            continue
        m = ITEM.match(line)
        n = int(next(g for g in m.groups()[:3] if g is not None)) if m else None
        item = m.group(4).rstrip() if m else None
        if m and run and ((n == run[-1][1] + 1 and (run[-1][1] != 0 or len(run) == 1))
                          or (n == 0 and all(k for _, k, _ in run))):
            run.append((i, n, item))
            continue
        if sum(1 for _, k, _ in run if k) >= 2:
            out.append(run)
        run = [(i, n, item)] if m and n in (0, 1) else []
    return out


def options(text):
    """The numbered list of a prompt -> ({"1": text, ...} in order, the "0" item's text or None, the text without the
    list's lines), or (None, None, text): its first list (lists)."""
    lines, found = text.split("\n"), lists(text)
    best = found[0] if found else None
    if best is None:
        return None, None, text
    taken = {i for i, _, _ in best}
    return ({str(n): t for _, n, t in best if n}, next((t for _, n, t in best if n == 0), None),
            "\n".join(x for i, x in enumerate(lines) if i not in taken))


def to_systemone(body, max_options=255, max_prompt=None, max_chars=None, max_instr_chars=None):
    """A chat completion request -> (the System One body of its choice question, its options {number: text})."""
    if not isinstance(body, dict):
        raise DecisionsError("the request body must be a JSON object")
    for k, why in REFUSED.items():
        if body.get(k) not in (None, False, [], {}):
            raise DecisionsError(why, k)
    n = body.get("n")
    if n is not None and (isinstance(n, bool) or not isinstance(n, int) or n != 1):  # (null: the default, as OpenAI reads it)
        raise DecisionsError("n must be 1: the answer is the decision's argmax", "n")
    lp = body.get("logprobs")
    if lp is not None and not isinstance(lp, bool):
        raise DecisionsError("logprobs must be true or false", "logprobs")
    k = body.get("top_logprobs")
    if k is not None and (isinstance(k, bool) or not isinstance(k, int) or not 0 <= k <= 20):
        raise DecisionsError("top_logprobs must be a whole number from 0 to 20", "top_logprobs")
    fmt = body.get("response_format")
    if fmt is not None and not (isinstance(fmt, dict) and fmt.get("type") == "text"):
        raise DecisionsError('response_format must be {"type": "text"} (the answer is the number as text)',
                             "response_format")
    msgs = body.get("messages")
    if not isinstance(msgs, list) or not msgs:
        raise DecisionsError("missing required parameter: 'messages'", "messages")
    system, user = [], []
    for i, m in enumerate(msgs):
        where = f"messages[{i}]"
        if not isinstance(m, dict):
            raise DecisionsError("a message must be an object", where)
        role = m.get("role")
        if role in ("system", "developer"):
            system.append(_text(m.get("content"), f"{where}.content"))
        elif role == "user":
            user.append(_text(m.get("content"), f"{where}.content"))
        else:
            raise DecisionsError("one classification turn: system (or developer) and user messages only, not "
                                 f"{role!r}", f"{where}.role")
    if not user:
        raise DecisionsError("a user message with the text to classify is required", "messages")
    instr, state = "\n".join(system), user[-1]
    n_prompt = len(state) + len(instr)
    if max_prompt is not None and n_prompt > max_prompt:
        raise DecisionsError(f"the prompt holds {n_prompt / 2**20:.1f} MiB of text, more than this server's "
                             f"--max-prompt-mb {max_prompt / 2**20:g}: shorten the messages", "messages")
    if max_chars is not None and n_prompt > max_chars:
        raise DecisionsError(f"the prompt is {n_prompt} characters, more than this model's context can hold "
                             f"({max_chars} characters at most): shorten the messages", "messages")
    if max_instr_chars is not None and len(instr) > max_instr_chars:
        raise DecisionsError(f"the system prompt is {len(instr)} characters, more than this model's context can hold "
                             f"({max_instr_chars} characters at most): shorten the system messages", "messages")
    opts, zero, rest = options(instr)
    where_opts = "system"
    if opts is None:  # (the user message's list: the only one it holds, which the text to classify might be)
        found = len(lists(state))
        if found > 1:
            raise DecisionsError(f"the user message holds {found} numbered lists, and which one is the "
                                 "options is not clear: put the options in a system message (a numbered list in the "
                                 "text to classify is then never read as options)", "messages")
        opts, zero, rest = options(state)
        where_opts = "user"
    if opts is None:
        raise DecisionsError("no numbered list of options in the messages (one option per line: \"1. ...\", "
                             "\"2. ...\", from 1 without a gap)", "messages")
    ask = body.get("basal")
    if ask is None:
        ask = {}
    elif not isinstance(ask, dict):  # (one that is not an object was ignored: a request that set none was not heard)
        raise DecisionsError('"basal" must be an object, e.g. {"none": true}', "basal")
    if "none" in ask and not isinstance(ask["none"], bool):
        raise DecisionsError("basal.none must be true or false", "basal.none")
    from .prompt import lang_of
    lang = "pl" if lang_of(state) == "pl" or lang_of(instr) == "pl" else "en"
    if "none" in ask:
        none = ask["none"]
    elif zero is not None:
        none = True
    else:
        none = said_zero(rest if where_opts == "system" else instr + "\n" + rest)
    crit = dict(opts)
    if none:
        crit["0"] = zero or NONE[lang]
    if len(crit) > max_options:
        raise DecisionsError(f"{len(crit)} options, at most {max_options} for this model", "messages")
    q = {"type": "choice", "instructions": instr or QUESTION[lang], "criteria": crit}
    return {"state": state, "questions": {"pick": q}}, crit


def _is_negated_zero(text, z):
    """Whether the 0 at index z has a negation scoped tightly around it in the same clause (pre-0 or post-0)."""
    if ZERO_POST_NEG.match(text, z + 1, z + 96) is not None:
        return True
    lo = max(0, z - 96)
    nl = text.rfind("\n", lo, z)
    if nl >= 0:
        lo = nl + 1
    if lo >= z:
        return False
    # Fast O(1) check for a direct single-word negator immediately before 0 on the same line (no clause break possible).
    k = z
    while k > lo and text[k - 1] in "\"'«„“‘([`":
        k -= 1
    ws = k
    while ws > lo and text[ws - 1] in " \t":
        ws -= 1
    if ws < k:
        w = ws
        while w > lo and (text[w - 1].isalnum() or text[w - 1] == "_"):
            w -= 1
        if w < ws and (w == 0 or not (text[w - 1].isalnum() or text[w - 1] == "_")):
            word = text[w:ws].lower()
            if word in _DIRECT_NEG_WORDS or word.startswith(_DIRECT_NEG_PREFIXES):
                return True
    cstart = lo
    for cb in CLAUSE_BREAK.finditer(text, lo, z):
        if cb.group(1) is not None:
            cstart = cb.end(1)
    if cstart >= z:
        return False
    return ZERO_PRE_NEG.search(text, cstart, z) is not None


def said_zero(text):
    """Whether ZERO matches somewhere in text without a negation scoped tightly around the 0 (immediately before or
    immediately after 0 in the same clause): a 0 on its own, then up to 48 characters of its line, then a "none" word,
    or the word first and the 0 after it. Found from every 0 and every place a word can match (with bisection), and
    negation is checked lazily and memoised only for zeros inside a "none" word's 48-character same-line window so a
    huge table of zeros stays linear and fast."""
    zeros = [m.start() for m in ZEROS.finditer(text)]
    if not zeros:
        return False
    words = sorted({m.span(1) for r in NONE_AT for m in r.finditer(text)})
    if not words:
        return False
    breaks = [m.start() for m in re.finditer("\n", text)]
    neg = {}

    def ok(z):
        v = neg.get(z)
        if v is None:
            v = not _is_negated_zero(text, z)
            neg[z] = v
        return v

    def one_line(a, b):  # (no line break in text[a:b]: "." does not match one)
        i = bisect.bisect_left(breaks, a)
        return i == len(breaks) or breaks[i] >= b

    for s, e in words:
        j = bisect.bisect_right(zeros, s - 1) - 1  # (the last non-negated 0 before the word: the shortest gap)
        while j >= 0 and zeros[j] >= s - 49:
            if not one_line(zeros[j] + 1, s):
                break
            if ok(zeros[j]):
                return True
            j -= 1
        j = bisect.bisect_left(zeros, e)  # (the first non-negated 0 after it)
        while j < len(zeros) and zeros[j] <= e + 48:
            if not one_line(e, zeros[j]):
                break
            if ok(zeros[j]):
                return True
            j += 1
    return False


def _lp(p):
    return math.log(p) if p > 0 else -9999.0  # (a log of 0 is no JSON number)


def to_completion(out, crit, body, model):
    """basal-serve's response -> the chat completion: the chosen number as the message, its logprobs if asked."""
    a, keys = out["answers"]["pick"], list(crit)
    probs, choice = a["probabilities"], a["choice"]
    msg = {"index": 0, "message": {"role": "assistant", "content": str(choice)}, "finish_reason": "stop",
           "logprobs": None}
    if body.get("logprobs") is True:
        k = body.get("top_logprobs") or 0
        top = sorted(keys, key=lambda x: -probs[x])[:k]
        tok = lambda x: {"token": x, "logprob": _lp(probs[x]), "bytes": list(x.encode())}  # noqa: E731
        msg["logprobs"] = {"content": [dict(tok(choice), top_logprobs=[tok(x) for x in top])], "refusal": None}
    n = int(out.get("usage", {}).get("input_tokens", 0))
    return {"id": f"chatcmpl-{uuid.uuid4().hex}", "object": "chat.completion", "created": int(time.time()),
            "model": model, "choices": [msg],
            "usage": {"prompt_tokens": n, "completion_tokens": 1, "total_tokens": n + 1},
            "basal": {"probabilities": probs, "confidence": a["confidence"], "options": crit}}
