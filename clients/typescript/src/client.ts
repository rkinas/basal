import { BasalError, errorFromResponse, failsOpen, retryAfterOf } from "./errors.js";
import { guard, resolvePolicy, route, validateMaxError, validateUnitThreshold } from "./guard.js";
import { PRESETS } from "./presets.js";
import type {
  Answer,
  CallAnswer,
  Capabilities,
  ChoiceAnswer,
  Criteria,
  DecideAnswersOf,
  DecisionResponse,
  DecisionRuleSelector,
  FallbackChoiceAnswer,
  Health,
  ImageInput,
  GuardDecision,
  GuardPolicy,
  ModelInfo,
  NoulAnswer,
  QuestionBase,
  QuestionError,
  Questions,
  RequestOptions,
  ResponseAnswersOf,
  RouteDecision,
  ScoreAnswer,
  SetAndAbstain,
} from "./types.js";

/** What a decision call answers instead of throwing (`failOpen`): the answers by question name, from the error and the
 *  call's questions. A question it leaves out answers null, as a skipped one. */
export type FailOpen = (
  error: BasalError,
  questions: Questions,
) => Record<string, Answer | null> | Promise<Record<string, Answer | null>>;

export interface BasalOptions {
  /** Default "http://127.0.0.1:8000". */
  url?: string;
  /** Sends "Authorization: Bearer <key>" (servers behind a proxy, other /v1/systemone servers). */
  apiKey?: string;
  /** Seconds, default 60: what each attempt of a call may take, the response body included (a number > 0); a call's
   *  own `timeout` overrides it. */
  timeout?: number;
  /** Default 0: retries of a call that failed in a way a later attempt may get past (`retryable`: HTTP 429, 502, 503
   *  or 504, a timeout, a network error). */
  retries?: number;
  /** Seconds, default 0.5: the n-th retry waits backoff × 2^(n-1), at random between half and all of it, plus the
   *  server's Retry-After (basal-serve sends one with 503 OVERLOADED and while it starts). A Retry-After over 60 s
   *  ends the retries. */
  backoff?: number;
  /** Off by default: once the retries are spent, decide() and the methods built on it answer `failOpen(error,
   *  questions)` instead of throwing, for failures of the server or the network (HTTP 429 and 5xx, a response that is
   *  not JSON, a timeout, a network error). A request the server refuses as it is (422, 401 / 403, other 4xx) and a
   *  redirect fetch did not follow (3xx) still throw, as do request(), models(), capabilities() and health(). */
  failOpen?: FailOpen;
  /** Default early_exit of every request (--mode fast-exit servers, basal-1.0). */
  earlyExit?: RequestOptions["early_exit"];
  /** Default facts of every request: "auto" appends computed calendar / arithmetic facts to a Polish state. */
  facts?: RequestOptions["facts"];
  /** Extra headers, by name in any case: one replaces the client's own of that name (Content-Type), and `apiKey`
   *  replaces an Authorization given here. */
  headers?: Record<string, string>;
  /** A fetch implementation (default: the global fetch of Node >= 18, browsers, Deno, Bun). */
  fetch?: typeof fetch;
}

/** A noul answer that carries only "noul" (another server's) gets "probabilities" and "confidence", as basal-serve
 *  computes them; every other answer (basal-serve's, or null for a question another server skipped) is returned as
 *  it is. */
export function complete<A>(answer: A): A {
  const a = answer as unknown as Partial<NoulAnswer> | null;
  if (a && typeof a === "object" && a.type === "noul" && a.probabilities === undefined) {
    // a noul that is no probability (null, text, outside 0..1) is the server's error, which failOpen answers: null
    // became Number(null) = 0, a certain "no" the server never gave
    const p = a.noul as unknown;
    if (typeof p !== "number" || !(p >= 0 && p <= 1))
      throw new BasalError("server", `a noul answer whose noul is not a probability between 0 and 1: ${JSON.stringify(p)}`,
        { status: 200 });
    return { ...a, probabilities: { true: p, false: 1 - p }, confidence: Math.max(p, 1 - p) } as unknown as A;
  }
  return answer;
}

// lang_of of basal_sdk/presets.py: its \b is a Unicode word boundary, and (?-i:...) words count in lower case only (a
// pattern of each kind here, as JavaScript before ES2025 has no inline flags; their matches cannot overlap). The
// boundary before a word is the text's start or a character taken with the word, not a lookbehind: Safari before 16.4
// has none, and a pattern with one is a SyntaxError when it is built (at import). A match ends before the character
// after its word, so the next word can still take it, and every word is counted as with \b.
const W = "[\\p{L}\\p{N}_]";
const word = (alternatives: string) => `(?:^|[^\\p{L}\\p{N}_])(?:${alternatives})(?!${W})`;
const PL = [
  new RegExp(`[ąćęłńóśźż]|${word("nie|się|sie|jest|są|że|ze|jak|czy|mnie|mam|mogę|moge|dla|przez|już|juz|ale|bo|też" +
    "|tez|jestem|mój|moj|moje|moim|kiedy|dlaczego|proszę|prosze")}`, "giu"),
  new RegExp(`${word("w|z|na|co|od|po|mi")}(?!/)`, "gu"),
];
const EN = [
  new RegExp(word("the|and|is|are|of|my|it|in|for|not|this|that|with|you|your|me|can|cannot|does|please|have|has" +
    "|was|be|how|why|where|what|when"), "giu"),
  new RegExp(word("I"), "gu"),
];
const signs = (patterns: RegExp[], text: string) => patterns.reduce((n, p) => n + [...text.matchAll(p)].length, 0);

/** "pl" when the text has more signs of Polish (diacritics, common words, also typed without diacritics) than common
 *  English words, else "en": basal_sdk/presets.py's lang_of, checked on the cases of test/presets_fixture.json. A state
 *  that is not a string (an object or array: JSON) is read as the server reads it, as its JSON text (it threw). */
export function langOf(text: unknown): "pl" | "en" {
  const raw = typeof text === "string" ? text : text == null ? "" : JSON.stringify(text) ?? "";
  const t = raw.normalize("NFC");
  return signs(PL, t) > signs(EN, t) ? "pl" : "en";
}

/** Names of the ready question sets. */
export function presetNames(): string[] {
  return Object.keys(PRESETS).sort();
}

const hasOwn = (o: object, k: string): boolean => Object.prototype.hasOwnProperty.call(o, k);

/** The questions of preset `name` in `lang` (default: the language of `state`), as a fresh object. */
export function presetQuestions(name: string, lang?: "pl" | "en", state: unknown = "", maxError?: number): Questions {
  const preset = hasOwn(PRESETS, name) ? PRESETS[name] : undefined;
  if (!preset) throw new Error(`unknown preset ${JSON.stringify(name)} (presets: ${presetNames().join(", ")})`);
  const l = lang ?? langOf(state);
  const qs = hasOwn(preset, l) ? preset[l] : undefined;
  if (!qs) throw new Error(`preset ${JSON.stringify(name)} has no ${JSON.stringify(l)} wording (pl, en)`);
  const out = structuredClone(qs);
  if (maxError !== undefined)
    for (const q of Object.values(out)) if (q.type === "choice" || q.type === "noul" || q.type === "score") q.max_error = maxError;
  return out;
}

/** An image from bytes (Uint8Array) as a "data:image/...;base64," URL, for `images`. */
export function imageFromBytes(bytes: Uint8Array, contentType = "image/png"): ImageInput {
  let bin = "";
  for (let i = 0; i < bytes.length; i += 0x8000) bin += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return `data:${contentType};base64,${btoa(bin)}`;
}

/** True for the answer of a question the server could not answer (`errors: "per_question"`, basal 3.0 servers):
 *  {error, code}, without the `type` every answer has. */
export function isQuestionError(answer: unknown): answer is QuestionError {
  const a = answer as Partial<QuestionError> & { type?: unknown } | null;
  return !!a && typeof a === "object" && typeof a.error === "string" && a.type === undefined;
}

// Media as files (basal 3.0 servers): a file's content type, from its Blob type, else from its first bytes (the formats
// basal-serve decodes: Pillow's images, soundfile's audio)
const SIGNATURES: [number, number[], string][] = [
  [0, [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a], "image/png"], [0, [0xff, 0xd8, 0xff], "image/jpeg"],
  [0, [0x47, 0x49, 0x46, 0x38], "image/gif"], [8, [0x57, 0x45, 0x42, 0x50], "image/webp"], [0, [0x42, 0x4d], "image/bmp"],
  [0, [0x49, 0x49, 0x2a, 0x00], "image/tiff"], [0, [0x4d, 0x4d, 0x00, 0x2a], "image/tiff"],
  [8, [0x57, 0x41, 0x56, 0x45], "audio/wav"], [0, [0x66, 0x4c, 0x61, 0x43], "audio/flac"],
  [0, [0x4f, 0x67, 0x67, 0x53], "audio/ogg"], [0, [0x49, 0x44, 0x33], "audio/mpeg"], [0, [0xff, 0xfb], "audio/mpeg"],
  [0, [0xff, 0xf3], "audio/mpeg"], [0, [0xff, 0xf2], "audio/mpeg"],
];
const RIFF = [0x52, 0x49, 0x46, 0x46];
/** The major brand of an ISO base media file ("ftyp" box) that is an AVIF or HEIF image. */
const FTYP: Record<string, string> = {
  avif: "image/avif", avis: "image/avif", heic: "image/heic", heix: "image/heic", heim: "image/heic", heis: "image/heic",
  hevc: "image/heic", hevx: "image/heic", mif1: "image/heif", msf1: "image/heif",
};

/** The content type of media bytes from their first bytes (PNG, JPEG, GIF, WebP, BMP, TIFF, AVIF, HEIC, HEIF, WAV,
 *  FLAC, Ogg, MP3); undefined when they do not tell. */
export function mediaTypeOf(bytes: Uint8Array): string | undefined {
  const at = (from: number, magic: number[]) => magic.every((b, i) => bytes[from + i] === b);
  for (const [from, magic, type] of SIGNATURES) if (at(from, magic) && (from !== 8 || at(0, RIFF))) return type;
  if (!at(4, [0x66, 0x74, 0x79, 0x70])) return undefined;  // "ftyp"
  const brand = String.fromCharCode(...Array.from(bytes.subarray(8, 12)));
  return Object.prototype.hasOwnProperty.call(FTYP, brand) ? FTYP[brand] : undefined;
}

type MediaFile = { blob: Blob; name: string };

/** `files` -> the media parts of a call: each a Blob (or File) whose type is image/... or audio/..., else the type its
 *  bytes show; read once per call, before the first attempt. */
async function mediaFiles(files: unknown): Promise<MediaFile[]> {
  if (!Array.isArray(files)) throw new TypeError(`files: a list of Blob or File, not ${String(files)}`);
  return Promise.all(files.map(async (f: unknown, n): Promise<MediaFile> => {
    if (typeof Blob === "undefined" || !(f instanceof Blob)) throw new TypeError(`files[${n}]: a Blob or File, not ${String(f)}`);
    const given = (f as Blob & { name?: unknown }).name;
    const name = typeof given === "string" && given ? given : `media${n}`;
    if (/^(image|audio)\//i.test(f.type)) return { blob: f, name };
    const type = mediaTypeOf(new Uint8Array(await f.slice(0, 16).arrayBuffer()));
    if (type) return { blob: new Blob([f], { type }), name };
    if (f.type) return { blob: f, name };  // (the server answers a type it does not take with its 422)
    throw new TypeError(`files[${n}]: its type is not known from its bytes; give it: new Blob([bytes], { type: "image/png" })`);
  }));
}

/** Serializes a request payload to JSON, rejecting non-finite numbers (NaN, Infinity, -Infinity). */
function jsonStringify(value: unknown): string {
  return JSON.stringify(value, (_k, v: unknown) => {
    if (typeof v === "number") {
      if (!Number.isFinite(v)) {
        throw new TypeError("request contains a non-finite number (NaN or Infinity)");
      }
      return v;
    }
    if (typeof v === "object" && v !== null) {
      let isBoxedNumber = false;
      try {
        Number.prototype.valueOf.call(v);
        isBoxedNumber = true;
      } catch {
        isBoxedNumber = false;
      }
      if (isBoxedNumber) {
        const num = +(v as unknown as number);
        if (!Number.isFinite(num)) {
          throw new TypeError("request contains a non-finite number (NaN or Infinity)");
        }
        return num;
      }
    }
    return v;
  });
}

/** A multipart/form-data request: the request as JSON (part "request", serialized once, here) and one part "media" per
 *  file. A form for each attempt (a retry sends the same files). */
class Multipart {
  readonly json: string;

  constructor(request: unknown, readonly files: MediaFile[]) {
    this.json = jsonStringify(request);
  }

  form(): FormData {
    const form = new FormData();
    form.append("request", new Blob([this.json], { type: "application/json" }));
    for (const f of this.files) form.append("media", f.blob, f.name);
    return form;
  }
}

/** Options of one call: request fields (sent as they are), a `signal` to cancel it (the backoff waits too), its own
 *  `timeout` in seconds (each attempt; else the client's), and `files` (basal 3.0 servers with media): images and audio
 *  as Blob or File, sent as multipart/form-data parts instead of base64 inside the JSON (`media`). */
export type CallOptions = RequestOptions & { signal?: AbortSignal; timeout?: number; files?: Blob[] };
/** decide() and the methods built on it: also the call's own `failOpen` (false: none; else the client's). */
export type DecideOptions = CallOptions & { failOpen?: FailOpen | false };

const MAX_WAIT = 60;  // seconds: the longest wait before a retry; a longer Retry-After ends the retries

/** Whole milliseconds of a timeout in seconds, at most 2^32 - 1 (49 days). */
function timeoutMs(timeout: unknown): number {
  if (typeof timeout !== "number" || !Number.isFinite(timeout) || timeout <= 0 || timeout * 1000 > 2 ** 32 - 1)
    throw new RangeError(`timeout: a number of seconds > 0 (49 days at most), not ${String(timeout)}`);
  return Math.max(1, Math.round(timeout * 1000));
}

/** Seconds to wait after failed attempt `attempt` (0: the first): backoff × 2^attempt, at random between half and all
 *  of it (clients that failed together do not come back together), plus the server's Retry-After; undefined (no
 *  retry) when the Retry-After is longer than 60 s. */
export function retryWait(attempt: number, backoff: number, retryAfter?: number): number | undefined {
  if (retryAfter !== undefined && retryAfter > MAX_WAIT) return undefined;
  const step = Math.min(backoff * 2 ** Math.min(attempt, 64), MAX_WAIT);
  return (retryAfter ?? 0) + step / 2 + Math.random() * (step / 2);
}

// An attempt's signals are the client's own (an AbortController each), not AbortSignal.timeout / AbortSignal.any: those
// are missing in Safari before 17.4 and Firefox before 124, and Deno keeps a process alive until a native timeout
// fires once a listener depends on it (an aborted request's). Both are cleared when the attempt ends.

const MAX_DELAY = 2 ** 31 - 1;  // ms: setTimeout's longest delay (a longer one fires at once)

/** A signal that aborts after ms with a "TimeoutError", as AbortSignal.timeout's, and the stop of its timer (re-armed
 *  past setTimeout's 24.8 days, up to the 49 days a timeout may be). */
function timeoutSignal(ms: number): { signal: AbortSignal; clear: () => void } {
  const c = new AbortController();
  let timer: ReturnType<typeof setTimeout>;
  const arm = (left: number) => {
    timer = setTimeout(left > MAX_DELAY ? () => arm(left - MAX_DELAY)
      : () => c.abort(new DOMException("The operation timed out.", "TimeoutError")), Math.min(left, MAX_DELAY));
  };
  arm(ms);
  return { signal: c.signal, clear: () => clearTimeout(timer) };
}

/** A signal that aborts when any of `signals` does, with its reason, as AbortSignal.any's, and the stop of its
 *  listeners on those signals (a caller's signal may outlive many attempts). */
function anySignal(signals: AbortSignal[]): { signal: AbortSignal; clear: () => void } {
  const c = new AbortController();
  const done = new AbortController();
  for (const s of signals) {
    if (s.aborted) {
      c.abort(s.reason);
      break;
    }
    s.addEventListener("abort", () => c.abort(s.reason), { once: true, signal: done.signal });
  }
  return { signal: c.signal, clear: () => done.abort() };
}

/** Waits ms, or rejects with the reason of `signal` when it aborts first. */
function pause(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) return reject(signal.reason);
    const stop = () => {
      clearTimeout(timer);
      reject(signal?.reason);
    };
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", stop);
      resolve();
    }, ms);
    signal?.addEventListener("abort", stop, { once: true });
  });
}

function checkFailOpen(f: unknown, what: string): void {
  if (f !== undefined && f !== false && typeof f !== "function")
    throw new TypeError(`${what}: a function (error, questions) => answers, not ${String(f)}`);
}

const HAS_SCHEME = /^[a-zA-Z][a-zA-Z0-9+.-]*:/;

/** The server's URL, refused when the client is made unless it is an http(s) URL (relative to the page's in a
 *  browser): a malformed one failed every call as a network error, retried and answered by failOpen, as Python's
 *  client raises at once. Non-root relative browser URLs (e.g. "", "?tenant=blue", "api?tenant=blue") are resolved
 *  against the page's directory URL so page subpaths are preserved. */
function resolveBaseUrl(url: unknown): string {
  if (typeof url !== "string") throw new TypeError("url: must be a string");
  if (/[\x00-\x1f\x7f\s]/.test(url))
    throw new TypeError("url: invalid URL (whitespace and control characters are not allowed)");
  if ((url.split(/[?#]/, 1)[0] ?? "").includes("\\"))
    throw new TypeError("url: invalid URL (backslashes are not allowed)");
  if (url.startsWith("//"))
    throw new TypeError("url: protocol-relative URLs are not allowed; use http:// or https://");
  const hasScheme = HAS_SCHEME.test(url);
  if (hasScheme) {
    if (!/^https?:\/\/[^/?#]/i.test(url))
      throw new TypeError("url: expected an http:// or https:// URL (e.g. http://127.0.0.1:8000)");
    const sep = url.indexOf("://");
    const authority = url.slice(sep + 3).split(/[/?#]/, 1)[0] ?? "";
    if (authority.includes("@"))
      throw new TypeError("url: embedded credentials are not allowed; pass apiKey or headers instead");
    if (authority.endsWith(":"))
      throw new TypeError("url: invalid URL (empty port)");
  }
  const locHref = (globalThis as { location?: { href?: string } }).location?.href;
  let u: URL | undefined;
  try {
    if (hasScheme) {
      u = new URL(url);
    } else if (typeof locHref === "string") {
      u = new URL(url, new URL(".", locHref));
    }
  } catch {
    u = undefined;
  }
  if (u && (u.username || u.password))
    throw new TypeError("url: embedded credentials are not allowed; pass apiKey or headers instead");
  if (!u || (u.protocol !== "http:" && u.protocol !== "https:") || !u.hostname)
    throw new TypeError("url: expected an http:// or https:// URL (e.g. http://127.0.0.1:8000)");
  if (u.hash || url.includes("#"))
    throw new TypeError("url: URL fragments (#...) are not allowed");
  if (!hasScheme && !url.startsWith("/")) {
    return u.href;
  }
  return url;
}

function splitBase(rawUrl: string): [string, string] {
  const q = rawUrl.indexOf("?");
  const base = (q === -1 ? rawUrl : rawUrl.slice(0, q)).replace(/\/+$/, "");
  const query = q === -1 ? "" : rawUrl.slice(q);
  return [base, query === "?" ? "" : query];
}

function normalizeOrigin(rawUrl: string): string {
  const [base, query] = splitBase(rawUrl);
  if (!base && rawUrl.startsWith("/") && query) return `/${query}`;
  return `${base}${query}`;
}

function joinUrl(origin: string, path: string): string {
  const [base, query] = splitBase(origin);
  return `${base}${path}${query}`;
}

const HEADER_NAME = /^[!#$%&'*+\-.^_`|~0-9A-Za-z]+$/;

function checkHeaders(headers: Record<string, string>): void {
  const entries = Object.entries(headers);
  for (const [k, v] of entries) {
    if (!HEADER_NAME.test(k)) throw new TypeError(`headers: invalid header name ${JSON.stringify(k)}`);
    if (/[\x00-\x08\x0a-\x1f\x7f]/.test(v) || /[^\x00-\xff]/.test(v))
      throw new TypeError(`headers: invalid value for header ${JSON.stringify(k)}`);
  }
  if (typeof Headers !== "undefined") {
    try {
      new Headers(entries);
    } catch (e) {
      throw new TypeError("headers: invalid header", { cause: e });
    }
  }
}

function withoutContentType(headers: Record<string, string>): Record<string, string> {
  const out: Record<string, string> = Object.create(null);
  for (const [k, v] of Object.entries(headers)) if (k !== "content-type") out[k] = v;
  return out;
}

/** C: the options the client was made with, as written (`new Basal({ failOpen })`): with a failOpen function the
 *  decision methods' answers may be null and without a trace (types.ts MayFailOpen). */
export class Basal<C extends BasalOptions = {}> {
  readonly url: string;
  readonly origin: string;
  private readonly timeoutMs: number;
  private readonly retries: number;
  private readonly backoff: number;
  private readonly failOpen?: FailOpen;
  private readonly headers: Record<string, string>;
  private readonly fetchImpl: typeof fetch;
  private readonly defaults: RequestOptions;

  constructor(options: C = {} as C) {
    const rawUrl = options.url ?? "http://127.0.0.1:8000";
    const resolvedUrl = resolveBaseUrl(rawUrl);
    this.origin = normalizeOrigin(resolvedUrl);
    this.url = joinUrl(this.origin, "/v1/systemone");
    this.timeoutMs = timeoutMs(options.timeout ?? 60);
    const retries = options.retries ?? 0;
    if (!Number.isInteger(retries) || retries < 0) throw new RangeError(`retries: an integer >= 0, not ${String(retries)}`);
    const backoff = options.backoff ?? 0.5;
    if (typeof backoff !== "number" || !Number.isFinite(backoff) || backoff < 0)
      throw new RangeError(`backoff: a number of seconds >= 0, not ${String(backoff)}`);
    checkFailOpen(options.failOpen, "failOpen");
    this.retries = retries;
    this.backoff = backoff;
    this.failOpen = options.failOpen || undefined;
    // names in lower case, as fetch's Headers keeps them: a "Content-Type" or "Authorization" given in another case
    // replaces the client's own instead of being sent next to it ("application/json, application/json"); sent with a
    // JSON body only (attempt)
    this.headers = Object.create(null) as Record<string, string>;
    this.headers["content-type"] = "application/json";
    for (const [k, v] of Object.entries(options.headers ?? {})) this.headers[k.toLowerCase()] = String(v);
    if (options.apiKey !== undefined && options.apiKey !== "") {
      if (typeof options.apiKey !== "string") throw new TypeError("apiKey: must be a string");
      const key = options.apiKey.trim();
      if (key) {
        if (/[\x00-\x1f\x7f]/.test(key) || /[^\x00-\x7f]/.test(key))
          throw new TypeError("apiKey: invalid header value");
        this.headers["authorization"] = `Bearer ${key}`;
      }
    }
    checkHeaders(this.headers);
    // called as a plain function, never as a method of this client: the native fetch of browsers and Cloudflare
    // Workers throws "Illegal invocation" when its `this` is another object
    const given = options.fetch;
    this.fetchImpl = given ? (input, init) => given(input, init) : (input, init) => fetch(input, init);
    this.defaults = {};
    if (options.earlyExit) this.defaults.early_exit = options.earlyExit;
    if (options.facts) this.defaults.facts = options.facts;
  }

  /** One call: attempts until one succeeds, the error is not retryable or the retries are spent (then it throws). */
  private async call(
    method: "GET" | "POST",
    path: string,
    body?: unknown,
    signal?: AbortSignal,
    timeout?: number,
  ): Promise<unknown> {
    const ms = timeout === undefined ? this.timeoutMs : timeoutMs(timeout);
    // the body serialized once, before any attempt: a value JSON cannot hold (a circular object, a BigInt, or a
    // non-finite number) throws its own TypeError here, never a network error that is retried and fails open
    const payload = body === undefined || body instanceof Multipart ? body : jsonStringify(body);
    for (let attempt = 0; ; attempt++) {
      try {
        return await this.attempt(method, path, payload, signal, ms);
      } catch (e) {
        const wait = e instanceof BasalError && e.retryable && attempt < this.retries
          ? retryWait(attempt, this.backoff, e.retryAfter) : undefined;
        if (wait === undefined) throw e;
        await pause(wait * 1000, signal);
      }
    }
  }

  private async attempt(method: "GET" | "POST", path: string, body: string | Multipart | undefined,
    signal: AbortSignal | undefined, ms: number): Promise<unknown> {
    const { signal: timeout, clear: stopTimer } = timeoutSignal(ms);
    const both = signal ? anySignal([signal, timeout]) : { signal: timeout, clear: () => undefined };
    const sig = both.signal;
    const clear = () => {
      stopTimer();
      both.clear();
    };
    let r: Response;
    let text: string;
    // a multipart body's Content-Type, with the boundary, is fetch's; a GET has no body, and a Content-Type on it made
    // every browser call a CORS preflight
    const ownType = typeof body === "string";
    try {
      try {
        r = await this.fetchImpl(joinUrl(this.origin, path), {
          method,
          headers: ownType ? this.headers : withoutContentType(this.headers),
          body: body instanceof Multipart ? body.form() : body,
          signal: sig,
          // never followed: fetch's default re-sent the state and the key (Authorization, x-api-key) to wherever a 307
          // pointed, and took that server's answer; a redirect is a BasalError that does not fail open (failsOpen)
          redirect: "manual",
        });
      } catch (e) {
        if (timeout.aborted) throw new BasalError("timeout", `no answer in ${ms / 1000} s`, { cause: e });
        if (signal?.aborted) throw e;
        throw new BasalError("network", e instanceof Error ? e.message : String(e), { cause: e });
      }
      if (r.type === "opaqueredirect")  // (a browser's redirect, whose status and Location it hides: status 0)
        throw new BasalError("server", "the server answered with a redirect, which the client does not follow: give the " +
          "server's own URL", { status: 0 });
      try {  // the body too: it can stall or break after the headers came
        text = await r.text();
      } catch (e) {
        if (signal?.aborted) throw e;
        if ((r.status >= 300 && r.status < 400) || (r.status >= 400 && r.status < 500 && r.status !== 408 && r.status !== 429)) {
          const base = errorFromResponse(r.status, "", retryAfterOf(r.headers?.get("retry-after")));
          const detail = timeout.aborted ? "timed out reading response body" : "failed to decode response body";
          throw new BasalError(base.kind, detail, {
            status: r.status,
            retryAfter: base.retryAfter,
            cause: e,
          });
        }
        if (timeout.aborted) throw new BasalError("timeout", `no answer in ${ms / 1000} s`, { cause: e });
        throw new BasalError("network", e instanceof Error ? e.message : String(e), { cause: e });
      }
    } finally {
      clear();
    }
    if (r.status !== 200) throw errorFromResponse(r.status, text, retryAfterOf(r.headers?.get("retry-after")));
    try {
      return JSON.parse(text);
    } catch (e) {
      throw new BasalError("server", "the response is not JSON", { status: r.status, body: text, cause: e });
    }
  }

  /** The whole response of POST /v1/systemone: model, answers and usage, and with `trace: true` its `trace` (it throws
   *  on failure; no `failOpen`). */
  async request<const Q extends Questions, O extends CallOptions = {}>(
    state: unknown,
    questions: Q,
    options: O = {} as O,
  ): Promise<DecisionResponse<ResponseAnswersOf<Q, O>>> {
    const { signal, timeout, failOpen: _, files, ...fields } = options as DecideOptions;
    const body = { state, questions, ...this.defaults, ...defined(fields) };
    const send = files === undefined || (Array.isArray(files) && files.length === 0) ? body
      : new Multipart(body, await mediaFiles(files));
    const res = await this.call("POST", "/v1/systemone", send, signal, timeout);
    const found = res !== null && typeof res === "object" ? (res as { answers?: unknown }).answers : undefined;
    // (a 200 of a proxy or gateway with its own JSON: an error as basal/client.py's, not a result without answers)
    if (found === null || typeof found !== "object" || Array.isArray(found))
      throw new BasalError("server", "the response has no answers", { status: 200, body: JSON.stringify(res) });
    const answers = Object.fromEntries(
      Object.entries(found as Record<string, unknown>).map(([k, a]) => {
        if (a !== null && (typeof a !== "object" || Array.isArray(a))) {
          throw new BasalError("server", `the response has a malformed answer for ${JSON.stringify(k)}`, {
            status: 200,
            body: JSON.stringify(res),
          });
        }
        return [k, complete(a)];
      }),
    );
    return { ...(res as DecisionResponse), answers } as DecisionResponse<ResponseAnswersOf<Q, O>>;
  }

  /** The answers to named questions about `state` (text or JSON). A question skipped by ask_if has the answer null.
   *  With `failOpen` (the call's, else the client's), a failure of the server or the network answers what it returns.
   *  With `trace: true` each answer has its `trace`; with `errors: "per_question"` a question the server cannot answer
   *  has a QuestionError (isQuestionError) and the others their answers. */
  async decide<const Q extends Questions, O extends DecideOptions = {}>(
    state: unknown,
    questions: Q,
    options: O = {} as O,
  ): Promise<DecideAnswersOf<C, Q, O>> {
    const { failOpen, ...call } = options as DecideOptions;
    checkFailOpen(failOpen, "failOpen");
    try {
      const res = await this.request(state, questions, call);
      if (questions && typeof questions === "object" && !Array.isArray(questions)) {
        const missing = Object.keys(questions).filter(
          (k) => (questions as Record<string, unknown>)[k] !== undefined && !hasOwn(res.answers, k),
        );
        if (missing.length)
          throw new BasalError("server", `the response is missing answers for: ${missing.join(", ")}`,
            { status: 200, body: JSON.stringify(res) });
      }
      const traces = call.trace === true && res.trace && typeof res.trace === "object" && !Array.isArray(res.trace)
        ? res.trace : undefined;
      if (!traces) return res.answers as DecideAnswersOf<C, Q, O>;
      return Object.fromEntries(Object.entries(res.answers).map(([k, a]) =>
        [k, a && typeof a === "object" && hasOwn(traces, k) && traces[k] !== undefined ? { ...a, trace: traces[k] } : a])) as
        DecideAnswersOf<C, Q, O>;
    } catch (e) {
      const f = failOpen === undefined ? this.failOpen : failOpen || undefined;
      if (!f || !(e instanceof BasalError) || !failsOpen(e)) throw e;
      const given: unknown = await f(e, questions);
      if (!given || typeof given !== "object" || Array.isArray(given))
        throw new TypeError(`failOpen must return the answers by question name, not ${String(given)}`, { cause: e });
      const answers = {
        ...Object.fromEntries(
          Object.keys(questions).filter((k) => (questions as Record<string, unknown>)[k] !== undefined).map((k) => [k, null]),
        ),
        ...given,
      };
      return Object.fromEntries(Object.entries(answers).map(([k, a]) => [k, complete(a)])) as
        DecideAnswersOf<C, Q, O>;
    }
  }

  /** One choice question. `criteria`: {key: description}, or a list of keys. Through basal-router --fallback the
   *  answer may be the fallback LLM's (`answered_by: "fallback"`, probabilities possibly null). */
  async choice<E extends OneQuestion & DecideOptions = {}>(
    state: unknown,
    question: string,
    criteria: Criteria,
    extra: E = {} as E,
  ): Promise<CallAnswer<C, E, ChoiceAnswer | FallbackChoiceAnswer>> {
    const [own, options] = split(extra, QUESTION_FIELDS);
    const q = defined({ type: "choice", instructions: question, criteria, ...own });
    return (await this.decide(state, { q } as Questions, options))["q"] as CallAnswer<C, E, ChoiceAnswer |
      FallbackChoiceAnswer>;
  }

  /** One yes/no question; `sides.yes` and `sides.no` describe the two outcomes (optional). `extra.decision_rule`
   *  (experimental) selects a decision rule: the answer's `decision`. */
  async yesNo<E extends OneQuestion & DecisionRuleSelector & DecideOptions = {}>(
    state: unknown,
    question: string,
    sides: { yes?: string; no?: string } = {},
    extra: E = {} as E,
  ): Promise<CallAnswer<C, E, NoulAnswer>> {
    const [own, options] = split(extra, RULED_FIELDS);
    const criteria: Record<string, string> = {};
    if (sides.yes) criteria["true"] = sides.yes;
    if (sides.no) criteria["false"] = sides.no;
    // (no sides: no criteria, as basal_sdk's yes_no sends it)
    const q = defined({ type: "noul", instructions: question, criteria: Object.keys(criteria).length ? criteria : undefined,
      ...own });
    return (await this.decide(state, { q } as Questions, options))["q"] as CallAnswer<C, E, NoulAnswer>;
  }

  /** One score question; `levels` lowest first. `extra.decision_rule` (experimental) selects a decision rule: the
   *  answer's `decision`. */
  async score<E extends OneQuestion & DecisionRuleSelector & DecideOptions = {}>(
    state: unknown,
    question: string,
    levels: string[],
    extra: E = {} as E,
  ): Promise<CallAnswer<C, E, ScoreAnswer>> {
    const [own, options] = split(extra, RULED_FIELDS);
    const q = defined({ type: "score", instructions: question, criteria: levels, ...own });
    return (await this.decide(state, { q } as Questions, options))["q"] as CallAnswer<C, E, ScoreAnswer>;
  }

  /** The answers to a ready question set ("triage", "moderation", "compliance") about `state`. The wording is in
   *  `lang`, else the call's `options.lang`, else the language of the state, and the request says that language
   *  (`lang`), as basal_sdk's preset() does: the server then reads every question in it, whatever its own detection. */
  async preset(
    state: unknown,
    name: string,
    lang?: "pl" | "en",
    maxError?: number,
    options: DecideOptions = {},
  ): Promise<Record<string, Answer | null>> {
    const l = lang ?? (options.lang === "pl" || options.lang === "en" ? options.lang : langOf(state));
    return this.decide(state, presetQuestions(name, l, state, maxError), { ...options, lang: l });
  }

  /** Runs the "guard_input" / "guard_output" battery on `state` and decides pass / review / block / support
   *  (see guard() in basal_sdk/presets.py). `maxError` takes the thresholds from the model's calibration. */
  async guard(
    state: unknown,
    opts: { kind?: "input" | "output"; policy?: string | GuardPolicy; lang?: "pl" | "en"; maxError?: number } &
      CallFlow = {},
  ): Promise<GuardDecision & { answers: Record<string, Answer | null> }> {
    const policy = opts.policy ?? "strict";
    resolvePolicy(policy);
    validateMaxError(opts.maxError);
    const answers = await this.preset(state, `guard_${opts.kind ?? "input"}`, opts.lang, opts.maxError, flow(opts));
    return { ...guard(answers, policy, opts.maxError, opts.kind ?? "input"), answers };
  }

  /** Runs "route_intent" on `state`: the intent, or "human" on low confidence or abstain. */
  async route(
    state: unknown,
    opts: { lang?: "pl" | "en"; minConfidence?: number; maxError?: number } & CallFlow = {},
  ): Promise<RouteDecision & { answers: Record<string, Answer | null> }> {
    const minConfidence = opts.minConfidence ?? 0.6;
    validateUnitThreshold(minConfidence, "minConfidence");
    validateMaxError(opts.maxError);
    const answers = await this.preset(state, "route_intent", opts.lang, opts.maxError, flow(opts));
    return { ...route(answers, minConfidence, opts.maxError), answers };
  }

  /** GET /v1/models; `options.timeout`: of this call. */
  async models(signal?: AbortSignal, options: { timeout?: number } = {}): Promise<ModelInfo[]> {
    const res = await this.call("GET", "/v1/models", undefined, signal, options.timeout);
    const found = res !== null && typeof res === "object" ? (res as { models?: unknown }).models : undefined;
    // (a 200 of a proxy or gateway with its own JSON: an error, as request()'s without answers)
    if (!Array.isArray(found))
      throw new BasalError("server", "the response has no models", { status: 200, body: JSON.stringify(res) });
    return found as ModelInfo[];
  }

  /** GET /v1/capabilities (basal 3.0 servers): question types, options, the values each request field takes (an empty
   *  list: not taken; `trace`, `errors`, and `media_upload` "multipart" for `files`) and limits, and through
   *  basal-router its own part, `router` (types.ts Capabilities). `options.timeout`: of this call. */
  async capabilities(signal?: AbortSignal, options: { timeout?: number } = {}): Promise<Capabilities> {
    return (await this.call("GET", "/v1/capabilities", undefined, signal, options.timeout)) as Capabilities;
  }

  /** GET /health: how many decision requests run and wait (`long`: those of the long lane); both 0: the server is
   *  idle. Its 503 (still starting, or an engine call stalled) throws a BasalError "unavailable", as any 503 does.
   *  `options.timeout`: of this call. */
  async health(signal?: AbortSignal, options: { timeout?: number } = {}): Promise<Health> {
    return (await this.call("GET", "/health", undefined, signal, options.timeout)) as Health;
  }
}

/** What guard() and route() pass on to their call: its signal, timeout and failOpen. */
type CallFlow = { signal?: AbortSignal; timeout?: number; failOpen?: FailOpen | false };

function flow(o: CallFlow): DecideOptions {
  return defined({ signal: o.signal, timeout: o.timeout, failOpen: o.failOpen });
}

/** The question fields choice(), yesNo() and score() take in `extra` (the rest is the request's: lang, trace, ...).
 *  evidence, ask_if and depends_on went to the request body, where basal-serve does not read them. */
type OneQuestion = Pick<QuestionBase, "option_keys" | "evidence" | "ask_if" | "depends_on"> & SetAndAbstain;
const QUESTION_FIELDS = ["coverage", "max_error", "option_keys", "evidence", "ask_if", "depends_on"];
const RULED_FIELDS = [...QUESTION_FIELDS, "decision_rule"];

/** extra split into (the question's own fields, the call's options). */
function split(extra: object, fields: string[]): [Record<string, unknown>, DecideOptions] {
  const own: Record<string, unknown> = Object.create(null);
  const rest: Record<string, unknown> = Object.create(null);
  for (const [k, v] of Object.entries(extra)) (fields.includes(k) ? own : rest)[k] = v;
  return [own, rest as DecideOptions];
}

function defined<T extends Record<string, unknown>>(o: T): T {
  return Object.fromEntries(Object.entries(o).filter(([, v]) => v !== undefined)) as T;
}
