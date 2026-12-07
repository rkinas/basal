/** What went wrong:
 *  - "validation" (422): the request is invalid and must be changed;
 *  - "unavailable" (503): the GPU ran out of memory (code OUT_OF_MEMORY), an engine call stalled (ENGINE_STALLED), or
 *    the server is still starting or has --max-requests in flight (code OVERLOADED, with Retry-After); `code` tells
 *    them apart; a retry later or on another server may succeed;
 *  - "server" (500 and other statuses; 429, 502 and 504, from a proxy or a router in front or past basal-serve's
 *    --request-timeout, are retryable);
 *  - "timeout" / "network": no answer, or the response broke off (the request may or may not have run). */
export type ErrorKind = "validation" | "unavailable" | "server" | "timeout" | "network";

/** Statuses a later retry may get past: too many requests, and a gateway (proxy, router) without an answer. */
const RETRYABLE = new Set([429, 502, 503, 504]);

export class BasalError extends Error {
  readonly kind: ErrorKind;
  /** The HTTP status; undefined for "timeout" and "network". */
  readonly status?: number;
  /** The server's error message (both error formats: {"error": "..."} and --error-format openai). */
  readonly detail: string;
  /** The type of an --error-format openai body ("validation_error" | "server_error"). */
  readonly type?: string;
  /** The raw response body. */
  readonly body?: string;
  /** Seconds, the response's Retry-After (basal-serve sends one with 503 OVERLOADED and while it starts). */
  readonly retryAfter?: number;
  /** A 422 refusing a question's decision_rule (experimental): why (no_rules, unknown_rule, schema_mismatch, ...). */
  readonly decisionRulesCode?: string;
  /** The server's error code (basal-serve: INVALID_REQUEST, OVERLOADED, OUT_OF_MEMORY, ENGINE_STALLED, TIMEOUT,
   *  INTERNAL_ERROR), which tells the 503s apart; undefined without one. */
  readonly code?: string;

  constructor(
    kind: ErrorKind,
    detail: string,
    opts: {
      status?: number; type?: string; body?: string; retryAfter?: number; decisionRulesCode?: string; code?: string;
      cause?: unknown;
    } = {},
  ) {
    super(opts.status !== undefined ? `basal: HTTP ${opts.status}: ${detail}` : `basal: ${detail}`, { cause: opts.cause });
    this.name = "BasalError";
    this.kind = kind;
    this.detail = detail;
    this.status = opts.status;
    this.type = opts.type;
    this.body = opts.body;
    this.retryAfter = opts.retryAfter;
    this.decisionRulesCode = opts.decisionRulesCode;
    this.code = opts.code;
  }

  /** True for the errors where the same request may succeed later (429, 502, 503, 504, timeout, network): those the
   *  client's `retries` retry. */
  get retryable(): boolean {
    return this.kind === "unavailable" || this.kind === "timeout" || this.kind === "network" ||
      (this.status !== undefined && RETRYABLE.has(this.status));
  }
}

/** True for the errors `failOpen` answers: the server's or the network's (HTTP 429 and 5xx, a response that is not
 *  JSON, a timeout, a network error). A request the server refuses as it is (422, 401 / 403, other 4xx) must change,
 *  so it still throws, as does a redirect, which the client never follows (3xx, or status 0: a browser's opaque
 *  redirect; the URL is not the server's). */
export function failsOpen(e: BasalError): boolean {
  return e.status === undefined || e.status === 429 || e.status >= 500 || (e.status >= 100 && e.status < 300);
}

const RETRY_NUM = /^[+-]?(?:\d+\.?\d*|\.\d+)$/;

// An HTTP date (IMF-fixdate, RFC 850, or RFC 2822's with a zone) and asctime's (no zone: UTC), matching basal_sdk.
const HTTP_DATE =
  /^(?:[A-Za-z]{3,9}, )?(\d{1,2})[ -]([A-Za-z]{3})[ -](\d{2}|\d{4}) (\d{2}):(\d{2})(?::(\d{2}))? (GMT|UTC|UT|[+-](?:[01]\d|2[0-3])[0-5]\d)$/;
const ASCTIME = /^(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun) ([A-Za-z]{3}) ([ \d]\d) (\d{2}):(\d{2}):(\d{2}) (\d{4})$/i;
const MONTHS: Record<string, number> = Object.assign(Object.create(null), {
  jan: 0, feb: 1, mar: 2, apr: 3, may: 4, jun: 5, jul: 6, aug: 7, sep: 8, oct: 9, nov: 10, dec: 11,
});

/** A Retry-After header in seconds (a decimal number of seconds or an HTTP date; never below 0), undefined without a
 *  valid one. */
export function retryAfterOf(value: string | null | undefined): number | undefined {
  const v = (value ?? "").trim();
  if (!v) return undefined;
  const s = RETRY_NUM.test(v) ? Number(v) : (dateOf(v) - Date.now()) / 1000;
  return Number.isFinite(s) ? Math.max(0, s) : undefined;
}

function utcDate(year: number, mon: string, day: number, hour: number, min: number, sec: number, tzOffsetMin = 0): number {
  const m = MONTHS[mon.toLowerCase()];
  if (m === undefined || hour > 23 || min > 59 || sec > 59) return NaN;
  const d = new Date(Date.UTC(year, m, day, hour, min, sec));
  if (year < 100) d.setUTCFullYear(year);
  if (d.getUTCFullYear() !== year || d.getUTCMonth() !== m || d.getUTCDate() !== day) return NaN;
  return d.getTime() - tzOffsetMin * 60_000;
}

function dateOf(v: string): number {
  const hm = HTTP_DATE.exec(v);
  if (hm) {
    const [, ds = "", mon = "", ys = "", hrs = "", mins = "", secs, tz = ""] = hm;
    let year = Number(ys);
    if (ys.length === 2) year += year < 69 ? 2000 : 1900;
    let offset = 0;
    if (tz.startsWith("+") || tz.startsWith("-")) {
      const sign = tz[0] === "-" ? -1 : 1;
      offset = sign * (Number(tz.slice(1, 3)) * 60 + Number(tz.slice(3, 5)));
    }
    return utcDate(year, mon, Number(ds), Number(hrs), Number(mins), secs ? Number(secs) : 0, offset);
  }
  const am = ASCTIME.exec(v);
  if (am) {
    const [, mon = "", ds = "", hrs = "", mins = "", secs = "", ys = ""] = am;
    return utcDate(Number(ys), mon, Number(ds.trim()), Number(hrs), Number(mins), Number(secs));
  }
  return NaN;
}

/** The error of a non-200 response; retryAfter: its Retry-After in seconds. */
export function errorFromResponse(status: number, text: string, retryAfter?: number): BasalError {
  let detail = text;
  let type: string | undefined;
  let decisionRulesCode: string | undefined;
  let code: string | undefined;
  try {
    const j = JSON.parse(text) as { error?: unknown; decision_rules_code?: unknown; code?: unknown };
    if (typeof j.error === "string") detail = j.error;
    else if (j.error && typeof j.error === "object") {
      const e = j.error as { message?: unknown; type?: unknown; decision_rules_code?: unknown };
      if (typeof e.message === "string") detail = e.message;
      if (typeof e.type === "string") type = e.type;
      if (typeof e.decision_rules_code === "string") decisionRulesCode = e.decision_rules_code;
    }
    if (typeof j.decision_rules_code === "string") decisionRulesCode = j.decision_rules_code;
    if (typeof j.code === "string") code = j.code;
  } catch {
    // not JSON: the text is the detail
  }
  const kind: ErrorKind = status === 422 ? "validation" : status === 503 ? "unavailable" : "server";
  return new BasalError(kind, detail, { status, type, body: text, retryAfter, decisionRulesCode, code });
}
