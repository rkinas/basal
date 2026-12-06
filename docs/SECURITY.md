# Serving Security Notes

For vulnerability reporting and supported versions, see [SECURITY.md](../SECURITY.md).

## HTTP Header and Body Bounds

Both `basal-serve` and `basal-router` enforce protocol-level bounds before application code runs:

- **HTTP request line and headers**: capped at 64 KiB total (`431 Request Header Fields Too Large`) and a 30-second
  header-completion timeout (`408 Request Timeout`), including on `basal-serve`'s startup placeholder listener.
- **Request bodies**: capped by `--max-body-mb` (`413 Payload Too Large`) and `--body-timeout` (`408 Request Timeout`),
  with structural container-count checks before JSON parsing and thread-pool offloading for bodies above 1 MiB.

## Chat Sidecar Media URLs (`--chat sidecar`)

When `--chat sidecar` proxies `POST /v1/chat/completions` to a local or external OpenAI-compatible server (such as
vLLM), external media URLs (`http://`, `https://`, `file://`, etc.) in `messages` content parts (`image_url`,
`audio_url`, `video_url`, `input_audio`, `file`) are refused with HTTP `400` to prevent Server-Side Request Forgery
(SSRF). Clients must send inline `data:` URLs instead.

## Authentication, Origins, and Web UI

- **API keys (`--api-keys`)**: per-key concurrency limits (`--max-requests-per-key`), `last_used` tracking
  (`GET /v1/keys`), and UI request ownership (`--ui on` / `--ui full`) are keyed by each key's SHA-256 digest, so
  multiple keys sharing a name (e.g., during key rotation) remain isolated.
- **Origin and CORS checks (`--cors-origins`, `--allowed-hosts`)**: `--cors-origins` entries are validated as `*` or
  `http(s)://host[:port]` and normalized once for both the Origin check and `CORSMiddleware`. An `https` server never
  treats a plain `http` `Origin` on the same host and port as same-origin.
- **Web UI (`--ui`)**: non-admin API keys see only their own recent requests on both `basal-serve` and `basal-router`.
  With `--ui full`, inline base64 `media`/`images` payloads are replaced with byte counts, and unparsed raw bodies are
  capped to a 64 KiB UTF-8 preview.
- **Proxy handling**: loopback and local-machine targets (`localhost`, `127.0.0.0/8`, `::1`, `0.0.0.0`, `::`, IPv4
  mapped forms) bypass `HTTP_PROXY`/`ALL_PROXY`, including for `--fallback`, `--chat-url`, and `--think-url`.
