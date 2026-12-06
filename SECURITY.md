# Security policy

## Supported versions

The latest 3.0.x release gets security fixes. Older lines (2.x, and the 3.0 releases before the latest) do not:
upgrade to the latest 3.0.x.

## Reporting a vulnerability

Report it privately, through the repository's Security tab: **Report a vulnerability**
(<https://github.com/rkinas/basal/security/advisories/new>). Please don't open a public issue, pull request or
discussion about it.

Include what you can: the version (`pip show basal-engine`), the command line, and the steps or a request that show
the problem.

## What to expect

- An acknowledgement of your report.
- A fix in a patch release of the latest 3.0.x.
- Credit for the report, if you want it.

## Scope

These matter most:

- **basal-serve on a network address** (`--host 0.0.0.0` or another address that is not loopback; the default is
  127.0.0.1): `--api-keys`, the Origin and Host checks (`--cors-origins`, `--allowed-hosts`) and the web UI (`--ui`).
- **The vLLM servers basal-serve starts** for `--think auto` and `--chat sidecar`. They listen on 127.0.0.1 and answer
  only a key made for them at start-up.
- **Files that run as code**: prepared kernels (`--prepared`; see `BASAL_PREPARED_TRUST` and `BASAL_PREPARED_LOCAL` in
  [SERVING](docs/SERVING.md)) and checkpoints that ship code of their own. Load only what you trust.
- **basal-router**: its API keys, the requests it passes on to replicas, and its `--ui`.

For deployment hardening details (header/body bounds, chat sidecar media URL restrictions, API key isolation, and
proxy handling), see [Serving security notes](docs/SECURITY.md).
