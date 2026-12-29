# Security Policy

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities.

Instead, report suspected vulnerabilities privately using GitHub Security
Advisories for this repository:

- <https://github.com/JMNI-labs/superalloy/security/advisories/new>

Include:

- A clear description of the issue and affected crate or module (for example:
  `ingot` signature verification, `forge` HTTP/SSE server, `temper-mgr` Unix
  socket broker, or `lattice` signed grants).
- Minimal reproduction steps or proof-of-concept payloads.
- Affected version/commit and macOS version.

We aim to acknowledge reports within 5 business days and coordinate a fix and
disclosure timeline privately.

## Scope Notes

- `superalloy` binds `127.0.0.1` by default; exposing `forge` on a LAN or
  untrusted network requires your own TLS/authentication boundary.
- Signed `ingot` artifacts are verified against `~/.config/superalloy/publisher.json`
  (Ed25519). Treat private signing keys with strict filesystem permissions.
