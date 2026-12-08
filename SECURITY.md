# Security Policy

## Reporting a vulnerability

Report security issues privately through GitHub Security Advisories for this repository, or contact the maintainers before opening a public issue. Include reproduction steps, the commit SHA or version, and affected endpoint or crate details.

## Self-hosting security guidance

- **Bind address and authentication.** `loopy serve` defaults to `--host 127.0.0.1` so the HTTP server is only reachable on loopback. Whenever binding `--host 0.0.0.0` or placing `loopy` behind a reverse proxy, set `--api-key` or `LOOPY_API_KEY` so `/v1/*` and `/metrics` reject unauthenticated requests, and narrow `--cors-origin` to trusted browser origins.
- **Public health endpoints.** `/health`, `/ready`, `/`, and `/assets/*` remain accessible without authentication so load balancers and container probes can check server liveness. Pass `--no-ui` to disable `/` and `/assets/*` in API-only deployments.
- **Model files.** Only run GGUF and `.lpack` files from sources you trust. `loopy pull` checks GGUF headers before committing downloads to cache, and memory-mapped model files are read directly by host and GPU loaders.
- **Secrets.** Never commit `.env` files, `LOOPY_API_KEY` values, or `HF_TOKEN` credentials to source control.
