# Security policy

## Reporting a vulnerability

Report security issues privately through GitHub Security Advisories for this repository. Do not open a public issue first. The repository owner is the GitHub account `itsthecsguy`. Include reproduction steps, the commit SHA or version, and the affected endpoint or crate.

## Self-hosting security guidance

- **Bind address and authentication.** `loopy serve` binds `127.0.0.1` by default, so only the local machine can reach it. If you bind another address with `--host`, or put `loopy` behind a reverse proxy, set `--api-key` or `LOOPY_API_KEY`. With a key set, `/v1/*` and `/metrics` reject requests that do not carry it. If the bind address is not loopback and no key is set, the server prints a warning at startup and still starts. Anyone who can connect can then use the model.
- **CORS.** `--cors-origin` has no default. Without it the server sends no CORS headers, so a web page on another origin cannot read its responses. The built-in Web UI is same-origin and does not need the flag. If a browser app on another origin needs the API, pass that one origin. `--cors-origin '*'` lets any page read the responses.
- **Docker.** `docker-compose.yml` publishes the port on `127.0.0.1` only. Set `LOOPY_PUBLISH_ADDR=0.0.0.0` to expose it on the network, and set `LOOPY_API_KEY` when you do. The plain `Dockerfile` command runs `serve --host 0.0.0.0`, which binds all interfaces inside the container. With `docker run -p` you choose the published address yourself, so publish on `127.0.0.1` or set a key.
- **Public health endpoints.** `/health`, `/ready`, `/`, and `/assets/*` need no key, so load balancers and container probes can reach them. `/health` returns the model name, its aliases and the context size to anyone who can connect. Pass `--no-ui` to turn off `/` and `/assets/*` in API-only deployments.
- **Model files.** Treat every GGUF and `.lpack` file as untrusted input, and run only files from sources you trust. `loopy pull` checks one thing about a file's content: a file named `.gguf` must start with the 4-byte `GGUF` magic. Downloads are not pinned to a hash, so `loopy pull` cannot tell a replaced file from the original. The GGUF parser checks the counts and offsets it reads against the file size. The engines then memory-map the tensor data and read it on the host and the GPU. If a model file crashes `loopy`, report it as a security issue.
- **Secrets.** Never commit `.env` files, `LOOPY_API_KEY` values, or `HF_TOKEN` credentials to source control.
