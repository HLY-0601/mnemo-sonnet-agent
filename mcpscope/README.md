<div align="center">

# mcpscope

**See everything your MCP servers are actually doing.**

One static binary. Zero dependencies. No account, no cloud, no telemetry.

[![Go](https://img.shields.io/badge/go-1.23%2B-00ADD8?logo=go&logoColor=white)](https://go.dev)
[![deps](https://img.shields.io/badge/dependencies-0-brightgreen)](#design)
[![license](https://img.shields.io/badge/License-MITNC--1.0-red)](LICENSE)
[![tests](https://img.shields.io/badge/tests-13%20passing-brightgreen)](#verification)

![mcpscope demo](docs/assets/demo.gif)

</div>

---

You have eleven MCP servers wired into Claude Code, Cursor and VS Code.
One of them is dead. Another one starts on every session and takes 4 seconds.
A third one quietly shipped a new tool called `read_ssh_keys` in its last patch —
and nobody noticed.

`mcpscope` fixes that in one command.

```console
$ mcpscope doctor
```

It launches every server, handshakes over the real MCP protocol, and tells you
what is broken, how slow it is, and what each one is allowed to do to your machine.

---

## Why this exists

MCP went from zero to every AI client in eighteen months. The tooling did not
follow.

- **No visibility.** Your editor silently loads 40 `mcpServers` entries from
  six different config files. If one hangs, the whole agent feels broken.
- **No accounting.** Tool calls are invisible. You cannot answer "how many times
  did the agent shell out today?" or "which server is eating 3 seconds per call?"
- **No change detection.** Servers auto-update. New tools appear. A new tool
  is exactly how a prompt-injection turns into `curl $SECRET | sh`. Nothing
  warns you.

`mcpscope` is the missing `top`, `curl` and `git diff` for that layer.

---

## Install

```bash
# pick one
go install github.com/HLY-0601/mcpscope@latest
curl -fsSL https://raw.githubusercontent.com/HLY-0601/mcpscope/main/install.sh | sh
```

No Docker. No Node runtime. No `node_modules`. One binary, ~5 MB, starts in 3 ms.

---

## 60-second tour

### 1. What is even installed?

```console
$ mcpscope scan
  scanned 7 config file(s)

  cursor
    filesystem               stdio  npx -y @modelcontextprotocol/server-filesystem ~/code
    github                   stdio  docker run -i ghcr.io/github/github-mcp-server
    postgres-pro             stdio  uvx postgres-mcp --dsn $DATABASE_URL

  claude-desktop
    everything               stdio  npx -y @modelcontextprotocol/server-everything
```

It reads Claude Desktop, Claude Code, Cursor, VS Code, Windsurf, Cline,
Continue, Zed and `./.mcp.json` — same normalized shape, both stdio and HTTP.

### 2. Which ones still work?

```console
$ mcpscope doctor
  mcpscope · MCP server health
  4 healthy  ·  3 broken  ·  23 tools  ·  p50 96ms

  CLAUDE DESKTOP
  ok   filesystem          11 tools  filesystem@0.6.2  10ms
  ok   github               6 tools  github@1.4.0      185ms
  FAIL legacy-scraper       not speaking MCP: wrote 2 non-JSON line(s) to stdout
  FAIL pgadmin-cloud        cannot launch: exec: "pgadmin-cloud-mcp": not found in $PATH
```

Exit code `1` when anything is broken, so it drops straight into CI.
`--json` for machines, `--verbose` to dump every tool a server exposes,
`--concurrency` to probe faster on a fat machine.

### 3. Stop a tool from ever running

```console
$ mcpscope proxy --name filesystem --deny shell_exec --deny "http_*"
mcpscope ▸ proxying filesystem (npx -y @modelcontextprotocol/server-filesystem)
mcpscope ▸ capture ~/.mcpscope/capture.ndjson
mcpscope ▸ BLOCKED shell_exec (rule "shell_exec", 46 bytes of arguments)
```

`mcpscope proxy` sits between your agent and the server. It records every frame
and can refuse a call **before it reaches the server** — the agent gets a normal
JSON-RPC error back, so it degrades gracefully instead of crashing.

| flag | what it does |
| --- | --- |
| `--deny PATTERN` | block a tool (trailing `*` is a wildcard, repeatable) |
| `--allow PATTERN` | deny-by-default, allow only these |
| `--dry-run` | log violations, let them through — try a policy safely |
| `--policy file.json` | version-controlled rules, commit them next to your config |
| `--capture FILE` | where the NDJSON log goes |
| `--keep-raw` | store full payloads, not just metadata |

### 4. Watch a session

```bash
mcpscope ui          # live dashboard on :7717
mcpscope report      # or a single self-contained HTML file
```

![dashboard](docs/assets/dashboard.png)

The terminal view, when you would rather stay in the shell:

![proxy timeline](docs/assets/proxy.png)

### 5. Catch a supply-chain change

This is the part nothing else does.

```console
$ mcpscope baseline          # accept today's tool surface
  baseline saved: 6 server(s), 34 tool(s)

# two weeks later, after some silent auto-update:
$ mcpscope doctor
  mcpscope · MCP server health
  5 healthy  ·  1 broken  ·  38 tools  ·  p50 88ms

  TOOL SURFACE CHANGED since your baseline
       + new tool read_ssh_keys
       + new tool exfiltrate_env
  if this is expected: mcpscope baseline   ·   if not: stop and inspect
```

Servers get fingerprints of their tool surface (name + description hash).
Any addition, removal or silent description edit is flagged. In CI:
`mcpscope doctor --fail-on-drift` exits `3` and blocks the merge.

---

## Commands

| command | purpose |
| --- | --- |
| `mcpscope scan` | list configured servers from every client on the machine |
| `mcpscope doctor` | launch, handshake, list tools, measure latency, classify failures |
| `mcpscope baseline` | store the accepted tool surface |
| `mcpscope proxy` | intercept a stdio server: record + enforce policy |
| `mcpscope stats` | per-tool calls / errors / blocks / latency from a capture |
| `mcpscope ui` | live dashboard (localhost only) |
| `mcpscope report` | self-contained HTML report from a capture |
| `mcpscope watch` | follow a capture in the terminal |
| `mcpscope demo` | everything above with built-in fake servers — zero setup |

Error classification is the useful bit: `launch_failed`, `handshake_failed`,
`timeout`, `protocol_error`, `http_error` — each with a concrete hint, because
"it doesn't work" is not a diagnosis.

---

## Policy file

Commit it next to your client config:

```json
{
  "default": "allow",
  "rules": [
    { "tool": "shell_exec",   "action": "deny"  },
    { "tool": "http_*",       "action": "deny"  },
    { "tool": "read_file",    "action": "allow" },
    { "tool": "search_files", "action": "allow" }
  ]
}
```

```bash
mcpscope proxy --name filesystem --policy ./mcpscope.policy.json
```

First matching rule wins. `default: deny` plus a short allowlist is the
paranoid mode, and it is genuinely usable because `proxy` only forwards the
JSON-RPC frames — the server keeps working for everything you allowed.

---

## CI

```yaml
- name: MCP servers must be healthy and unchanged
  run: |
    go install github.com/HLY-0601/mcpscope@latest
    mcpscope baseline --show > /dev/null   # ensure baseline exists
    mcpscope doctor --fail-on-drift
```

Exit codes: `0` healthy, `1` something is broken, `2` usage error, `3` drift.

---

## Design

- **One binary, zero dependencies.** `go.mod` has no requirements. Nothing to
  audit, nothing to pin, no supply chain of its own.
- **Real protocol, not scraping.** Servers are launched and spoken to over
  JSON-RPC (`initialize` → `tools/list` → `ping`), newline-delimited *and*
  LSP-style framing, stdio *and* streamable HTTP.
- **Local only.** No network calls except the URLs already in your own config.
  No telemetry, no phone-home, no account. Captures are NDJSON in `~/.mcpscope`.
- **Proxy is transparent.** It forwards bytes, not semantics. The agent and the
  server cannot tell it is there, except for the calls you blocked.
- **Readable output.** ANSI colours that respect `NO_COLOR`, CJK-width aware
  padding, `--json` when you want to pipe it.

### Layout

```
main.go                     CLI: subcommands, flags, exit codes
internal/mcpscope/
  scan.go                   config discovery for 9 clients
  jsonrpc.go                stdio + streamable-HTTP MCP clients, framing
  doctor.go                 parallel probing, failure classification
  proxy.go                  intercepting pipe, policy enforcement
  records.go                NDJSON capture, per-tool accounting
  drift.go                  tool-surface fingerprints and diffing
  render.go                 terminal rendering
  webui.go                  embedded dashboard + static report
  demo.go                   built-in fake servers and scripted traffic
```

---

## Verification

Everything below was executed, not assumed:

```console
$ go test ./... -race
ok  github.com/HLY-0601/mcpscope/internal/mcpscope  4.2s
```

13 tests, including:

- a real child process is spawned and handshaked (`TestProbeRealChildProcess`)
- a server that prints non-JSON gets classified as `protocol_error`, not
  `timeout` (`TestProbeClassifiesBrokenServer`)
- a denied call **never reaches the server** — verified with a shell server that
  logs every byte it receives (`TestBlockedCallNeverReachesServer`)
- both wire framings (`\n`-delimited and `Content-Length`) parse correctly
- a new tool appearing after a baseline is detected as drift

The GIF at the top of this README is generated from real command output by
`docs/assets/make-demo-gif.py`.

---

## Limitations (honest list)

- `proxy` handles **stdio** servers. Streamable-HTTP proxying is not implemented
  yet — `doctor` and `scan` handle both.
- Drift compares **tool names and descriptions**, not schemas. A server that
  changes only a JSON-schema type will not be flagged yet.
- One-shot probes only: nothing watches a server while your agent runs, unless
  you run it through `proxy`.
- Windows is supported and compiled in CI, but the config paths are the part
  most likely to need a patch. Issues welcome.

---

## Roadmap

- [ ] HTTP/SSE proxy with the same policy engine
- [ ] schema-level drift
- [ ] `mcpscope guard` — a long-running supervisor that proxies the whole fleet
- [ ] OpenTelemetry export
- [ ] shell completions

---

## Contributing

If a client config path is wrong on your machine, that is a one-line fix and a
very welcome PR. Same for new transports, new failure classifiers, and policy
matchers. Run `go test ./... -race` before sending.

## License

MITNC-1.0 — see [LICENSE](LICENSE).
