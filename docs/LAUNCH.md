# Launch playbook

GitHub Trending is a 24-hour velocity contest, not a quality contest. Quality
gets you into the race; the first day decides it. This file is the checklist.

## Before you publish (1 hour)

- [ ] Rename the module if you are not `mcpscope`: `go.mod` line 1, and the
      `REPO=` value in `install.sh`. Nothing else references the path.
- [ ] `git init && git add -A && git commit -m "mcpscope 1.0.0"`
- [ ] `git tag v1.0.0 && git push --tags` — the release workflow builds
      linux/darwin/windows × amd64/arm64 on the tag.
- [ ] Confirm the release assets exist, then fix the two links in `README.md`
      that point at the GitHub release (install section, badges are generic).
- [ ] Repo settings → **topics**: `mcp`, `model-context-protocol`, `ai`,
      `llm`, `cli`, `developer-tools`, `observability`, `security`, `golang`.
      Topics are how GitHub search and trending discovery find you.
- [ ] Repo description (this is what people read in the feed):

  > Inspect, monitor and police every MCP server your AI clients are running — one command, zero dependencies.

- [ ] Pin the GIF in the repo's social preview image (settings → social preview).
- [ ] Enable Issues with two templates: "wrong config path" and "new client".

## Timing

- Publish **Tue–Thu, 06:00–08:00 US Pacific**. That is 14:00–16:00 UTC, which is
  simultaneously morning in the US and evening in Europe — the two time zones
  that carry GitHub stars.
- Avoid Friday and Monday. Avoid US holidays.
- Do not publish and go to sleep. Trending is recalculated hourly for the first
  day; a dead first 6 hours usually means you miss the board.

## Hour 0–2: seed it

- [ ] Post to **Hacker News** as `Show HN: Mcpscope – see what your MCP servers are doing`.
      Link the repo, then stay in the thread. Answer every technical comment with
      a concrete detail (this is what converts lurkers into stars).
- [ ] r/mcp, r/ClaudeAI, r/LocalLLaMA — one post each, different framing, no
      cross-posting the same title.
- [ ] X/Twitter thread: pain → one command → GIF → what it caught. Tag nobody;
      let quote-tweets do the distribution.
- [ ] Discord servers that matter for MCP: the official MCP community, Cursor
      forum, Claude Developers. Share in `#showcase`, not in `#general`.

## Hour 2–12: the compounding moves

- [ ] Open a PR adding yourself to every relevant awesome-list:
      `awesome-mcp-servers`, `awesome-ai-tools`, `awesome-cli-apps`,
      `awesome-developer-tools`. One-line PR, no fluff.
- [ ] Write the "what I found" post: run `mcpscope doctor` on your own machine
      and publish the anonymized output. Real numbers travel further than
      marketing copy.
- [ ] Reply to every issue within an hour. A fast first-response is the single
      strongest signal for a repo people are deciding whether to trust.
- [ ] If someone reports a bug, fix it and ship a patch release **the same day**.
      The changelog is part of the marketing.

## What not to do

- Do not buy stars. GitHub purges them and the ranking penalty is permanent.
- Do not post the same text in five subreddits; it reads as spam and gets removed.
- Do not argue with criticism publicly. Fix it, reply once, move on.
- Do not add a "please star" banner. It measurably lowers the star rate.

## After the spike

Trending is a spike; retention is a slope. The repos that stay relevant do two
things: they close issues fast, and they ship a real roadmap item every couple
of weeks. The roadmap in `README.md` is deliberately small — pick one item,
ship it, and post the diff. That is the second wave.

## Honest expectation setting

A repo with no audience typically gets 20–80 stars from a good Show HN, and
200–600 if it hits the front page. Trending requires roughly 100–300 stars in
24 hours depending on the day. The variable you control is not the code — it is
how many people see the first hour.
