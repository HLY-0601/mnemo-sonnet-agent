package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/HLY-0601/mcpscope/internal/mcpscope"
)

const version = "1.0.0"

func main() {
	if len(os.Args) < 2 {
		printHelp()
		return
	}
	cmd := os.Args[1]
	args := os.Args[2:]
	switch cmd {
	case "scan":
		cmdScan(args)
	case "doctor", "check":
		cmdDoctor(args)
	case "proxy":
		cmdProxy(args)
	case "baseline":
		cmdBaseline(args)
	case "stats":
		cmdStats(args)
	case "ui":
		cmdUI(args)
	case "report":
		cmdReport(args)
	case "demo":
		cmdDemo(args)
	case "watch":
		cmdWatch(args)
	case "__fake":
		if len(args) == 0 {
			fmt.Fprintln(os.Stderr, "internal: missing flavor")
			os.Exit(2)
		}
		os.Exit(mcpscope.RunFakeServer(args[0]))
	case "version", "--version", "-v":
		fmt.Printf("mcpscope %s\n", version)
	case "help", "--help", "-h":
		printHelp()
	default:
		fmt.Fprintf(os.Stderr, "unknown command %q\n\n", cmd)
		printHelp()
		os.Exit(2)
	}
}

func printHelp() {
	fmt.Print(`mcpscope ` + version + ` — see every MCP server your AI clients are running

USAGE
  mcpscope <command> [flags]

COMMANDS
  scan        list every MCP server configured on this machine
  doctor      launch each server, handshake, and report what works
  proxy       sit between an agent and a server: record and police calls
  baseline    accept the current tool surface; later runs flag any change
  stats       per-tool usage from a capture file
  ui          live dashboard in your browser
  report      write a self-contained HTML report from a capture
  watch       follow a capture file in the terminal
  demo        try everything with built-in fake servers (no setup)

EXAMPLES
  mcpscope scan
  mcpscope doctor --verbose
  mcpscope doctor --json > health.json
  mcpscope baseline            # accept today's tools
  mcpscope doctor              # warns when a server starts advertising new tools
  mcpscope proxy --name filesystem --deny shell_exec --deny "http_*"
  mcpscope proxy --policy mcpscope.policy.json
  mcpscope ui
  mcpscope demo

EXIT CODES
  0  everything healthy / the proxied process exited cleanly
  1  at least one server failed to start or handshake
  2  usage error

FLAGS
  doctor:
    --json             machine-readable output
    --timeout 20s      per-server timeout
    --concurrency 6    servers probed at once
    --verbose          print the tools each server exposes
    --client NAME      only servers from one client (cursor, vscode, …)
    --no-drift         skip the comparison against your accepted baseline
    --fail-on-drift    exit 3 when the tool surface changed (use in CI)

  proxy:
    --name NAME        proxy a configured server by name
    -- <cmd> [args…]   proxy an arbitrary command instead
    --policy FILE      JSON policy file
    --deny PATTERN     deny a tool (repeatable, trailing * is a wildcard)
    --allow PATTERN    deny everything except these (repeatable)
    --dry-run          report violations but let them through
    --capture FILE     where to write NDJSON events
    --keep-raw         store full JSON payloads in the capture
    --quiet            no banner, no per-block notices
`)
}

func cmdScan(args []string) {
	fs := flag.NewFlagSet("scan", flag.ExitOnError)
	asJSON := fs.Bool("json", false, "machine-readable output")
	_ = fs.Parse(args)

	servers, scanned, _ := mcpscope.Scan()
	if *asJSON {
		out := map[string]any{"servers": servers, "configsScanned": scanned}
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		_ = enc.Encode(out)
		return
	}
	fmt.Printf("  scanned %d config file(s)\n\n", len(scanned))
	if len(servers) == 0 {
		fmt.Println("  no MCP servers found.")
		fmt.Println("  looked in Claude Desktop, Claude Code, Cursor, VS Code, Windsurf,")
		fmt.Println("  Cline, Continue, Zed and ./.mcp.json")
		return
	}
	byClient := map[string][]mcpscope.Server{}
	var order []string
	for _, s := range servers {
		if _, ok := byClient[s.Client]; !ok {
			order = append(order, s.Client)
		}
		byClient[s.Client] = append(byClient[s.Client], s)
	}
	for _, c := range order {
		fmt.Printf("  %s\n", c)
		for _, s := range byClient[c] {
			state := ""
			if s.Disabled {
				state = " (disabled)"
			}
			fmt.Printf("    %-24s %-6s %s%s\n", s.Name, s.Transport, s.Display(), state)
		}
		fmt.Println()
	}
	fmt.Printf("  %d server(s). next: mcpscope doctor\n", len(servers))
}

func cmdDoctor(args []string) {
	fs := flag.NewFlagSet("doctor", flag.ExitOnError)
	asJSON := fs.Bool("json", false, "machine-readable output")
	timeout := fs.Duration("timeout", 20*time.Second, "per-server timeout")
	conc := fs.Int("concurrency", 6, "servers probed at once")
	verbose := fs.Bool("verbose", false, "print tools per server")
	client := fs.String("client", "", "only this client")
	includeDisabled := fs.Bool("include-disabled", false, "probe disabled servers too")
	tools := fs.Bool("tools", true, "list tools")
	noDrift := fs.Bool("no-drift", false, "skip baseline comparison")
	failOnDrift := fs.Bool("fail-on-drift", false, "exit 3 when the tool surface changed")
	_ = fs.Parse(args)

	all, _, _ := mcpscope.Scan()
	var servers []mcpscope.Server
	for _, s := range all {
		if *client != "" && !strings.EqualFold(s.Client, *client) {
			continue
		}
		servers = append(servers, s)
	}
	if len(servers) == 0 {
		if *asJSON {
			_ = json.NewEncoder(os.Stdout).Encode([]mcpscope.ProbeResult{})
		} else {
			fmt.Println("  no MCP servers configured on this machine.")
			fmt.Println("  run `mcpscope demo` to see what the report looks like.")
		}
		return
	}

	opt := mcpscope.DefaultDoctorOptions()
	opt.Timeout = *timeout
	opt.Concurrency = *conc
	opt.SkipDisabled = !*includeDisabled
	opt.IncludeTools = *tools

	results := mcpscope.Doctor(context.Background(), servers, opt)

	var drifts []mcpscope.Drift
	if !*noDrift {
		if base, err := mcpscope.LoadBaseline(""); err == nil {
			drifts = mcpscope.Diff(base, results)
		}
	}

	if *asJSON {
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		_ = enc.Encode(map[string]any{
			"summary": mcpscope.Summarize(results),
			"results": results,
			"drift":   drifts,
		})
	} else {
		mcpscope.PrintDoctorView(mcpscope.DoctorView{
			Results:  results,
			Verbose:  *verbose,
			Drifts:   drifts,
			ShowExit: true,
		})
	}
	if *failOnDrift && mcpscope.AnyDrift(drifts) {
		os.Exit(3)
	}
	os.Exit(mcpscope.ExitCode(results))
}

func cmdProxy(args []string) {
	fs := flag.NewFlagSet("proxy", flag.ExitOnError)
	name := fs.String("name", "", "configured server to proxy")
	policyPath := fs.String("policy", "", "policy JSON file")
	capture := fs.String("capture", "", "capture file")
	keepRaw := fs.Bool("keep-raw", false, "store full payloads")
	quiet := fs.Bool("quiet", false, "no banner")
	dryRun := fs.Bool("dry-run", false, "record violations without blocking")
	var deny multiFlag
	var allow multiFlag
	fs.Var(&deny, "deny", "deny tool pattern (repeatable)")
	fs.Var(&allow, "allow", "allow tool pattern (repeatable)")

	// Everything after "--" is the wrapped command.
	var rest []string
	for i, a := range args {
		if a == "--" {
			rest = args[i+1:]
			args = args[:i]
			break
		}
	}
	_ = fs.Parse(args)

	policy, err := mcpscope.LoadPolicy(*policyPath)
	if err != nil {
		fmt.Fprintln(os.Stderr, "mcpscope:", err)
		os.Exit(2)
	}
	if len(allow) > 0 {
		policy.Default = "deny"
		rules := []mcpscope.PolicyRule{}
		for _, a := range allow {
			rules = append(rules, mcpscope.PolicyRule{Tool: a, Action: "allow"})
		}
		policy.Rules = append(rules, policy.Rules...)
	}
	for _, d := range deny {
		policy.Rules = append(policy.Rules, mcpscope.PolicyRule{Tool: d, Action: "deny"})
	}
	policy.DryRun = *dryRun

	var srv mcpscope.Server
	switch {
	case *name != "":
		all, _, _ := mcpscope.Scan()
		found := false
		for _, s := range all {
			if strings.EqualFold(s.Name, *name) {
				srv = s
				found = true
				break
			}
		}
		if !found {
			fmt.Fprintf(os.Stderr, "mcpscope: no configured server named %q\n", *name)
			os.Exit(2)
		}
	case len(rest) > 0:
		srv = mcpscope.Server{
			Name:      "wrapped",
			Client:    "cli",
			Transport: mcpscope.TransportStdio,
			Command:   rest[0],
			Args:      rest[1:],
		}
	default:
		fmt.Fprintln(os.Stderr, "mcpscope: proxy needs --name <server> or -- <command>")
		os.Exit(2)
	}
	if srv.Transport != mcpscope.TransportStdio {
		fmt.Fprintln(os.Stderr, "mcpscope: only stdio servers can be proxied today")
		os.Exit(2)
	}

	err = mcpscope.RunProxy(context.Background(), mcpscope.ProxyOptions{
		Server:      srv,
		Policy:      policy,
		CapturePath: *capture,
		KeepRaw:     *keepRaw,
		Quiet:       *quiet,
	})
	if err != nil {
		if ee, ok := err.(interface{ ExitCode() int }); ok {
			os.Exit(ee.ExitCode())
		}
		os.Exit(0)
	}
}

func cmdBaseline(args []string) {
	fs := flag.NewFlagSet("baseline", flag.ExitOnError)
	path := fs.String("file", "", "baseline file (default ~/.mcpscope/baseline.json)")
	show := fs.Bool("show", false, "print the current baseline and exit")
	_ = fs.Parse(args)

	if *show {
		base, err := mcpscope.LoadBaseline(*path)
		if err != nil {
			fmt.Fprintln(os.Stderr, "mcpscope: no baseline yet")
			os.Exit(1)
		}
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		_ = enc.Encode(base)
		return
	}

	servers, _, _ := mcpscope.Scan()
	opt := mcpscope.DefaultDoctorOptions()
	results := mcpscope.Doctor(context.Background(), servers, opt)
	base := mcpscope.BuildBaseline(results)
	if err := mcpscope.SaveBaseline(*path, base); err != nil {
		fmt.Fprintln(os.Stderr, "mcpscope:", err)
		os.Exit(2)
	}
	total := 0
	for _, s := range base.Servers {
		total += len(s.Tools)
	}
	fmt.Printf("  baseline saved: %d server(s), %d tool(s)\n", len(base.Servers), total)
	for _, s := range base.Servers {
		fmt.Printf("    %-28s %-19s %d tools\n", s.Client+"/"+s.Server, s.Fingerprint, len(s.Tools))
	}
	fmt.Println("  from now on `mcpscope doctor` flags any server that starts advertising new tools")
}

func cmdStats(args []string) {
	fs := flag.NewFlagSet("stats", flag.ExitOnError)
	path := ""
	if len(args) > 0 && !strings.HasPrefix(args[0], "-") {
		path = args[0]
		args = args[1:]
	}
	_ = fs.Parse(args)
	if path == "" {
		path = mcpscope.DefaultCapturePath()
	}
	events, err := mcpscope.ReadEvents(path, 0)
	if err != nil {
		fmt.Fprintf(os.Stderr, "mcpscope: cannot read capture: %v\n", err)
		os.Exit(2)
	}
	mcpscope.PrintStats(mcpscope.TailStats(events), path)
}

func cmdUI(args []string) {
	fs := flag.NewFlagSet("ui", flag.ExitOnError)
	path := fs.String("capture", "", "capture file to follow")
	port := fs.Int("port", 7717, "local port")
	noOpen := fs.Bool("no-open", false, "do not open a browser")
	_ = fs.Parse(args)
	p := *path
	if p == "" {
		p = mcpscope.DefaultCapturePath()
	}
	_ = os.MkdirAll(filepath.Dir(p), 0o755)
	f, err := os.OpenFile(p, os.O_CREATE|os.O_APPEND, 0o644)
	if err == nil {
		f.Close()
	}
	if err := mcpscope.ServeUI(p, *port, !*noOpen); err != nil {
		fmt.Fprintln(os.Stderr, "mcpscope:", err)
		os.Exit(1)
	}
}

func cmdReport(args []string) {
	fs := flag.NewFlagSet("report", flag.ExitOnError)
	path := fs.String("capture", "", "capture file")
	out := fs.String("out", "mcpscope-report.html", "output html")
	title := fs.String("title", "MCP session", "report title")
	limit := fs.Int("limit", 2000, "max events")
	_ = fs.Parse(args)
	p := *path
	if p == "" {
		p = mcpscope.DefaultCapturePath()
	}
	written, err := mcpscope.WriteReport(*out, p, *title, *limit)
	if err != nil {
		fmt.Fprintln(os.Stderr, "mcpscope:", err)
		os.Exit(2)
	}
	fmt.Printf("  report written: %s\n", written)
	fmt.Println("  open it in any browser — it is self-contained, no server needed")
}

func cmdWatch(args []string) {
	fs := flag.NewFlagSet("watch", flag.ExitOnError)
	path := ""
	if len(args) > 0 && !strings.HasPrefix(args[0], "-") {
		path = args[0]
		args = args[1:]
	}
	_ = fs.Parse(args)
	if path == "" {
		path = mcpscope.DefaultCapturePath()
	}
	seen := 0
	fmt.Printf("  watching %s  (ctrl-c to stop)\n\n", path)
	for {
		events, err := mcpscope.ReadEvents(path, 0)
		if err != nil {
			time.Sleep(400 * time.Millisecond)
			continue
		}
		if len(events) > seen {
			for _, ev := range events[seen:] {
				fmt.Println("  " + mcpscope.FmtEventLine(ev))
			}
			seen = len(events)
		}
		time.Sleep(350 * time.Millisecond)
	}
}

func cmdDemo(args []string) {
	fs := flag.NewFlagSet("demo", flag.ExitOnError)
	noReport := fs.Bool("no-report", false, "skip report generation")
	_ = fs.Parse(args)

	fmt.Println()
	fmt.Println("  mcpscope · demo mode — built-in fake servers, nothing to configure")
	fmt.Println()

	servers := mcpscope.DemoServers()
	opt := mcpscope.DefaultDoctorOptions()
	opt.Timeout = 6 * time.Second
	results := mcpscope.Doctor(context.Background(), servers, opt)
	mcpscope.PrintDoctorView(mcpscope.DoctorView{
		Results:  results,
		Verbose:  true,
		MaxTools: 4,
		ShowExit: false,
	})

	fmt.Println("  " + strings.Repeat("─", 62))
	fmt.Println("  now proxying one server and letting a scripted agent call tools")
	fmt.Println()

	capture := filepath.Join(os.TempDir(), "mcpscope-demo-capture.ndjson")
	path, err := mcpscope.RunDemoTraffic(capture, mcpscope.DemoPolicy())
	if err != nil {
		fmt.Fprintln(os.Stderr, "  demo traffic:", err)
	}
	events, _ := mcpscope.ReadEvents(path, 0)
	for _, ev := range events {
		fmt.Println("  " + mcpscope.FmtEventLine(ev))
	}
	fmt.Println()
	mcpscope.PrintStats(mcpscope.TailStats(events), path)

	if !*noReport {
		out := filepath.Join(os.TempDir(), "mcpscope-demo-report.html")
		if written, err := mcpscope.WriteReport(out, path, "demo session", 500); err == nil {
			fmt.Println()
			fmt.Printf("  report: %s\n", written)
			fmt.Println("  or run `mcpscope ui` for the live dashboard")
		}
	}
	fmt.Println()
	fmt.Println("  that is the whole tool. next: mcpscope scan · mcpscope doctor")
	fmt.Println()
}

// multiFlag collects repeated string flags.
type multiFlag []string

func (m *multiFlag) String() string { return strings.Join(*m, ",") }
func (m *multiFlag) Set(v string) error {
	*m = append(*m, v)
	return nil
}
