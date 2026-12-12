package mcpscope

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"sync"
	"time"
)

// DoctorOptions tunes a probe run.
type DoctorOptions struct {
	Timeout      time.Duration
	Concurrency  int
	SkipDisabled bool
	IncludeTools bool
}

// DefaultDoctorOptions is what the CLI uses unless overridden.
func DefaultDoctorOptions() DoctorOptions {
	return DoctorOptions{
		Timeout:      20 * time.Second,
		Concurrency:  6,
		SkipDisabled: true,
		IncludeTools: true,
	}
}

// Doctor probes many servers in parallel.
func Doctor(ctx context.Context, servers []Server, opt DoctorOptions) []ProbeResult {
	if opt.Concurrency <= 0 {
		opt.Concurrency = 4
	}
	if opt.Timeout <= 0 {
		opt.Timeout = 20 * time.Second
	}

	results := make([]ProbeResult, len(servers))
	var wg sync.WaitGroup
	sem := make(chan struct{}, opt.Concurrency)
	for i, s := range servers {
		wg.Add(1)
		go func(i int, s Server) {
			defer wg.Done()
			sem <- struct{}{}
			defer func() { <-sem }()
			results[i] = Probe(ctx, s, opt)
		}(i, s)
	}
	wg.Wait()
	return results
}

// Probe talks to a single server and reports what it found.
func Probe(parent context.Context, s Server, opt DoctorOptions) ProbeResult {
	res := ProbeResult{Server: s}
	if opt.SkipDisabled && s.Disabled {
		res.ErrorKind = ErrDisabled
		res.Error = "disabled in config"
		return res
	}
	if s.Transport == "" {
		res.ErrorKind = ErrNoTransport
		res.Error = "neither command nor url is set"
		return res
	}

	ctx, cancel := context.WithTimeout(parent, opt.Timeout)
	defer cancel()

	start := time.Now()
	caller, err := Connect(ctx, s)
	if err != nil {
		res.TotalMs = time.Since(start).Milliseconds()
		res.ErrorKind = classifyErr(err, s)
		res.Error = err.Error()
		return res
	}
	defer caller.Close()
	res.StartMs = time.Since(start).Milliseconds()

	initStart := time.Now()
	initParams := map[string]any{
		"protocolVersion": ProtocolVersion,
		"capabilities":    map[string]any{},
		"clientInfo": map[string]any{
			"name":    "mcpscope",
			"version": "1.0.0",
		},
	}
	raw, err := caller.Call(ctx, "initialize", initParams)
	res.HandshakeMs = time.Since(initStart).Milliseconds()
	if err != nil {
		res.TotalMs = time.Since(start).Milliseconds()
		res.ErrorKind = classifyErr(err, s)
		res.Error = "initialize: " + err.Error()
		res.Stderr = stderrOf(caller)
		if sc, ok := caller.(*stdioConn); ok {
			if n := sc.WaitDrain(400 * time.Millisecond); n > 0 {
				res.ErrorKind = ErrProtocol
				res.Error = fmt.Sprintf("wrote %d non-JSON line(s) to stdout instead of answering initialize", n)
			}
		}
		return res
	}
	var initRes struct {
		ProtocolVersion string         `json:"protocolVersion"`
		Capabilities    map[string]any `json:"capabilities"`
		ServerInfo      struct {
			Name    string `json:"name"`
			Version string `json:"version"`
		} `json:"serverInfo"`
	}
	if err := json.Unmarshal(raw, &initRes); err == nil {
		res.ProtocolVersion = initRes.ProtocolVersion
		res.ServerName = initRes.ServerInfo.Name
		res.ServerVersion = initRes.ServerInfo.Version
		if initRes.Capabilities != nil {
			_, res.Capabilities.Tools = initRes.Capabilities["tools"]
			_, res.Capabilities.Resources = initRes.Capabilities["resources"]
			_, res.Capabilities.Prompts = initRes.Capabilities["prompts"]
			_, res.Capabilities.Logging = initRes.Capabilities["logging"]
		}
	}

	_ = caller.Notify(ctx, "notifications/initialized", nil)

	// ping measures round-trip on a warm connection
	pingStart := time.Now()
	if _, err := caller.Call(ctx, "ping", nil); err == nil {
		res.PingMs = time.Since(pingStart).Milliseconds()
	}

	if opt.IncludeTools {
		if tools, err := listTools(ctx, caller); err == nil {
			res.Tools = tools
			res.ToolCount = len(tools)
		}
		if n, err := listCount(ctx, caller, "resources/list", "resources"); err == nil {
			res.ResourceCount = n
		}
		if n, err := listCount(ctx, caller, "prompts/list", "prompts"); err == nil {
			res.PromptCount = n
		}
	}

	res.TotalMs = time.Since(start).Milliseconds()
	res.OK = true
	res.Stderr = stderrOf(caller)
	return res
}

func stderrOf(c Caller) string {
	if sc, ok := c.(*stdioConn); ok {
		return sc.stderr.String()
	}
	return ""
}

func listTools(ctx context.Context, c Caller) ([]Tool, error) {
	raw, err := c.Call(ctx, "tools/list", map[string]any{})
	if err != nil {
		return nil, err
	}
	var out struct {
		Tools []struct {
			Name        string `json:"name"`
			Description string `json:"description"`
		} `json:"tools"`
	}
	if err := json.Unmarshal(raw, &out); err != nil {
		return nil, err
	}
	tools := make([]Tool, 0, len(out.Tools))
	for _, t := range out.Tools {
		tools = append(tools, Tool{Name: t.Name, Description: strings.TrimSpace(t.Description)})
	}
	return tools, nil
}

func listCount(ctx context.Context, c Caller, method, field string) (int, error) {
	raw, err := c.Call(ctx, method, map[string]any{})
	if err != nil {
		return 0, err
	}
	var m map[string]json.RawMessage
	if err := json.Unmarshal(raw, &m); err != nil {
		return 0, err
	}
	var arr []json.RawMessage
	if err := json.Unmarshal(m[field], &arr); err != nil {
		return 0, err
	}
	return len(arr), nil
}

func classifyErr(err error, s Server) string {
	if err == nil {
		return ""
	}
	msg := strings.ToLower(err.Error())
	switch {
	case strings.Contains(msg, "context deadline exceeded") || strings.Contains(msg, "timeout"):
		return ErrTimeout
	case strings.Contains(msg, "executable file not found") || strings.Contains(msg, "no such file") || strings.Contains(msg, "cannot find"):
		return ErrLaunch
	case strings.Contains(msg, "permission denied"):
		return ErrLaunch
	case strings.Contains(msg, "http ") && (strings.Contains(msg, "40") || strings.Contains(msg, "50")):
		return ErrHTTP
	case strings.Contains(msg, "unexpected end of json") || strings.Contains(msg, "invalid character") || strings.Contains(msg, "no response frame"):
		return ErrProtocol
	default:
		if s.Transport == TransportStdio {
			return ErrHandshake
		}
		return ErrHTTP
	}
}

// Summary aggregates a result set for the report header.
type Summary struct {
	Total         int    `json:"total"`
	Healthy       int    `json:"healthy"`
	Broken        int    `json:"broken"`
	Tools         int    `json:"tools"`
	ToolsOnBroken int    `json:"toolsOnBroken"`
	P50Ms         int64  `json:"p50Ms"`
	SlowestMs     int64  `json:"slowestMs"`
	Slowest       string `json:"slowest"`
}

// Summarize condenses probe results.
func Summarize(results []ProbeResult) Summary {
	var s Summary
	s.Total = len(results)
	var lat []int64
	for _, r := range results {
		if r.OK {
			s.Healthy++
			s.Tools += r.ToolCount
			lat = append(lat, r.TotalMs)
			if r.TotalMs > s.SlowestMs {
				s.SlowestMs = r.TotalMs
				s.Slowest = r.Server.Name
			}
		} else if r.ErrorKind == ErrDisabled {
			// not counted as broken
		} else {
			s.Broken++
		}
	}
	if len(lat) > 0 {
		// insertion sort; lists here are tiny
		for i := 1; i < len(lat); i++ {
			for j := i; j > 0 && lat[j] < lat[j-1]; j-- {
				lat[j], lat[j-1] = lat[j-1], lat[j]
			}
		}
		s.P50Ms = lat[len(lat)/2]
	}
	return s
}

// ExitCode maps a result set to a CI-friendly exit status.
func ExitCode(results []ProbeResult) int {
	for _, r := range results {
		if !r.OK && r.ErrorKind != ErrDisabled {
			return 1
		}
	}
	return 0
}

// HumanError renders a short, actionable error line.
func HumanError(r ProbeResult) string {
	switch r.ErrorKind {
	case ErrDisabled:
		return "disabled"
	case ErrLaunch:
		return "cannot launch: " + firstLine(r.Error)
	case ErrTimeout:
		return "timed out during handshake"
	case ErrHTTP:
		return "endpoint rejected the request: " + firstLine(r.Error)
	case ErrProtocol:
		return "not speaking MCP: " + firstLine(r.Error)
	case ErrNoTransport:
		return "no command or url configured"
	case ErrHandshake:
		return "handshake failed: " + firstLine(r.Error)
	default:
		if r.Error == "" {
			return "unknown error"
		}
		return firstLine(r.Error)
	}
}

// Hint returns a fix suggestion for common failures.
func Hint(r ProbeResult) string {
	switch r.ErrorKind {
	case ErrLaunch:
		return "check the command path and that the runtime (node/uv/python) is on PATH"
	case ErrTimeout:
		return "server started but never answered initialize — run it by hand and watch stderr"
	case ErrProtocol:
		return "server wrote non-JSON to stdout; this client needs newline-delimited JSON-RPC"
	case ErrHTTP:
		return "verify the URL and any Authorization header"
	default:
		return ""
	}
}

func firstLine(s string) string {
	if i := strings.IndexByte(s, '\n'); i >= 0 {
		s = s[:i]
	}
	s = strings.TrimSpace(s)
	if len(s) > 160 {
		s = s[:160] + "…"
	}
	return s
}

// CountByKind groups failures for the report.
func CountByKind(results []ProbeResult) map[string]int {
	out := map[string]int{}
	for _, r := range results {
		if r.ErrorKind != "" {
			out[r.ErrorKind]++
		}
	}
	return out
}

var _ = fmt.Sprintf
