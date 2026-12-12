package mcpscope

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"os/exec"
	"strings"
	"sync"
	"time"
)

// Policy decides whether a tool call is forwarded or blocked.
type Policy struct {
	Default string       `json:"default"` // allow | deny
	Rules   []PolicyRule `json:"rules"`
	DryRun  bool         `json:"dryRun"`
}

// PolicyRule matches a tool name. A trailing '*' is a prefix match.
type PolicyRule struct {
	Tool   string `json:"tool"`
	Action string `json:"action"` // allow | deny
}

// DefaultPolicy allows everything and records it.
func DefaultPolicy() Policy { return Policy{Default: "allow"} }

// LoadPolicy reads a JSON policy file.
func LoadPolicy(path string) (Policy, error) {
	p := DefaultPolicy()
	if path == "" {
		return p, nil
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return p, err
	}
	if err := json.Unmarshal(data, &p); err != nil {
		return DefaultPolicy(), fmt.Errorf("policy %s: %w", path, err)
	}
	if p.Default == "" {
		p.Default = "allow"
	}
	return p, nil
}

// Allows reports whether a tool may run, with the matching rule for reporting.
func (p Policy) Allows(tool string) (bool, string) {
	for _, r := range p.Rules {
		if matchTool(r.Tool, tool) {
			return strings.EqualFold(r.Action, "allow"), r.Tool
		}
	}
	return !strings.EqualFold(p.Default, "deny"), "default"
}

func matchTool(pattern, tool string) bool {
	if pattern == "" || pattern == "*" {
		return true
	}
	if strings.HasSuffix(pattern, "*") {
		return strings.HasPrefix(tool, strings.TrimSuffix(pattern, "*"))
	}
	return strings.EqualFold(pattern, tool)
}

// ProxyOptions configures a proxy run. In/Out/Err default to the process
// streams; overriding them is what makes the proxy testable end to end.
type ProxyOptions struct {
	Server      Server
	Policy      Policy
	CapturePath string
	KeepRaw     bool
	Quiet       bool
	In          io.Reader
	Out         io.Writer
	Err         io.Writer
}

// Proxy runs a server behind an intercepting pipe.
type Proxy struct {
	opts    ProxyOptions
	child   *exec.Cmd
	stdin   *bufio.Writer
	rec     *Recorder
	mu      sync.Mutex        // guards pending/tools maps
	stdinMu sync.Mutex        // guards writes to the child
	outMu   sync.Mutex        // guards writes to the agent
	pending map[string]int64  // id -> start ms
	tools   map[string]string // id -> tool name
	stop    chan struct{}
	once    sync.Once
}

// RunProxy blocks until the child exits or stdin closes.
func RunProxy(ctx context.Context, opts ProxyOptions) error {
	p := &Proxy{
		opts:    opts,
		pending: map[string]int64{},
		tools:   map[string]string{},
		stop:    make(chan struct{}),
	}
	return p.run(ctx)
}

func (p *Proxy) run(ctx context.Context) error {
	s := p.opts.Server
	if s.Command == "" {
		return fmt.Errorf("proxy needs a stdio server with a command")
	}

	if p.opts.In == nil {
		p.opts.In = os.Stdin
	}
	if p.opts.Out == nil {
		p.opts.Out = os.Stdout
	}
	if p.opts.Err == nil {
		p.opts.Err = os.Stderr
	}

	rec, err := NewRecorder(p.opts.CapturePath, p.opts.KeepRaw)
	if err != nil {
		return err
	}
	p.rec = rec
	defer rec.Close()

	cmd := exec.Command(s.Command, s.Args...)
	cmd.Env = append(os.Environ(), mapToEnvList(s.Env)...)
	childIn, err := cmd.StdinPipe()
	if err != nil {
		return err
	}
	childOut, err := cmd.StdoutPipe()
	if err != nil {
		return err
	}
	cmd.Stderr = p.opts.Err // server logs stay visible to the human
	if err := cmd.Start(); err != nil {
		return fmt.Errorf("cannot start %q: %w", s.Command, err)
	}
	p.child = cmd
	p.stdin = bufio.NewWriterSize(childIn, 64<<10)

	if !p.opts.Quiet {
		fmt.Fprintf(p.opts.Err, "mcpscope ▸ proxying %s (%s)\n", s.Name, s.Display())
		fmt.Fprintf(p.opts.Err, "mcpscope ▸ capture %s\n", rec.Path())
		if p.opts.Policy.DryRun {
			fmt.Fprintf(p.opts.Err, "mcpscope ▸ policy dry-run: violations are only reported\n")
		} else if len(p.opts.Policy.Rules) > 0 || strings.EqualFold(p.opts.Policy.Default, "deny") {
			fmt.Fprintf(p.opts.Err, "mcpscope ▸ policy active: %d rule(s), default %s\n",
				len(p.opts.Policy.Rules), p.opts.Policy.Default)
		}
	}

	childDone := make(chan error, 1)
	go func() { childDone <- cmd.Wait() }()

	go p.pumpClientToServer()
	go p.pumpServerToClient(childOut)

	select {
	case err := <-childDone:
		return err
	case <-p.stop:
		_ = cmd.Process.Kill()
		return nil
	}
}

// pumpClientToServer forwards the agent's frames downstream.
func (p *Proxy) pumpClientToServer() {
	sc := bufio.NewScanner(p.opts.In)
	sc.Buffer(make([]byte, 0, 1<<20), 16<<20)
	for sc.Scan() {
		line := append([]byte(nil), sc.Bytes()...)
		if len(strings.TrimSpace(string(line))) == 0 {
			continue
		}
		if blocked := p.inspectClientFrame(line); blocked {
			continue
		}
		p.stdinMu.Lock()
		_, err := p.stdin.Write(append(line, '\n'))
		if err == nil {
			err = p.stdin.Flush()
		}
		p.stdinMu.Unlock()
		if err != nil {
			p.once.Do(func() { close(p.stop) })
			return
		}
	}
	p.once.Do(func() { close(p.stop) })
}

// inspectClientFrame records an outbound frame and may block it.
func (p *Proxy) inspectClientFrame(line []byte) bool {
	var msg rpcMessage
	if err := json.Unmarshal(line, &msg); err != nil {
		// Not JSON-RPC. Forward untouched, but note it once so users can see
		// servers that speak a different framing.
		p.rec.Record(Event{Dir: "c2s", Kind: "meta", Note: "non-JSON frame", Bytes: len(line)})
		return false
	}
	ev := Event{Dir: "c2s", Method: msg.Method, ID: msg.ID, Bytes: len(line), Raw: line}
	if msg.Method == "" {
		ev.Kind = "meta"
		p.rec.Record(ev)
		return false
	}
	ev.Kind = "req"

	if msg.Method == "tools/call" {
		tool, args := ParseToolCall(msg.Params)
		ev.Tool = tool
		allowed, rule := p.opts.Policy.Allows(tool)
		if !allowed || (p.opts.Policy.DryRun && !allowed) {
			// dry-run: allowed stays false only when a deny rule matched
		}
		blocked := !allowed && !p.opts.Policy.DryRun
		if !allowed {
			ev.Note = "policy deny (" + rule + ")"
		}
		if blocked {
			ev.Kind = "blocked"
			ev.Blocked = true
			p.rec.Record(ev)
			p.rec.Observe(ev)
			p.replyBlocked(msg, tool, rule, len(args))
			return true
		}
		p.rec.Record(ev)
		if tool != "" {
			p.mu.Lock()
			p.pending[idKey(msg.ID)] = time.Now().UnixMilli()
			p.tools[idKey(msg.ID)] = tool
			p.mu.Unlock()
			p.rec.Observe(ev)
		}
		return false
	}

	p.rec.Record(ev)
	return false
}

// replyBlocked answers the agent locally so it never reaches the server.
func (p *Proxy) replyBlocked(req rpcMessage, tool, rule string, argLen int) {
	resp := map[string]any{
		"jsonrpc": "2.0",
		"id":      req.ID,
		"error": map[string]any{
			"code":    -32001,
			"message": fmt.Sprintf("blocked by mcpscope: tool %q is denied by policy rule %q", tool, rule),
			"data":    map[string]any{"server": p.opts.Server.Name, "tool": tool, "rule": rule},
		},
	}
	data, _ := json.Marshal(resp)
	p.outMu.Lock()
	_, _ = p.opts.Out.Write(append(data, '\n'))
	p.outMu.Unlock()
	if !p.opts.Quiet {
		fmt.Fprintf(p.opts.Err, "mcpscope ▸ BLOCKED %s (rule %q, %d bytes of arguments)\n", tool, rule, argLen)
	}
}

// pumpServerToClient forwards server frames upstream to the agent.
func (p *Proxy) pumpServerToClient(out io.Reader) {
	reader := bufio.NewReaderSize(out, 1<<20)
	for {
		frame, _, err := readFrame(reader)
		if err != nil {
			return
		}
		trimmed := []byte(strings.TrimSpace(string(frame)))
		if len(trimmed) == 0 {
			continue
		}
		var msg rpcMessage
		if jsonErr := json.Unmarshal(trimmed, &msg); jsonErr != nil {
			p.rec.Record(Event{Dir: "s2c", Kind: "meta", Note: "non-JSON frame", Bytes: len(trimmed)})
		} else if msg.Method == "" {
			ev := Event{Dir: "s2c", Kind: "res", ID: msg.ID, Bytes: len(trimmed), Raw: trimmed}
			key := idKey(msg.ID)
			p.mu.Lock()
			start, ok := p.pending[key]
			tool := p.tools[key]
			delete(p.pending, key)
			delete(p.tools, key)
			p.mu.Unlock()
			ev.Tool = tool
			if ok {
				ev.DurationMs = time.Now().UnixMilli() - start
			}
			if msg.Error != nil {
				ev.IsError = true
				ev.Note = msg.Error.Message
			}
			p.rec.Record(ev)
			if ev.Tool != "" {
				p.rec.Observe(ev)
			}
		} else {
			p.rec.Record(Event{Dir: "s2c", Kind: "notify", Method: msg.Method, ID: msg.ID, Bytes: len(trimmed)})
		}
		p.outMu.Lock()
		_, _ = p.opts.Out.Write(append(trimmed, '\n'))
		p.outMu.Unlock()
	}
}

// RunWrapper is the convenience path for `mcpscope proxy -- <cmd...>`.
func (p *Proxy) Summary() string {
	stats := p.rec.Stats()
	if len(stats) == 0 {
		return "no tool calls observed"
	}
	var b strings.Builder
	b.WriteString("observed tool calls:\n")
	for _, s := range stats {
		line := fmt.Sprintf("  %-32s %3d calls", s.Tool, s.Calls)
		if s.Errors > 0 {
			line += fmt.Sprintf(", %d errors", s.Errors)
		}
		if s.Blocked > 0 {
			line += fmt.Sprintf(", %d blocked", s.Blocked)
		}
		if s.Calls > 0 && s.TotalMs > 0 {
			line += fmt.Sprintf(", avg %dms", s.TotalMs/int64(s.Calls))
		}
		b.WriteString(line + "\n")
	}
	return b.String()
}
