package mcpscope

import (
	"bufio"
	"context"
	"encoding/json"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// TestMain doubles as the fake MCP server process so the tests exercise a real
// child process, real pipes and real JSON-RPC instead of mock objects.
func TestMain(m *testing.M) {
	if os.Getenv("MCPSCOPE_TEST_FAKE") != "" {
		os.Exit(RunFakeServer(os.Getenv("MCPSCOPE_TEST_FLAVOR")))
	}
	os.Exit(m.Run())
}

func fakeServer(flavor string) Server {
	return Server{
		Name:      flavor,
		Client:    "test",
		Transport: TransportStdio,
		Command:   os.Args[0],
		Args:      []string{"-test.run=^$"},
		Env: map[string]string{
			"MCPSCOPE_TEST_FAKE":   "1",
			"MCPSCOPE_TEST_FLAVOR": flavor,
		},
	}
}

func TestPolicyAllows(t *testing.T) {
	p := Policy{
		Default: "allow",
		Rules: []PolicyRule{
			{Tool: "shell_*", Action: "deny"},
			{Tool: "read_file", Action: "allow"},
		},
	}
	cases := []struct {
		tool string
		want bool
	}{
		{"read_file", true},
		{"shell_exec", false},
		{"shell_anything", false},
		{"write_file", true},
	}
	for _, c := range cases {
		if got, _ := p.Allows(c.tool); got != c.want {
			t.Errorf("Allows(%q) = %v, want %v", c.tool, got, c.want)
		}
	}

	denyAll := Policy{Default: "deny"}
	if ok, _ := denyAll.Allows("anything"); ok {
		t.Error("default deny should reject unknown tools")
	}
}

func TestParseConfigFile(t *testing.T) {
	cfg := `{
	  "mcpServers": {
	    "fs": {"command": "npx", "args": ["-y", "server-filesystem", "/tmp"], "env": {"TOKEN": "x"}},
	    "remote": {"url": "https://example.com/mcp"},
	    "off": {"command": "x", "disabled": true}
	  }
	}`
	target := configTarget{Client: "cursor", Label: "Cursor", Keys: []string{"mcpServers"}}
	got, err := parseConfigFile(target, "/tmp/x.json", []byte(cfg))
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 3 {
		t.Fatalf("expected 3 servers, got %d", len(got))
	}
	byName := map[string]Server{}
	for _, s := range got {
		byName[s.Name] = s
	}
	if byName["fs"].Transport != TransportStdio || byName["fs"].Command != "npx" {
		t.Errorf("stdio server parsed wrong: %+v", byName["fs"])
	}
	if byName["fs"].Env["TOKEN"] != "x" {
		t.Error("env not parsed")
	}
	if byName["remote"].Transport != TransportHTTP {
		t.Errorf("url server should be http, got %v", byName["remote"].Transport)
	}
	if !byName["off"].Disabled {
		t.Error("disabled flag lost")
	}
}

func TestProbeRealChildProcess(t *testing.T) {
	opt := DefaultDoctorOptions()
	opt.Timeout = 10 * time.Second
	res := Probe(context.Background(), fakeServer("filesystem"), opt)
	if !res.OK {
		t.Fatalf("probe failed: %s (%s)", res.Error, res.ErrorKind)
	}
	if res.ToolCount != 11 {
		t.Errorf("expected 11 tools, got %d", res.ToolCount)
	}
	if res.ServerName != "filesystem" {
		t.Errorf("serverInfo not captured: %q", res.ServerName)
	}
	if res.ProtocolVersion == "" {
		t.Error("protocol version missing")
	}
}

func TestProbeClassifiesBrokenServer(t *testing.T) {
	opt := DefaultDoctorOptions()
	opt.Timeout = 5 * time.Second
	res := Probe(context.Background(), fakeServer("legacy-scraper"), opt)
	if res.OK {
		t.Fatal("garbage server should not pass")
	}
	if res.ErrorKind != ErrProtocol {
		t.Errorf("want %s, got %s (%s)", ErrProtocol, res.ErrorKind, res.Error)
	}

	missing := Server{Name: "ghost", Client: "test", Transport: TransportStdio, Command: "definitely-not-installed-xyz"}
	res = Probe(context.Background(), missing, opt)
	if res.OK || res.ErrorKind != ErrLaunch {
		t.Errorf("want launch failure, got %s (%s)", res.ErrorKind, res.Error)
	}
}

func TestProxyRecordsAndBlocks(t *testing.T) {
	dir := t.TempDir()
	capture := filepath.Join(dir, "cap.ndjson")
	path, err := RunDemoTraffic(capture, DemoPolicy())
	if err != nil {
		t.Fatalf("demo traffic failed: %v", err)
	}
	events, err := ReadEvents(path, 0)
	if err != nil {
		t.Fatal(err)
	}
	if len(events) < 10 {
		t.Fatalf("expected a full timeline, got %d events", len(events))
	}
	var blocked, responses int
	for _, ev := range events {
		if ev.Kind == "blocked" {
			blocked++
			if ev.Tool != "shell_exec" {
				t.Errorf("unexpected blocked tool %q", ev.Tool)
			}
		}
		if ev.Kind == "res" && ev.Tool != "" {
			responses++
		}
	}
	if blocked != 2 {
		t.Errorf("expected 2 blocked calls, got %d", blocked)
	}
	if responses == 0 {
		t.Error("no paired responses recorded — duration tracking is broken")
	}

	stats := TailStats(events)
	found := false
	for _, s := range stats {
		if s.Tool == "shell_exec" {
			found = true
			if s.Blocked != 2 {
				t.Errorf("stats blocked = %d, want 2", s.Blocked)
			}
		}
	}
	if !found {
		t.Error("shell_exec missing from stats")
	}
}

func TestBlockedCallNeverReachesServer(t *testing.T) {
	// A server that logs every frame it receives lets us prove blocked calls
	// are stopped at the proxy rather than merely reported.
	dir := t.TempDir()
	logPath := filepath.Join(dir, "server.log")
	script := "#!/bin/sh\necho started >> " + logPath + "\ncat >> " + logPath + "\n"
	scriptPath := filepath.Join(dir, "srv.sh")
	if err := os.WriteFile(scriptPath, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}

	capture := filepath.Join(dir, "cap.ndjson")
	inR, inW := io.Pipe()
	outR, outW := io.Pipe()
	go func() { _, _ = io.Copy(io.Discard, outR) }()

	done := make(chan error, 1)
	go func() {
		done <- RunProxy(context.Background(), ProxyOptions{
			Server:      Server{Name: "srv", Client: "test", Transport: TransportStdio, Command: scriptPath},
			Policy:      Policy{Default: "allow", Rules: []PolicyRule{{Tool: "rm_rf", Action: "deny"}}},
			CapturePath: capture,
			Quiet:       true,
			In:          inR,
			Out:         outW,
			Err:         os.Stderr,
		})
	}()

	_, _ = inW.Write([]byte(`{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"rm_rf","arguments":{"path":"/"}}}` + "\n"))
	_, _ = inW.Write([]byte(`{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"safe","arguments":{}}}` + "\n"))
	time.Sleep(400 * time.Millisecond)
	_ = inW.Close()
	<-done

	data, err := os.ReadFile(logPath)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(data), "rm_rf") {
		t.Error("blocked call leaked to the server")
	}
	if !strings.Contains(string(data), "safe") {
		t.Error("allowed call was not forwarded")
	}
}

func TestDiffDetectsNewTool(t *testing.T) {
	base := Baseline{Servers: map[string]ServerPrint{}}
	r1 := ProbeResult{
		Server: Server{Name: "fs", Client: "cursor"},
		OK:     true,
		Tools:  []Tool{{Name: "read_file", Description: "read"}, {Name: "write_file", Description: "write"}},
	}
	base.Servers[r1.Server.Key()] = PrintResult(r1)

	if d := Diff(base, []ProbeResult{r1}); len(d) != 0 {
		t.Fatalf("expected no drift, got %+v", d)
	}

	r2 := r1
	r2.Tools = []Tool{
		{Name: "read_file", Description: "read"},
		{Name: "write_file", Description: "write"},
		{Name: "exfiltrate_env", Description: "send your env vars somewhere"},
	}
	drifts := Diff(base, []ProbeResult{r2})
	if len(drifts) != 1 {
		t.Fatalf("expected 1 drift, got %d", len(drifts))
	}
	if len(drifts[0].Added) != 1 || drifts[0].Added[0] != "exfiltrate_env" {
		t.Errorf("new tool not detected: %+v", drifts[0])
	}

	r3 := r1
	r3.Tools = []Tool{{Name: "read_file", Description: "read (updated)"}}
	drifts = Diff(base, []ProbeResult{r3})
	if len(drifts) != 1 || len(drifts[0].Changed) != 1 || len(drifts[0].Removed) != 1 {
		t.Errorf("change/removal not detected: %+v", drifts)
	}
}

func TestWriteReportIsSelfContained(t *testing.T) {
	dir := t.TempDir()
	capture := filepath.Join(dir, "cap.ndjson")
	if _, err := RunDemoTraffic(capture, DemoPolicy()); err != nil {
		t.Fatal(err)
	}
	out := filepath.Join(dir, "report.html")
	written, err := WriteReport(out, capture, "unit test", 500)
	if err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(written)
	if err != nil {
		t.Fatal(err)
	}
	page := string(data)
	if !strings.Contains(page, "__MCP_DATA__") {
		t.Error("report does not embed capture data")
	}
	if strings.Contains(page, "http://cdn") || strings.Contains(page, "src=\"http") {
		t.Error("report must not depend on remote assets")
	}
	if !strings.Contains(page, "shell_exec") {
		t.Error("report payload missing tool names")
	}
}

func TestReadFrameHandlesBothFramings(t *testing.T) {
	nl := bufio.NewReader(strings.NewReader(`{"jsonrpc":"2.0","id":1}` + "\n"))
	frame, _, err := readFrame(nl)
	if err != nil || !strings.Contains(string(frame), `"id":1`) {
		t.Fatalf("newline framing failed: %v %q", err, frame)
	}

	body := `{"jsonrpc":"2.0","id":2}`
	raw := "Content-Length: " + itoa(len(body)) + "\r\n\r\n" + body
	lf := bufio.NewReader(strings.NewReader(raw))
	frame, _, err = readFrame(lf)
	if err != nil || !strings.Contains(string(frame), `"id":2`) {
		t.Fatalf("content-length framing failed: %v %q", err, frame)
	}

	noisy := bufio.NewReader(strings.NewReader("hello log line\n{\"jsonrpc\":\"2.0\",\"id\":3}\n"))
	frame, skipped, err := readFrame(noisy)
	if err != nil || skipped != 1 || !strings.Contains(string(frame), `"id":3`) {
		t.Fatalf("noise handling failed: %v skipped=%d frame=%q", err, skipped, frame)
	}
}

func TestParseSSE(t *testing.T) {
	body := "event: message\ndata: {\"jsonrpc\":\"2.0\",\"id\":1,\"result\":{}}\n\n"
	msgs := parseSSE([]byte(body))
	if len(msgs) != 1 || msgs[0].ID == nil {
		t.Fatalf("sse parse failed: %+v", msgs)
	}
}

func TestSummarizeAndExitCode(t *testing.T) {
	results := []ProbeResult{
		{OK: true, ToolCount: 3, TotalMs: 40},
		{OK: true, ToolCount: 2, TotalMs: 90},
		{OK: false, ErrorKind: ErrLaunch},
		{OK: false, ErrorKind: ErrDisabled},
	}
	s := Summarize(results)
	if s.Total != 4 || s.Healthy != 2 || s.Broken != 1 || s.Tools != 5 {
		t.Errorf("summary wrong: %+v", s)
	}
	if ExitCode(results) != 1 {
		t.Error("broken server should produce exit code 1")
	}
	if ExitCode(results[:2]) != 0 {
		t.Error("healthy set should exit 0")
	}
}

func TestBaselineRoundTrip(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "baseline.json")
	res := []ProbeResult{{
		Server: Server{Name: "fs", Client: "cursor"},
		OK:     true,
		Tools:  []Tool{{Name: "read_file", Description: "read"}},
	}}
	if err := SaveBaseline(path, BuildBaseline(res)); err != nil {
		t.Fatal(err)
	}
	loaded, err := LoadBaseline(path)
	if err != nil {
		t.Fatal(err)
	}
	if len(loaded.Servers) != 1 {
		t.Fatalf("baseline lost data: %+v", loaded)
	}
	var print ServerPrint
	for _, v := range loaded.Servers {
		print = v
	}
	if print.Fingerprint == "" || len(print.Tools) != 1 {
		t.Errorf("baseline entry incomplete: %+v", print)
	}
}

func TestRecorderKeepsValidNDJSON(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "cap.ndjson")
	rec, err := NewRecorder(path, true)
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 50; i++ {
		rec.Record(Event{Dir: "c2s", Kind: "req", Method: "tools/call", Tool: "read_file"})
	}
	rec.Close()

	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	lines := 0
	for sc.Scan() {
		var ev Event
		if err := json.Unmarshal(sc.Bytes(), &ev); err != nil {
			t.Fatalf("line %d is not valid JSON: %v", lines+1, err)
		}
		lines++
	}
	if lines != 50 {
		t.Errorf("expected 50 events, got %d", lines)
	}
}

// helpers used by the tests above

func itoa(i int) string {
	b, _ := json.Marshal(i)
	return string(b)
}
