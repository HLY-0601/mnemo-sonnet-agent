package mcpscope

import (
	"bufio"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"
)

// Event is one line in the capture stream.
type Event struct {
	TS         int64           `json:"ts"`
	Dir        string          `json:"dir"`  // c2s | s2c | local
	Kind       string          `json:"kind"` // req | res | notify | blocked | meta
	ID         json.RawMessage `json:"id,omitempty"`
	Method     string          `json:"method,omitempty"`
	Tool       string          `json:"tool,omitempty"`
	Bytes      int             `json:"bytes"`
	DurationMs int64           `json:"durationMs,omitempty"`
	IsError    bool            `json:"isError,omitempty"`
	Blocked    bool            `json:"blocked,omitempty"`
	Note       string          `json:"note,omitempty"`
	Raw        json.RawMessage `json:"raw,omitempty"`
}

// Recorder appends events to an NDJSON file, safe for concurrent use.
type Recorder struct {
	mu      sync.Mutex
	f       *os.File
	w       *bufio.Writer
	path    string
	count   int
	stats   map[string]*ToolStat
	start   time.Time
	keepRaw bool
}

// ToolStat is per-tool usage accounting.
type ToolStat struct {
	Server   string `json:"server"`
	Tool     string `json:"tool"`
	Calls    int    `json:"calls"`
	Errors   int    `json:"errors"`
	Blocked  int    `json:"blocked"`
	TotalMs  int64  `json:"totalMs"`
	MaxMs    int64  `json:"maxMs"`
	LastSeen int64  `json:"lastSeen"`
}

// NewRecorder opens (or creates) a capture file.
func NewRecorder(path string, keepRaw bool) (*Recorder, error) {
	if path == "" {
		path = DefaultCapturePath()
	}
	if dir := filepath.Dir(path); dir != "" {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return nil, err
		}
	}
	f, err := os.OpenFile(path, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		return nil, err
	}
	return &Recorder{
		f:       f,
		w:       bufio.NewWriterSize(f, 64<<10),
		path:    path,
		stats:   map[string]*ToolStat{},
		start:   time.Now(),
		keepRaw: keepRaw,
	}, nil
}

// DefaultCapturePath lives outside the repo so `go run` stays clean.
func DefaultCapturePath() string {
	home, err := os.UserHomeDir()
	if err != nil {
		return "mcpscope-capture.ndjson"
	}
	return filepath.Join(home, ".mcpscope", "capture.ndjson")
}

// Path reports where events are being written.
func (r *Recorder) Path() string { return r.path }

// Record appends an event.
func (r *Recorder) Record(ev Event) {
	if ev.TS == 0 {
		ev.TS = time.Now().UnixMilli()
	}
	if !r.keepRaw {
		ev.Raw = nil
	}
	data, err := json.Marshal(ev)
	if err != nil {
		return
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	_, _ = r.w.Write(append(data, '\n'))
	r.count++
	if err := r.w.Flush(); err != nil {
		return
	}
	_ = r.f.Sync()
}

// Observe folds an event into the running statistics.
func (r *Recorder) Observe(ev Event) {
	if ev.Tool == "" {
		return
	}
	key := ev.Tool
	r.mu.Lock()
	defer r.mu.Unlock()
	st, ok := r.stats[key]
	if !ok {
		st = &ToolStat{Tool: ev.Tool}
		r.stats[key] = st
	}
	switch {
	case ev.Blocked:
		st.Blocked++
		st.Calls++
	case ev.Kind == "req":
		st.Calls++
	case ev.Kind == "res":
		if ev.IsError {
			st.Errors++
		}
		if ev.DurationMs > 0 {
			st.TotalMs += ev.DurationMs
			if ev.DurationMs > st.MaxMs {
				st.MaxMs = ev.DurationMs
			}
		}
	}
	st.LastSeen = ev.TS
}

// Stats returns a snapshot sorted by call count.
func (r *Recorder) Stats() []ToolStat {
	r.mu.Lock()
	defer r.mu.Unlock()
	out := make([]ToolStat, 0, len(r.stats))
	for _, s := range r.stats {
		out = append(out, *s)
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Calls != out[j].Calls {
			return out[i].Calls > out[j].Calls
		}
		return out[i].Tool < out[j].Tool
	})
	return out
}

// Count returns how many events have been written.
func (r *Recorder) Count() int {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.count
}

// Close flushes and closes the capture file.
func (r *Recorder) Close() error {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.w != nil {
		_ = r.w.Flush()
	}
	if r.f != nil {
		return r.f.Close()
	}
	return nil
}

// ReadEvents loads a capture file (bounded, so a huge file cannot blow memory).
func ReadEvents(path string, limit int) ([]Event, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 0, 256<<10), 4<<20)
	var out []Event
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		var ev Event
		if err := json.Unmarshal([]byte(line), &ev); err != nil {
			continue
		}
		out = append(out, ev)
	}
	if limit > 0 && len(out) > limit {
		out = out[len(out)-limit:]
	}
	return out, sc.Err()
}

// TailStats recomputes per-tool statistics from a capture file.
func TailStats(events []Event) []ToolStat {
	stats := map[string]*ToolStat{}
	for _, ev := range events {
		if ev.Tool == "" {
			continue
		}
		st, ok := stats[ev.Tool]
		if !ok {
			st = &ToolStat{Tool: ev.Tool}
			stats[ev.Tool] = st
		}
		switch {
		case ev.Blocked:
			st.Blocked++
			st.Calls++
		case ev.Kind == "req":
			st.Calls++
		case ev.Kind == "res":
			if ev.IsError {
				st.Errors++
			}
			st.TotalMs += ev.DurationMs
			if ev.DurationMs > st.MaxMs {
				st.MaxMs = ev.DurationMs
			}
		}
		st.LastSeen = ev.TS
	}
	out := make([]ToolStat, 0, len(stats))
	for _, s := range stats {
		out = append(out, *s)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Calls > out[j].Calls })
	return out
}

// ParseToolCall extracts the tool name from a tools/call params blob.
func ParseToolCall(params json.RawMessage) (string, json.RawMessage) {
	var p struct {
		Name      string          `json:"name"`
		Arguments json.RawMessage `json:"arguments"`
	}
	if err := json.Unmarshal(params, &p); err != nil {
		return "", nil
	}
	return p.Name, p.Arguments
}

// Snippet renders an event for a one-line terminal view.
func Snippet(ev Event) string {
	parts := []string{}
	if ev.Method != "" {
		parts = append(parts, ev.Method)
	}
	if ev.Tool != "" {
		parts = append(parts, "→ "+ev.Tool)
	}
	if ev.Note != "" {
		parts = append(parts, ev.Note)
	}
	if len(parts) == 0 {
		parts = append(parts, ev.Kind)
	}
	return strings.Join(parts, " ")
}

var _ = fmt.Sprintf
