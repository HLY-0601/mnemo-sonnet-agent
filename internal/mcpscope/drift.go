package mcpscope

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"sort"
	"time"
)

// Baseline records the tool surface of every server the user has accepted.
type Baseline struct {
	CreatedAt time.Time              `json:"createdAt"`
	Servers   map[string]ServerPrint `json:"servers"`
}

// ServerPrint captures what a server advertised at one point in time.
type ServerPrint struct {
	Server      string            `json:"server"`
	Client      string            `json:"client"`
	Launch      string            `json:"launch"`
	Fingerprint string            `json:"fingerprint"`
	Tools       map[string]string `json:"tools"` // name -> description hash
	CapturedAt  time.Time         `json:"capturedAt"`
}

// Drift describes how a server changed since the baseline.
type Drift struct {
	Key     string   `json:"key"`
	Server  string   `json:"server"`
	Client  string   `json:"client"`
	Added   []string `json:"added,omitempty"`
	Removed []string `json:"removed,omitempty"`
	Changed []string `json:"changed,omitempty"`
	IsNew   bool     `json:"isNew,omitempty"`
	IsGone  bool     `json:"isGone,omitempty"`
}

// HasChanges reports whether anything meaningful moved.
func (d Drift) HasChanges() bool {
	return len(d.Added) > 0 || len(d.Removed) > 0 || len(d.Changed) > 0
}

// BaselinePath is the default location of the accepted-surface file.
func BaselinePath() string {
	home, err := os.UserHomeDir()
	if err != nil {
		return "mcpscope-baseline.json"
	}
	return filepath.Join(home, ".mcpscope", "baseline.json")
}

// PrintResult condenses a probe into a baseline entry.
func PrintResult(r ProbeResult) ServerPrint {
	tools := map[string]string{}
	names := make([]string, 0, len(r.Tools))
	for _, t := range r.Tools {
		sum := sha256.Sum256([]byte(t.Name + "\x00" + t.Description))
		tools[t.Name] = hex.EncodeToString(sum[:8])
		names = append(names, t.Name)
	}
	sort.Strings(names)
	h := sha256.New()
	for _, n := range names {
		h.Write([]byte(n + "\x00" + tools[n] + "\n"))
	}
	return ServerPrint{
		Server:      r.Server.Name,
		Client:      r.Server.Client,
		Launch:      r.Server.Display(),
		Fingerprint: hex.EncodeToString(h.Sum(nil))[:16],
		Tools:       tools,
		CapturedAt:  time.Now(),
	}
}

// BuildBaseline turns probe results into a baseline document.
func BuildBaseline(results []ProbeResult) Baseline {
	b := Baseline{CreatedAt: time.Now(), Servers: map[string]ServerPrint{}}
	for _, r := range results {
		if !r.OK {
			continue
		}
		b.Servers[r.Server.Key()] = PrintResult(r)
	}
	return b
}

// SaveBaseline writes the baseline atomically.
func SaveBaseline(path string, b Baseline) error {
	if path == "" {
		path = BaselinePath()
	}
	if dir := filepath.Dir(path); dir != "" {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return err
		}
	}
	data, err := json.MarshalIndent(b, "", "  ")
	if err != nil {
		return err
	}
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, data, 0o644); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

// LoadBaseline reads the baseline, if any.
func LoadBaseline(path string) (Baseline, error) {
	if path == "" {
		path = BaselinePath()
	}
	data, err := os.ReadFile(path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return Baseline{}, err
		}
		return Baseline{}, err
	}
	var b Baseline
	if err := json.Unmarshal(data, &b); err != nil {
		return Baseline{}, err
	}
	if b.Servers == nil {
		b.Servers = map[string]ServerPrint{}
	}
	return b, nil
}

// Diff compares live results against an accepted baseline.
func Diff(base Baseline, results []ProbeResult) []Drift {
	var out []Drift
	seen := map[string]bool{}
	for _, r := range results {
		if !r.OK {
			continue
		}
		key := r.Server.Key()
		seen[key] = true
		cur := PrintResult(r)
		old, ok := base.Servers[key]
		if !ok {
			out = append(out, Drift{
				Key: key, Server: r.Server.Name, Client: r.Server.Client,
				IsNew: true, Added: sortedKeys(cur.Tools),
			})
			continue
		}
		d := Drift{Key: key, Server: r.Server.Name, Client: r.Server.Client}
		for name, hash := range cur.Tools {
			oldHash, had := old.Tools[name]
			if !had {
				d.Added = append(d.Added, name)
			} else if oldHash != hash {
				d.Changed = append(d.Changed, name)
			}
		}
		for name := range old.Tools {
			if _, still := cur.Tools[name]; !still {
				d.Removed = append(d.Removed, name)
			}
		}
		sort.Strings(d.Added)
		sort.Strings(d.Removed)
		sort.Strings(d.Changed)
		if d.HasChanges() {
			out = append(out, d)
		}
	}
	for key, old := range base.Servers {
		if seen[key] {
			continue
		}
		out = append(out, Drift{
			Key: key, Server: old.Server, Client: old.Client,
			IsGone: true, Removed: sortedKeys(old.Tools),
		})
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Key < out[j].Key })
	return out
}

// AnyDrift reports whether anything changed at all.
func AnyDrift(drifts []Drift) bool { return len(drifts) > 0 }

func sortedKeys(m map[string]string) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}
