package mcpscope

import (
	"encoding/json"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
)

// configTarget is one place a client may keep MCP server definitions.
type configTarget struct {
	Client string
	Label  string
	Paths  []string
	// Key lists the JSON keys that may hold the server map, in priority order.
	Keys []string
}

func homeDir() string {
	h, err := os.UserHomeDir()
	if err != nil {
		return ""
	}
	return h
}

func (t configTarget) candidates() []string {
	home := homeDir()
	appData := os.Getenv("APPDATA")
	var out []string
	for _, p := range t.Paths {
		switch {
		case strings.HasPrefix(p, "~/"):
			if home == "" {
				continue
			}
			out = append(out, filepath.Join(home, p[2:]))
		case strings.HasPrefix(p, "%APPDATA%/"):
			if appData == "" {
				continue
			}
			out = append(out, filepath.Join(appData, p[len("%APPDATA%/"):]))
		default:
			out = append(out, p)
		}
	}
	return out
}

// configTargets is the discovery matrix. Adding a client is one struct literal.
func configTargets() []configTarget {
	stdioKeys := []string{"mcpServers", "servers", "mcp", "context_servers"}
	return []configTarget{
		{
			Client: "claude-desktop",
			Label:  "Claude Desktop",
			Paths: []string{
				"~/Library/Application Support/Claude/claude_desktop_config.json",
				"%APPDATA%/Claude/claude_desktop_config.json",
				"~/.config/Claude/claude_desktop_config.json",
			},
			Keys: stdioKeys,
		},
		{
			Client: "claude-code",
			Label:  "Claude Code",
			Paths:  []string{"~/.claude.json", "~/.claude/settings.json"},
			Keys:   []string{"mcpServers"},
		},
		{
			Client: "cursor",
			Label:  "Cursor",
			Paths:  []string{"~/.cursor/mcp.json"},
			Keys:   stdioKeys,
		},
		{
			Client: "vscode",
			Label:  "VS Code",
			Paths: []string{
				"~/Library/Application Support/Code/User/settings.json",
				"%APPDATA%/Code/User/settings.json",
				"~/.config/Code/User/settings.json",
			},
			Keys: []string{"mcp.servers", "mcpServers"},
		},
		{
			Client: "windsurf",
			Label:  "Windsurf",
			Paths:  []string{"~/.codeium/windsurf/mcp_config.json"},
			Keys:   stdioKeys,
		},
		{
			Client: "cline",
			Label:  "Cline",
			Paths: []string{
				"~/Library/Application Support/Code/User/globalStorage/saoudrizwan.claude-dev/settings/cline_mcp_settings.json",
				"~/.config/Code/User/globalStorage/saoudrizwan.claude-dev/settings/cline_mcp_settings.json",
			},
			Keys: []string{"mcpServers"},
		},
		{
			Client: "continue",
			Label:  "Continue",
			Paths:  []string{"~/.continue/config.json"},
			Keys:   []string{"mcpServers", "experimental.modelContextProtocolServers"},
		},
		{
			Client: "zed",
			Label:  "Zed",
			Paths:  []string{"~/.config/zed/settings.json"},
			Keys:   []string{"context_servers"},
		},
		{
			Client: "project",
			Label:  "Project (.mcp.json)",
			Paths:  []string{".mcp.json", ".cursor/mcp.json", ".vscode/mcp.json"},
			Keys:   stdioKeys,
		},
	}
}

// Scan discovers every MCP server configured on this machine.
func Scan() ([]Server, []string, error) {
	var servers []Server
	var scanned []string
	for _, t := range configTargets() {
		for _, path := range t.candidates() {
			abs, err := filepath.Abs(path)
			if err != nil {
				continue
			}
			data, err := os.ReadFile(abs)
			if err != nil {
				continue
			}
			scanned = append(scanned, abs)
			found, err := parseConfigFile(t, abs, data)
			if err != nil {
				continue
			}
			servers = append(servers, found...)
		}
	}
	sort.SliceStable(servers, func(i, j int) bool {
		if servers[i].Client != servers[j].Client {
			return servers[i].Client < servers[j].Client
		}
		return servers[i].Name < servers[j].Name
	})
	return servers, scanned, nil
}

func parseConfigFile(t configTarget, path string, data []byte) ([]Server, error) {
	// Strip a trailing comma / BOM that some editors leave behind.
	data = []byte(strings.TrimPrefix(string(data), "\ufeff"))
	var root map[string]any
	if err := json.Unmarshal(data, &root); err != nil {
		return nil, err
	}
	var out []Server
	for _, key := range t.Keys {
		node := lookup(root, key)
		m, ok := node.(map[string]any)
		if !ok {
			continue
		}
		names := make([]string, 0, len(m))
		for name := range m {
			names = append(names, name)
		}
		sort.Strings(names)
		for _, name := range names {
			entry, ok := m[name].(map[string]any)
			if !ok {
				continue
			}
			if s, ok := normalizeServer(t, path, name, entry); ok {
				out = append(out, s)
			}
		}
	}
	return out, nil
}

// lookup supports dotted keys such as "mcp.servers".
func lookup(root map[string]any, key string) any {
	if v, ok := root[key]; ok {
		return v
	}
	parts := strings.Split(key, ".")
	var cur any = root
	for _, p := range parts {
		m, ok := cur.(map[string]any)
		if !ok {
			return nil
		}
		cur, ok = m[p]
		if !ok {
			return nil
		}
	}
	return cur
}

func normalizeServer(t configTarget, path, name string, entry map[string]any) (Server, bool) {
	s := Server{
		Name:       name,
		Client:     t.Client,
		ConfigPath: path,
		Env:        map[string]string{},
		Headers:    map[string]string{},
	}
	for _, k := range []string{"command", "cmd", "exec"} {
		if v, ok := entry[k].(string); ok && v != "" {
			s.Command = v
			break
		}
	}
	for _, k := range []string{"args", "arguments"} {
		if arr, ok := entry[k].([]any); ok {
			for _, a := range arr {
				if str, ok := a.(string); ok {
					s.Args = append(s.Args, str)
				} else if num, ok := a.(float64); ok {
					s.Args = append(s.Args, trimFloat(num))
				}
			}
			break
		}
	}
	for _, k := range []string{"env", "environment"} {
		if m, ok := entry[k].(map[string]any); ok {
			for ek, ev := range m {
				s.Env[ek] = toString(ev)
			}
		}
	}
	for _, k := range []string{"url", "serverUrl", "httpUrl", "endpoint"} {
		if v, ok := entry[k].(string); ok && v != "" {
			s.URL = v
			break
		}
	}
	if m, ok := entry["headers"].(map[string]any); ok {
		for hk, hv := range m {
			s.Headers[hk] = toString(hv)
		}
	}
	if v, ok := entry["disabled"].(bool); ok && v {
		s.Disabled = true
	}
	if v, ok := entry["enabled"].(bool); ok && !v {
		s.Disabled = true
	}

	switch {
	case s.Command != "":
		s.Transport = TransportStdio
	case s.URL != "":
		low := strings.ToLower(s.URL)
		if strings.Contains(low, "/sse") {
			s.Transport = TransportSSE
		} else {
			s.Transport = TransportHTTP
		}
	default:
		if m, ok := entry["type"].(string); ok {
			switch Transport(strings.ToLower(m)) {
			case TransportSSE:
				s.Transport = TransportSSE
			case TransportHTTP, "streamable-http":
				s.Transport = TransportHTTP
			case TransportStdio:
				s.Transport = TransportStdio
			}
		}
	}
	// Some clients wrap the real definition one level deep.
	if s.Command == "" && s.URL == "" {
		if inner, ok := entry["server"].(map[string]any); ok {
			return normalizeServer(t, path, name, inner)
		}
	}
	return s, true
}

func toString(v any) string {
	switch t := v.(type) {
	case string:
		return t
	case float64:
		return trimFloat(t)
	case bool:
		if t {
			return "true"
		}
		return "false"
	default:
		return ""
	}
}

func trimFloat(f float64) string {
	s := strings.TrimRight(strings.TrimRight(formatFloat(f), "0"), ".")
	if s == "" {
		return "0"
	}
	return s
}

func formatFloat(f float64) string {
	// strconv-free keeps this file dependency-light; values here are tiny.
	return strings.TrimSpace(jsonNumber(f))
}

func jsonNumber(f float64) string {
	b, _ := json.Marshal(f)
	return string(b)
}

// Platform returns a short OS/arch tag for reports.
func Platform() string {
	return runtime.GOOS + "/" + runtime.GOARCH
}
