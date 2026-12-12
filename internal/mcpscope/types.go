package mcpscope

import "strings"

// Transport is how a server is reached.
type Transport string

const (
	TransportStdio Transport = "stdio"
	TransportHTTP  Transport = "http"
	TransportSSE   Transport = "sse"
)

// Server is one MCP server declared by some client on this machine.
type Server struct {
	Name       string            `json:"name"`
	Client     string            `json:"client"`
	ConfigPath string            `json:"configPath"`
	Transport  Transport         `json:"transport"`
	Command    string            `json:"command,omitempty"`
	Args       []string          `json:"args,omitempty"`
	Env        map[string]string `json:"env,omitempty"`
	URL        string            `json:"url,omitempty"`
	Headers    map[string]string `json:"headers,omitempty"`
	Disabled   bool              `json:"disabled,omitempty"`
}

// Key is a stable identity for a server within one client config.
func (s Server) Key() string {
	return s.Client + "/" + s.Name
}

// Display renders the launch line the way the user wrote it.
func (s Server) Display() string {
	if s.Transport == TransportStdio {
		parts := append([]string{s.Command}, s.Args...)
		out := strings.Join(parts, " ")
		if out == "" {
			out = "(no command)"
		}
		return out
	}
	if s.URL == "" {
		return "(no url)"
	}
	return s.URL
}

// Tool is a tool advertised by a server.
type Tool struct {
	Name        string `json:"name"`
	Description string `json:"description,omitempty"`
}

// Capabilities summarises what a server turned out to support.
type Capabilities struct {
	Tools     bool `json:"tools"`
	Resources bool `json:"resources"`
	Prompts   bool `json:"prompts"`
	Logging   bool `json:"logging"`
}

// ProbeResult is the outcome of talking to one server.
type ProbeResult struct {
	Server          Server       `json:"server"`
	OK              bool         `json:"ok"`
	ErrorKind       string       `json:"errorKind,omitempty"`
	Error           string       `json:"error,omitempty"`
	StartMs         int64        `json:"startMs"`
	HandshakeMs     int64        `json:"handshakeMs"`
	PingMs          int64        `json:"pingMs"`
	TotalMs         int64        `json:"totalMs"`
	ServerName      string       `json:"serverName,omitempty"`
	ServerVersion   string       `json:"serverVersion,omitempty"`
	ProtocolVersion string       `json:"protocolVersion,omitempty"`
	Capabilities    Capabilities `json:"capabilities"`
	Tools           []Tool       `json:"tools,omitempty"`
	ToolCount       int          `json:"toolCount"`
	ResourceCount   int          `json:"resourceCount"`
	PromptCount     int          `json:"promptCount"`
	Stderr          string       `json:"stderr,omitempty"`
}

// Error kinds, used for grouping in reports.
const (
	ErrLaunch      = "launch_failed"
	ErrHandshake   = "handshake_failed"
	ErrTimeout     = "timeout"
	ErrProtocol    = "protocol_error"
	ErrHTTP        = "http_error"
	ErrNoTransport = "no_transport"
	ErrDisabled    = "disabled"
)
