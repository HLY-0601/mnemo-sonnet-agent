package mcpscope

import (
	"fmt"
	"os"
	"sort"
	"strings"
	"time"
)

// Color handling. Disabled when piped or when NO_COLOR is set.
var useColor = detectColor()

func detectColor() bool {
	if os.Getenv("MCPSCOPE_FORCE_COLOR") != "" {
		return true
	}
	if os.Getenv("NO_COLOR") != "" {
		return false
	}
	if os.Getenv("TERM") == "dumb" {
		return false
	}
	fi, err := os.Stdout.Stat()
	if err != nil {
		return false
	}
	return fi.Mode()&os.ModeCharDevice != 0
}

func paint(code, s string) string {
	if !useColor {
		return s
	}
	return code + s + "\x1b[0m"
}

func green(s string) string  { return paint("\x1b[32m", s) }
func red(s string) string    { return paint("\x1b[31m", s) }
func yellow(s string) string { return paint("\x1b[33m", s) }
func dim(s string) string    { return paint("\x1b[2m", s) }
func bold(s string) string   { return paint("\x1b[1m", s) }
func cyan(s string) string   { return paint("\x1b[36m", s) }

// runeWidth approximates terminal cells for a rune.
func runeWidth(r rune) int {
	switch {
	case r == 0:
		return 0
	case r < 32:
		return 0
	case r >= 0x1100 && r <= 0x115F,
		r >= 0x2E80 && r <= 0xA4CF,
		r >= 0xAC00 && r <= 0xD7A3,
		r >= 0xF900 && r <= 0xFAFF,
		r >= 0xFE30 && r <= 0xFE6F,
		r >= 0xFF00 && r <= 0xFF60,
		r >= 0xFFE0 && r <= 0xFFE6:
		return 2
	}
	return 1
}

// stripANSI removes escape sequences before measuring.
func stripANSI(s string) string {
	var b strings.Builder
	inEsc := false
	for _, r := range s {
		if inEsc {
			if r == 'm' {
				inEsc = false
			}
			continue
		}
		if r == '\x1b' {
			inEsc = true
			continue
		}
		b.WriteRune(r)
	}
	return b.String()
}

func textWidth(s string) int {
	w := 0
	for _, r := range stripANSI(s) {
		w += runeWidth(r)
	}
	return w
}

// pad right-pads a cell to width, accounting for double-width runes.
func pad(s string, width int) string {
	gap := width - textWidth(s)
	if gap <= 0 {
		return s
	}
	return s + strings.Repeat(" ", gap)
}

// truncate shortens a string to fit a cell.
func truncate(s string, width int) string {
	if textWidth(s) <= width {
		return s
	}
	if width <= 1 {
		return "…"
	}
	var b strings.Builder
	w := 0
	for _, r := range s {
		rw := runeWidth(r)
		if w+rw > width-1 {
			break
		}
		b.WriteRune(r)
		w += rw
	}
	return b.String() + "…"
}

// DoctorView is everything PrintDoctor needs to render a run.
type DoctorView struct {
	Results  []ProbeResult
	Verbose  bool
	MaxTools int // 0 = all, only used with Verbose
	Drifts   []Drift
	Baseline string // "" = not used, else path (empty file means no baseline yet)
	ShowExit bool
}

// printDoctor renders a probe report for humans.
func PrintDoctor(results []ProbeResult, verbose bool, clientLabel bool) {
	PrintDoctorView(DoctorView{Results: results, Verbose: verbose, ShowExit: true})
}

// PrintDoctorView renders a probe report for humans.
func PrintDoctorView(v DoctorView) {
	results := v.Results
	sum := Summarize(results)

	header := "  " + bold("mcpscope") + dim(" · MCP server health")
	fmt.Println(header)
	var pills []string
	pills = append(pills, green(fmt.Sprintf("%d healthy", sum.Healthy)))
	if sum.Broken > 0 {
		pills = append(pills, red(fmt.Sprintf("%d broken", sum.Broken)))
	}
	if sum.Tools > 0 {
		pills = append(pills, cyan(fmt.Sprintf("%d tools", sum.Tools)))
	}
	if sum.P50Ms > 0 {
		pills = append(pills, dim(fmt.Sprintf("p50 %dms", sum.P50Ms)))
	}
	fmt.Println("  " + strings.Join(pills, dim("  ·  ")))
	fmt.Println()

	// group by client, keep the source order within a group
	groups := map[string][]ProbeResult{}
	var order []string
	for _, r := range results {
		if _, ok := groups[r.Server.Client]; !ok {
			order = append(order, r.Server.Client)
		}
		groups[r.Server.Client] = append(groups[r.Server.Client], r)
	}
	sort.Strings(order)

	for _, client := range order {
		fmt.Println("  " + dim(strings.ToUpper(clientLabelFor(client))))
		for _, r := range groups[client] {
			printProbeRow(r, v.Verbose, v.MaxTools)
		}
		fmt.Println()
	}

	if len(v.Drifts) > 0 {
		printDrift(v.Drifts)
	}

	if sum.Slowest != "" {
		fmt.Println("  " + dim(fmt.Sprintf("slowest: %s (%dms) · %s", sum.Slowest, sum.SlowestMs, Platform())))
	}
	if sum.Broken > 0 && v.ShowExit {
		fmt.Println("  " + dim("exit code 1 — use --json for machine output"))
	}
}

// printDrift renders the tool-surface changes since the accepted baseline.
func printDrift(drifts []Drift) {
	fmt.Println("  " + yellow("TOOL SURFACE CHANGED") + dim(" since your baseline"))
	for _, d := range drifts {
		switch {
		case d.IsGone:
			fmt.Printf("  %s %s %s\n", red("−"), bold(d.Server), dim("server disappeared from config"))
			continue
		case d.IsNew:
			fmt.Printf("  %s %s %s\n", yellow("+"), bold(d.Server), dim("new server, not in baseline"))
		}
		for _, t := range d.Added {
			fmt.Printf("       %s %s\n", red("+ new tool"), cyan(t))
		}
		for _, t := range d.Changed {
			fmt.Printf("       %s %s\n", yellow("~ changed"), cyan(t))
		}
		for _, t := range d.Removed {
			fmt.Printf("       %s %s\n", dim("- removed"), dim(t))
		}
	}
	fmt.Println("  " + dim("if this is expected: mcpscope baseline   ·   if not: stop and inspect"))
	fmt.Println()
}

func clientLabelFor(client string) string {
	for _, t := range configTargets() {
		if t.Client == client {
			return t.Label
		}
	}
	return client
}

func printProbeRow(r ProbeResult, verbose bool, maxTools int) {
	name := pad(truncate(r.Server.Name, 30), 30)
	var status string
	if r.OK {
		status = green("ok  ")
	} else if r.ErrorKind == ErrDisabled {
		status = dim("off ")
	} else {
		status = red("FAIL")
	}

	detail := ""
	if r.OK {
		bits := []string{}
		if r.ToolCount > 0 {
			bits = append(bits, fmt.Sprintf("%d tools", r.ToolCount))
		}
		if r.ResourceCount > 0 {
			bits = append(bits, fmt.Sprintf("%d resources", r.ResourceCount))
		}
		if r.PromptCount > 0 {
			bits = append(bits, fmt.Sprintf("%d prompts", r.PromptCount))
		}
		if r.ServerName != "" && r.ServerVersion != "" {
			bits = append(bits, dim(r.ServerName+"@"+r.ServerVersion))
		}
		bits = append(bits, fmt.Sprintf("%dms", r.TotalMs))
		detail = strings.Join(bits, "  ")
	} else {
		detail = HumanError(r)
	}
	fmt.Printf("  %s %s %s\n", status, name, detail)

	launch := r.Server.Display()
	if launch != "" && (verbose || !r.OK) {
		fmt.Printf("       %s\n", dim(truncate(launch, 100)))
	}
	if !r.OK {
		if h := Hint(r); h != "" && verbose {
			fmt.Printf("       %s %s\n", yellow("hint:"), dim(h))
		}
		if r.Stderr != "" && verbose {
			for _, line := range strings.Split(strings.TrimSpace(r.Stderr), "\n") {
				if strings.TrimSpace(line) == "" {
					continue
				}
				fmt.Printf("       %s %s\n", dim("stderr│"), dim(truncate(line, 96)))
			}
		}
	}
	if verbose && r.OK {
		shown := r.Tools
		if maxTools > 0 && len(shown) > maxTools {
			shown = shown[:maxTools]
		}
		for _, t := range shown {
			desc := truncate(strings.ReplaceAll(t.Description, "\n", " "), 70)
			fmt.Printf("       %s %s\n", cyan("·"), pad(t.Name, 26)+" "+dim(desc))
		}
		if maxTools > 0 && len(r.Tools) > maxTools {
			fmt.Printf("       %s\n", dim(fmt.Sprintf("… %d more", len(r.Tools)-maxTools)))
		}
	}
}

// PrintStats renders per-tool accounting from a capture.
func PrintStats(stats []ToolStat, path string) {
	fmt.Println("  " + bold("mcpscope") + dim(" · tool call accounting"))
	if path != "" {
		fmt.Println("  " + dim(truncate(path, 96)))
	}
	fmt.Println()
	if len(stats) == 0 {
		fmt.Println("  " + dim("no tool calls recorded yet"))
		return
	}
	fmt.Printf("  %s %s %s %s %s\n",
		dim(pad("TOOL", 30)), dim(pad("CALLS", 7)),
		dim(pad("ERR", 5)), dim(pad("BLOCK", 7)), dim("AVG"))
	for _, s := range stats {
		avg := "-"
		if s.Calls > 0 && s.TotalMs > 0 {
			avg = fmt.Sprintf("%dms", s.TotalMs/int64(s.Calls))
		}
		name := pad(truncate(s.Tool, 30), 30)
		errCell := pad("0", 5)
		if s.Errors > 0 {
			errCell = pad(red(fmt.Sprint(s.Errors)), 5)
		}
		blockCell := pad("0", 7)
		if s.Blocked > 0 {
			blockCell = pad(yellow(fmt.Sprint(s.Blocked)), 7)
		}
		fmt.Printf("  %s %s %s %s %s\n", name,
			pad(fmt.Sprint(s.Calls), 7), errCell, blockCell, dim(avg))
	}
}

// FmtEventLine renders one capture event as a timeline row.
func FmtEventLine(ev Event) string {
	ts := timeShort(ev.TS)
	switch ev.Kind {
	case "req":
		if ev.Tool != "" {
			return fmt.Sprintf("%s %s %s", dim(ts), cyan("→"), bold(ev.Tool))
		}
		return fmt.Sprintf("%s %s %s", dim(ts), cyan("→"), ev.Method)
	case "res":
		mark := green("←")
		tail := ""
		if ev.DurationMs > 0 {
			tail = dim(fmt.Sprintf(" %dms", ev.DurationMs))
		}
		if ev.IsError {
			mark = red("✕")
			tail = red(" " + truncate(ev.Note, 50))
		}
		label := ev.Tool
		if label == "" {
			label = ev.Method
		}
		if label == "" {
			label = "response"
		}
		return fmt.Sprintf("%s %s %s%s", dim(ts), mark, label, tail)
	case "blocked":
		return fmt.Sprintf("%s %s %s %s", dim(ts), red("⊗"), bold(ev.Tool), red("blocked by policy"))
	default:
		return fmt.Sprintf("%s %s %s", dim(ts), dim("·"), dim(Snippet(ev)))
	}
}

func timeShort(ms int64) string {
	if ms == 0 {
		return "        "
	}
	t := timeFromMillis(ms)
	return t.Format("15:04:05")
}

func timeFromMillis(ms int64) time.Time { return time.UnixMilli(ms) }
