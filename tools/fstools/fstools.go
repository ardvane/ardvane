// Package fstools offers read-only file tools confined to one directory:
// read_file, list_dir and search_text. They are the CLI's first tools, for
// work on the project in the working directory.
//
// Confinement comes from os.Root: every path is resolved beneath the
// directory, and a path or symbolic link that leads outside it is refused.
// On top of that, some paths inside it are off limits:
//
//   - the harness's own .harnesscore folder (its sessions and settings) and
//     .git (whose config can hold credentials in remote URLs);
//   - files that typically hold secrets: .env files, private keys and
//     certificates, credential files, and folders such as .ssh and .aws.
//
// The secret list is a safety net, not a guarantee: a secret can sit in
// any file. Secrets must never reach the model, so keep them out of the
// project folder where possible.
package fstools

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path"
	"slices"
	"strconv"
	"strings"

	"github.com/harnesscore/harnesscore/tools"
)

const (
	maxReadBytes    = 256 << 10 // the most of one file read_file reads
	defaultMaxLines = 400
	maxLines        = 2000
	maxListEntries  = 500
	maxSearchFile   = 1 << 20 // larger files are skipped by search_text
	maxMatches      = 100
	maxMatchLine    = 200 // characters of a matching line shown
)

// FS is a tools.Source of the file tools for one directory. Close it when
// done.
type FS struct {
	*tools.Static
	root *os.Root
}

// New returns the file tools for dir.
func New(dir string) (*FS, error) {
	root, err := os.OpenRoot(dir)
	if err != nil {
		return nil, fmt.Errorf("fstools: %w", err)
	}
	f := &FS{root: root}
	src, err := tools.NewStatic(
		tools.Typed(tools.Def{
			Name: "read_file",
			Description: "Read a text file in the project. Paths are relative to the project folder. " +
				"Long files are returned in pieces: use start_line to read further.",
			InputSchema: json.RawMessage(`{"type":"object","properties":{` +
				`"path":{"type":"string","description":"file path relative to the project folder"},` +
				`"start_line":{"type":"integer","description":"first line to return, from 1 (default 1)"},` +
				`"max_lines":{"type":"integer","description":"how many lines to return (default 400, at most 2000)"}},` +
				`"required":["path"]}`),
			Risk: tools.RiskRead,
		}, f.readFile),
		tools.Typed(tools.Def{
			Name:        "list_dir",
			Description: "List the files and folders in a project folder. Folders end with a slash.",
			InputSchema: json.RawMessage(`{"type":"object","properties":{` +
				`"path":{"type":"string","description":"folder path relative to the project folder (default: the project folder)"}}}`),
			Risk: tools.RiskRead,
		}, f.listDir),
		tools.Typed(tools.Def{
			Name: "search_text",
			Description: "Find lines containing some text (case-insensitive) in the project's text files. " +
				"Returns up to 100 matches as path:line: text.",
			InputSchema: json.RawMessage(`{"type":"object","properties":{` +
				`"query":{"type":"string","description":"the text to look for"},` +
				`"path":{"type":"string","description":"folder or file to search, relative to the project folder (default: everything)"}},` +
				`"required":["query"]}`),
			Risk: tools.RiskRead,
		}, f.searchText),
	)
	if err != nil {
		root.Close()
		return nil, err
	}
	f.Static = src
	return f, nil
}

// Close releases the directory.
func (f *FS) Close() error { return f.root.Close() }

// clean turns a model-supplied path into a clean, relative, slash-separated
// path, or returns the message the model should see.
func clean(p string) (string, string) {
	p = strings.TrimSpace(p)
	if p == "" {
		p = "."
	}
	p = strings.ReplaceAll(p, `\`, "/")
	if p == "~" || strings.HasPrefix(p, "~/") {
		return "", fmt.Sprintf("%q is in the home folder, outside the project; use paths relative to the project folder, such as . or README.md", p)
	}
	if path.IsAbs(p) || (len(p) > 1 && p[1] == ':') {
		return "", fmt.Sprintf("%q is an absolute path; use a path relative to the project folder", p)
	}
	p = path.Clean(p)
	if p == ".." || strings.HasPrefix(p, "../") {
		return "", fmt.Sprintf("%q is outside the project folder; only files inside it can be read", p)
	}
	if why := denied(p); why != "" {
		return "", fmt.Sprintf("%s is off limits: %s", p, why)
	}
	return p, ""
}

// denied says why a clean relative path may not be read, or "".
func denied(p string) string {
	for _, part := range strings.Split(p, "/") {
		lower := strings.ToLower(part)
		switch lower {
		case ".harnesscore":
			return "it holds the harness's own sessions and settings"
		case ".git":
			return "git internals can hold credentials"
		case ".ssh", ".aws", ".gnupg", ".docker", ".kube", ".azure", ".config":
			return "it typically holds credentials"
		}
	}
	base := strings.ToLower(path.Base(p))
	switch {
	case base == ".env" || (strings.HasPrefix(base, ".env.") && !slices.Contains([]string{".env.example", ".env.sample", ".env.template"}, base)):
		return "environment files typically hold secrets"
	case strings.HasPrefix(base, "id_rsa"), strings.HasPrefix(base, "id_ecdsa"), strings.HasPrefix(base, "id_ed25519"), strings.HasPrefix(base, "id_dsa"):
		return "it looks like a private key"
	case slices.Contains([]string{".netrc", ".npmrc", ".pypirc", ".git-credentials", "credentials", "credentials.json", ".htpasswd"}, base):
		return "it typically holds credentials"
	}
	for _, ext := range []string{".pem", ".key", ".p12", ".pfx", ".jks", ".keystore", ".kdbx"} {
		if strings.HasSuffix(base, ext) {
			return "it looks like a key or certificate store"
		}
	}
	return ""
}

func refused(msg string) (tools.Result, error) { return tools.Result{Content: msg, IsError: true}, nil }

// openErr turns an os.Root error into what the model should see.
func openErr(p string, err error) (tools.Result, error) {
	switch {
	case errors.Is(err, fs.ErrNotExist):
		return refused(fmt.Sprintf("%s does not exist. Use list_dir to see what is in the project; paths are relative to the project folder.", p))
	case errors.Is(err, fs.ErrPermission):
		return refused(fmt.Sprintf("%s can't be read (permission denied)", p))
	default:
		// os.Root refuses paths and links that lead outside the folder.
		return refused(fmt.Sprintf("%s can't be read: it leads outside the project folder or isn't a regular file", p))
	}
}

type readIn struct {
	Path      string  `json:"path"`
	StartLine flexInt `json:"start_line"`
	MaxLines  flexInt `json:"max_lines"`
}

// flexInt is a whole number the model may also send as a string ("400"):
// small models often do, and for a read-only tool refusing the whole call
// over it helps no one. Anything else is still an error.
type flexInt int

func (n *flexInt) UnmarshalJSON(data []byte) error {
	s := strings.Trim(strings.TrimSpace(string(data)), `"`)
	if s == "" || s == "null" {
		*n = 0
		return nil
	}
	v, err := strconv.Atoi(s)
	if err != nil {
		return fmt.Errorf("want a whole number, got %s", data)
	}
	*n = flexInt(v)
	return nil
}

func (f *FS) readFile(_ context.Context, in readIn) (tools.Result, error) {
	p, msg := clean(in.Path)
	if msg != "" {
		return refused(msg)
	}
	st, err := f.root.Stat(p)
	if err != nil {
		return openErr(p, err)
	}
	if st.IsDir() {
		return refused(fmt.Sprintf("%s is a folder; use list_dir", p))
	}
	file, err := f.root.Open(p)
	if err != nil {
		return openErr(p, err)
	}
	defer file.Close()
	data, err := io.ReadAll(io.LimitReader(file, maxReadBytes+1))
	if err != nil {
		return openErr(p, err)
	}
	truncated := len(data) > maxReadBytes
	if truncated {
		data = data[:maxReadBytes]
	}
	if bytes.IndexByte(data, 0) >= 0 {
		return refused(fmt.Sprintf("%s is a binary file; only text files can be read", p))
	}

	start := max(int(in.StartLine), 1)
	n := int(in.MaxLines)
	if n <= 0 {
		n = defaultMaxLines
	}
	n = min(n, maxLines)
	lines := strings.Split(strings.TrimSuffix(string(data), "\n"), "\n")
	if len(data) == 0 {
		lines = nil
	}
	if start > len(lines) && len(lines) > 0 {
		return refused(fmt.Sprintf("%s has %d lines; start_line %d is past the end", p, len(lines), start))
	}
	end := min(start-1+n, len(lines))
	var b strings.Builder
	switch {
	case len(lines) == 0:
		fmt.Fprintf(&b, "%s is empty.", p)
	default:
		fmt.Fprintf(&b, "%s, lines %d-%d of %d", p, start, end, len(lines))
		if truncated {
			fmt.Fprintf(&b, " (only the first %d KB of the file were read)", maxReadBytes>>10)
		}
		b.WriteString(":\n")
		for i := start - 1; i < end; i++ {
			fmt.Fprintf(&b, "%d\t%s\n", i+1, lines[i])
		}
		if end < len(lines) {
			fmt.Fprintf(&b, "(more: call read_file with start_line %d)", end+1)
		}
	}
	return tools.Result{Content: b.String()}, nil
}

type listIn struct {
	Path string `json:"path"`
}

func (f *FS) listDir(_ context.Context, in listIn) (tools.Result, error) {
	p, msg := clean(in.Path)
	if msg != "" {
		return refused(msg)
	}
	entries, err := fs.ReadDir(f.root.FS(), p)
	if err != nil {
		if st, serr := f.root.Stat(p); serr == nil && !st.IsDir() {
			return refused(fmt.Sprintf("%s is a file; use read_file", p))
		}
		return openErr(p, err)
	}
	var b strings.Builder
	shown, hidden := 0, 0
	for _, e := range entries {
		if denied(path.Join(p, e.Name())) != "" {
			hidden++
			continue
		}
		if shown == maxListEntries {
			fmt.Fprintf(&b, "(%d more not shown)\n", len(entries)-shown-hidden)
			break
		}
		name := e.Name()
		if e.IsDir() {
			name += "/"
		}
		b.WriteString(name + "\n")
		shown++
	}
	if shown == 0 {
		fmt.Fprintf(&b, "%s has no files you can read.\n", p)
	}
	if hidden > 0 {
		fmt.Fprintf(&b, "(%d off-limits entries not shown)\n", hidden)
	}
	return tools.Result{Content: b.String()}, nil
}

type searchIn struct {
	Query string `json:"query"`
	Path  string `json:"path"`
}

func (f *FS) searchText(ctx context.Context, in searchIn) (tools.Result, error) {
	q := strings.ToLower(strings.TrimSpace(in.Query))
	if q == "" {
		return refused("query is empty; give the text to look for")
	}
	p, msg := clean(in.Path)
	if msg != "" {
		return refused(msg)
	}
	if _, err := f.root.Stat(p); err != nil {
		return openErr(p, err)
	}
	var matches []string
	more := false
	err := fs.WalkDir(f.root.FS(), p, func(name string, d fs.DirEntry, err error) error {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		if err != nil {
			return nil // unreadable entries are skipped
		}
		if denied(name) != "" {
			if d.IsDir() {
				return fs.SkipDir
			}
			return nil
		}
		if d.IsDir() || !d.Type().IsRegular() {
			return nil
		}
		if info, err := d.Info(); err != nil || info.Size() > maxSearchFile {
			return nil
		}
		found, stop := f.searchFile(name, q, maxMatches-len(matches))
		matches = append(matches, found...)
		if stop {
			more = true
			return fs.SkipAll
		}
		return nil
	})
	if err != nil {
		return tools.Result{}, err
	}
	if len(matches) == 0 {
		return tools.Result{Content: fmt.Sprintf("No lines containing %q.", in.Query)}, nil
	}
	out := strings.Join(matches, "\n")
	if more {
		out += fmt.Sprintf("\n(stopped at %d matches; narrow the query or the path)", maxMatches)
	}
	return tools.Result{Content: out}, nil
}

// searchFile returns up to limit matching lines of one text file, and
// whether it stopped because it hit the limit.
func (f *FS) searchFile(name, q string, limit int) ([]string, bool) {
	file, err := f.root.Open(name)
	if err != nil {
		return nil, false
	}
	defer file.Close()
	var out []string
	sc := bufio.NewScanner(file)
	sc.Buffer(make([]byte, 64<<10), maxSearchFile)
	for n := 1; sc.Scan(); n++ {
		line := sc.Bytes()
		if bytes.IndexByte(line, 0) >= 0 {
			return nil, false // binary
		}
		if !strings.Contains(strings.ToLower(string(line)), q) {
			continue
		}
		if len(out) == limit {
			return out, true
		}
		text := strings.TrimSpace(string(line))
		if r := []rune(text); len(r) > maxMatchLine {
			text = string(r[:maxMatchLine]) + "..."
		}
		out = append(out, fmt.Sprintf("%s:%d: %s", name, n, text))
	}
	return out, false
}
