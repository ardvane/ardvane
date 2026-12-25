package fstools_test

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/harnesscore/harnesscore/llm"
	"github.com/harnesscore/harnesscore/tools"
	"github.com/harnesscore/harnesscore/tools/fstools"
)

// project builds a sample project and returns its file tools.
func project(t *testing.T) (*fstools.FS, string) {
	t.Helper()
	dir := t.TempDir()
	files := map[string]string{
		"README.md":                    "# Demo\nThe order service.\n",
		"src/order.go":                 "package src\n\n// Ship sends an order.\nfunc Ship() {}\n",
		"src/deep/note.txt":            "nothing to see\n",
		".env":                         "API_KEY=test-key-not-real\n",
		".env.production":              "API_KEY=test-key-not-real\n",
		".env.example":                 "API_KEY=\n",
		".git/config":                  "[remote]\nurl = https://user:test-token-not-real@example.com\n",
		".harnesscore/sessions/x.json": "{}",
		"keys/id_ed25519":              "not a real key",
		"certs/server.pem":             "not a real cert",
		".ssh/known_hosts":             "example",
		"config/credentials.json":      "{}",
		"src/sneaky/.env":              "SECRET=test-secret-not-real",
	}
	for name, body := range files {
		full := filepath.Join(dir, name)
		if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(full, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(filepath.Join(dir, "logo.png"), []byte{0x89, 'P', 'N', 'G', 0, 1, 2}, 0o644); err != nil {
		t.Fatal(err)
	}
	f, err := fstools.New(dir)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { f.Close() })
	return f, dir
}

func call(t *testing.T, f *fstools.FS, name string, args any) tools.Result {
	t.Helper()
	raw, _ := json.Marshal(args)
	res, err := f.Call(context.Background(), tools.Request{Call: llm.ToolCall{ID: "c1", Name: name, Arguments: raw}})
	if err != nil {
		t.Fatalf("%s(%s): %v", name, raw, err)
	}
	return res
}

func TestToolsAreReadOnlyAndValid(t *testing.T) {
	f, _ := project(t)
	defs, err := f.List(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	var names []string
	for _, d := range defs {
		names = append(names, d.Name)
		if d.Risk != tools.RiskRead {
			t.Errorf("%s has risk %s, want read", d.Name, d.Risk)
		}
		var schema map[string]any
		if err := json.Unmarshal(d.InputSchema, &schema); err != nil {
			t.Errorf("%s schema: %v", d.Name, err)
		}
	}
	if strings.Join(names, ",") != "read_file,list_dir,search_text" {
		t.Errorf("tools %v", names)
	}
}

func TestReadFile(t *testing.T) {
	f, _ := project(t)
	res := call(t, f, "read_file", map[string]any{"path": "src/order.go"})
	if res.IsError || !strings.Contains(res.Content, "lines 1-4 of 4") || !strings.Contains(res.Content, "3\t// Ship sends an order.") {
		t.Errorf("%+v", res)
	}
	// Pieces of a long file.
	res = call(t, f, "read_file", map[string]any{"path": "src/order.go", "start_line": 3, "max_lines": 1})
	if !strings.Contains(res.Content, "lines 3-3 of 4") || !strings.Contains(res.Content, "start_line 4") {
		t.Errorf("%+v", res)
	}
	// Numbers sent as strings, as small models do, are accepted.
	res = call(t, f, "read_file", map[string]any{"path": "src/order.go", "start_line": "3", "max_lines": "1"})
	if res.IsError || !strings.Contains(res.Content, "lines 3-3 of 4") {
		t.Errorf("string numbers: %+v", res)
	}
	if res := call(t, f, "read_file", map[string]any{"path": "src/order.go", "max_lines": "many"}); !res.IsError || !strings.Contains(res.Content, "whole number") {
		t.Errorf("non-number: %+v", res)
	}
	res = call(t, f, "read_file", map[string]any{"path": "src/order.go", "start_line": 9})
	if !res.IsError || !strings.Contains(res.Content, "past the end") {
		t.Errorf("%+v", res)
	}
	for args, want := range map[string]string{
		`{"path":"missing.txt"}`: "does not exist",
		`{"path":"src"}`:         "is a folder",
		`{"path":"logo.png"}`:    "binary",
		`{"nope":1}`:             "do not match",
	} {
		res, _ := f.Call(context.Background(), tools.Request{Call: llm.ToolCall{ID: "c", Name: "read_file", Arguments: json.RawMessage(args)}})
		if !res.IsError || !strings.Contains(res.Content, want) {
			t.Errorf("%s: %+v, want %q", args, res, want)
		}
	}
}

func TestLongFilesAreCut(t *testing.T) {
	dir := t.TempDir()
	var b strings.Builder
	for i := range 3000 {
		fmt.Fprintf(&b, "line %d\n", i+1)
	}
	os.WriteFile(filepath.Join(dir, "long.txt"), []byte(b.String()), 0o644)
	f, _ := fstools.New(dir)
	defer f.Close()
	res := call(t, f, "read_file", map[string]any{"path": "long.txt", "max_lines": 999999})
	if !strings.Contains(res.Content, "lines 1-2000 of 3000") {
		t.Errorf("%.80s", res.Content)
	}
	big := strings.Repeat("x", 300<<10)
	os.WriteFile(filepath.Join(dir, "big.txt"), []byte(big), 0o644)
	res = call(t, f, "read_file", map[string]any{"path": "big.txt"})
	if !strings.Contains(res.Content, "only the first 256 KB") || len(res.Content) > 270<<10 {
		t.Errorf("big file: %d bytes", len(res.Content))
	}
}

func TestPathsCantLeaveTheProject(t *testing.T) {
	f, dir := project(t)
	outside := filepath.Join(t.TempDir(), "outside.txt")
	os.WriteFile(outside, []byte("secret outside"), 0o644)
	if err := os.Symlink(outside, filepath.Join(dir, "link-out")); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink("src/order.go", filepath.Join(dir, "link-in")); err != nil {
		t.Fatal(err)
	}
	for _, p := range []string{"../outside.txt", "src/../../outside.txt", outside, "/etc/passwd", `C:\Windows\win.ini`, "link-out", "~", "~/.bashrc"} {
		res := call(t, f, "read_file", map[string]any{"path": p})
		if !res.IsError || strings.Contains(res.Content, "secret outside") {
			t.Errorf("read_file(%q) = %+v", p, res)
		}
	}
	// Caught before os.Root, with a message that says what to do.
	if res := call(t, f, "read_file", map[string]any{"path": "src/../../outside.txt"}); !strings.Contains(res.Content, "only files inside it can be read") {
		t.Errorf("%+v", res)
	}
	if res := call(t, f, "read_file", map[string]any{"path": "link-in"}); res.IsError {
		t.Errorf("a link inside the project was refused: %+v", res)
	}
	if res := call(t, f, "list_dir", map[string]any{"path": "~/"}); !res.IsError || !strings.Contains(res.Content, "home folder") {
		t.Errorf("list_dir(~/) = %+v", res)
	}
	if res := call(t, f, "read_file", map[string]any{"path": "LICENSE.txt"}); !strings.Contains(res.Content, "Use list_dir") {
		t.Errorf("a missing file doesn't say what to do: %+v", res)
	}
	if res := call(t, f, "list_dir", map[string]any{"path": ".."}); !res.IsError {
		t.Errorf("list_dir(..) = %+v", res)
	}
}

func TestSecretsAndHarnessFilesAreOffLimits(t *testing.T) {
	f, _ := project(t)
	for _, p := range []string{".env", ".env.production", "src/sneaky/.env", ".git/config", ".harnesscore/sessions/x.json",
		"keys/id_ed25519", "certs/server.pem", ".ssh/known_hosts", "config/credentials.json", "./.env", "src/../.env", ".GIT/config"} {
		res := call(t, f, "read_file", map[string]any{"path": p})
		if !res.IsError || !strings.Contains(res.Content, "off limits") {
			t.Errorf("read_file(%q) = %+v", p, res)
		}
	}
	if res := call(t, f, "read_file", map[string]any{"path": ".env.example"}); res.IsError {
		t.Errorf("an example env file was refused: %+v", res)
	}
	// Listing doesn't show them, and searching doesn't look inside them.
	res := call(t, f, "list_dir", map[string]any{})
	for _, hidden := range []string{".env\n", ".git/", ".harnesscore/", ".ssh/", ".env.production"} {
		if strings.Contains(res.Content, hidden) {
			t.Errorf("list_dir shows %q:\n%s", hidden, res.Content)
		}
	}
	if !strings.Contains(res.Content, "README.md") || !strings.Contains(res.Content, "src/") || !strings.Contains(res.Content, "off-limits entries not shown") {
		t.Errorf("list_dir:\n%s", res.Content)
	}
	res = call(t, f, "search_text", map[string]any{"query": "not-real"})
	if strings.Contains(res.Content, "test-key-not-real") || strings.Contains(res.Content, "test-token-not-real") || strings.Contains(res.Content, "test-secret-not-real") {
		t.Errorf("search found a secret:\n%s", res.Content)
	}
}

func TestListDir(t *testing.T) {
	f, _ := project(t)
	res := call(t, f, "list_dir", map[string]any{"path": "src"})
	if res.IsError || res.Content != "deep/\norder.go\nsneaky/\n" {
		t.Errorf("%q", res.Content)
	}
	if res := call(t, f, "list_dir", map[string]any{"path": "README.md"}); !res.IsError || !strings.Contains(res.Content, "use read_file") {
		t.Errorf("%+v", res)
	}
	if res := call(t, f, "list_dir", map[string]any{"path": "nope"}); !res.IsError {
		t.Errorf("%+v", res)
	}
}

func TestSearchText(t *testing.T) {
	f, _ := project(t)
	res := call(t, f, "search_text", map[string]any{"query": "ORDER"})
	if res.IsError || !strings.Contains(res.Content, "README.md:2: The order service.") || !strings.Contains(res.Content, "src/order.go:3: // Ship sends an order.") {
		t.Errorf("%s", res.Content)
	}
	res = call(t, f, "search_text", map[string]any{"query": "order", "path": "src"})
	if strings.Contains(res.Content, "README") {
		t.Errorf("searched outside the path: %s", res.Content)
	}
	if res := call(t, f, "search_text", map[string]any{"query": "zzz-none"}); res.IsError || !strings.Contains(res.Content, "No lines") {
		t.Errorf("%+v", res)
	}
	if res := call(t, f, "search_text", map[string]any{"query": "  "}); !res.IsError {
		t.Errorf("empty query accepted")
	}

	// Stops at 100 matches and says so.
	dir := t.TempDir()
	os.WriteFile(filepath.Join(dir, "many.txt"), []byte(strings.Repeat("hit\n", 150)), 0o644)
	f2, _ := fstools.New(dir)
	defer f2.Close()
	res = call(t, f2, "search_text", map[string]any{"query": "hit"})
	if got := strings.Count(res.Content, "many.txt:"); got != 100 || !strings.Contains(res.Content, "stopped at 100") {
		t.Errorf("%d matches", got)
	}
}

func TestNewNeedsADirectory(t *testing.T) {
	if _, err := fstools.New(filepath.Join(t.TempDir(), "missing")); err == nil {
		t.Error("New on a missing directory succeeded")
	}
}
