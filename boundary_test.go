package ardvane

// Boundary checks (principle 2 and 9 of the plan): ardvane is a
// standalone project. It never imports, vendors or names a host product, and
// every third-party dependency is explicitly allowed, per package.
//
// These run as ordinary tests so `go test ./...` enforces them locally and in
// CI.

import (
	"bufio"
	"bytes"
	"go/ast"
	"go/parser"
	"go/token"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

const modulePath = "github.com/ardvane/ardvane"

// forbiddenNames must never appear in Go source, go.mod or import paths.
// Matching is case-insensitive. Documentation (Markdown) is not scanned.
var forbiddenNames = []string{
	"founderstack",
}

// allowedDeps lists every third-party import prefix the module may use, and
// which of our packages may import it. An empty slice means "any package".
// Adding an entry is a deliberate decision: keep core on the standard library
// plus golang.org/x/sync, and confine heavier dependencies to sub-packages.
var allowedDeps = map[string][]string{
	"golang.org/x/sync/": {},
	// Official MCP SDK (ADR-0002), confined to the MCP client package.
	"github.com/modelcontextprotocol/go-sdk/": {modulePath + "/tools/mcp"},
	// JSON Schema inference from Go types and validation of model replies
	// (ADR-0011). Already in the build through the MCP SDK, so no new module.
	"github.com/google/jsonschema-go/": {modulePath + "/llm/structured"},
}

// allowedTestDeps may only be imported from _test.go files. Production code
// importing one of these fails the check.
var allowedTestDeps = map[string][]string{
	// JSON Schema validation of golden fixtures (draft 2020-12).
	"github.com/santhosh-tekuri/jsonschema/v6/": {},
}

// thisFile is excluded from the name scan because it lists the names.
const thisFile = "boundary_test.go"

func TestNoForbiddenNamesInSource(t *testing.T) {
	err := filepath.WalkDir(".", func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			switch d.Name() {
			case ".git", "testdata", "node_modules":
				return filepath.SkipDir
			}
			return nil
		}
		if path == thisFile {
			return nil
		}
		if !strings.HasSuffix(path, ".go") && d.Name() != "go.mod" {
			return nil
		}
		data, err := os.ReadFile(path)
		if err != nil {
			return err
		}
		lower := bytes.ToLower(data)
		for _, name := range forbiddenNames {
			if bytes.Contains(lower, []byte(name)) {
				t.Errorf("%s mentions %q: ardvane must not reference a host product", path, name)
			}
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
}

func TestImportsStayWithinBoundary(t *testing.T) {
	std := stdPackages(t)

	// One line per package: "<pkg> <imports...> | <test imports...>".
	out := goList(t, "-f",
		`{{.ImportPath}}{{range .Imports}} {{.}}{{end}} |{{range .TestImports}} {{.}}{{end}}{{range .XTestImports}} {{.}}{{end}}`,
		"./...")

	for _, line := range strings.Split(strings.TrimSpace(out), "\n") {
		fields := strings.Fields(line)
		if len(fields) == 0 {
			continue
		}
		pkg, testOnly := fields[0], false
		for _, imp := range fields[1:] {
			if imp == "|" {
				testOnly = true
				continue
			}
			for _, name := range forbiddenNames {
				if strings.Contains(strings.ToLower(imp), name) {
					t.Errorf("%s imports %s: host products must never be imported", pkg, imp)
				}
			}
			if std[imp] || imp == modulePath || strings.HasPrefix(imp, modulePath+"/") {
				continue
			}
			if depAllowed(allowedDeps, pkg, imp) || (testOnly && depAllowed(allowedTestDeps, pkg, imp)) {
				continue
			}
			where := "allowedDeps"
			if testOnly {
				where = "allowedDeps or allowedTestDeps"
			}
			t.Errorf("%s imports %s, which is not in %s (boundary_test.go); add it deliberately or drop it", pkg, imp, where)
		}
	}
}

func depAllowed(rules map[string][]string, pkg, imp string) bool {
	for prefix, importers := range rules {
		if imp != strings.TrimSuffix(prefix, "/") && !strings.HasPrefix(imp, prefix) {
			continue
		}
		if len(importers) == 0 {
			return true
		}
		for _, allowed := range importers {
			if pkg == allowed || strings.HasPrefix(pkg, allowed+"/") {
				return true
			}
		}
	}
	return false
}

func TestDepAllowed(t *testing.T) {
	rules := map[string][]string{
		"golang.org/x/sync/":                      {},
		"github.com/modelcontextprotocol/go-sdk/": {modulePath + "/tools/mcp"},
	}
	cases := []struct {
		pkg, imp string
		want     bool
	}{
		{modulePath, "golang.org/x/sync/errgroup", true},
		{modulePath + "/tools/mcp", "github.com/modelcontextprotocol/go-sdk/mcp", true},
		{modulePath + "/tools/mcp/inner", "github.com/modelcontextprotocol/go-sdk/mcp", true},
		{modulePath + "/tools", "github.com/modelcontextprotocol/go-sdk/mcp", false},
		{modulePath + "/tools/mcpx", "github.com/modelcontextprotocol/go-sdk/mcp", false},
		{modulePath, "github.com/example/other", false},
		{modulePath, "golang.org/x/syncx", false},
	}
	for _, c := range cases {
		if got := depAllowed(rules, c.pkg, c.imp); got != c.want {
			t.Errorf("depAllowed(%q, %q) = %v, want %v", c.pkg, c.imp, got, c.want)
		}
	}
}

func stdPackages(t *testing.T) map[string]bool {
	t.Helper()
	std := map[string]bool{"C": true, "unsafe": true}
	sc := bufio.NewScanner(strings.NewReader(goList(t, "std")))
	for sc.Scan() {
		std[sc.Text()] = true
	}
	return std
}

func goList(t *testing.T, args ...string) string {
	t.Helper()
	goBin, err := exec.LookPath("go")
	if err != nil {
		t.Fatalf("go command not on PATH; the boundary import check needs it: %v", err)
	}
	cmd := exec.Command(goBin, append([]string{"list"}, args...)...)
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	out, err := cmd.Output()
	if err != nil {
		t.Fatalf("go list %v: %v\n%s", args, err, stderr.String())
	}
	return string(out)
}

// Principle 16: no global mutable state. Settings live on an Engine, agent
// or run, so tenants sharing a process can't affect each other. Exported
// package-level variables are forbidden, except sentinel errors (ErrX).
func TestNoExportedPackageVars(t *testing.T) {
	fset := token.NewFileSet()
	err := filepath.WalkDir(".", func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			switch d.Name() {
			case ".git", "testdata", "node_modules":
				return filepath.SkipDir
			}
			return nil
		}
		if !strings.HasSuffix(path, ".go") || strings.HasSuffix(path, "_test.go") {
			return nil
		}
		f, err := parser.ParseFile(fset, path, nil, parser.SkipObjectResolution)
		if err != nil {
			return err
		}
		for _, bad := range exportedVars(f) {
			t.Errorf("%s: exported package-level var %s (put settings on the Engine or options; only ErrX sentinels are allowed)", path, bad)
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
}

func exportedVars(f *ast.File) []string {
	var bad []string
	for _, decl := range f.Decls {
		gd, ok := decl.(*ast.GenDecl)
		if !ok || gd.Tok != token.VAR {
			continue
		}
		for _, spec := range gd.Specs {
			for _, name := range spec.(*ast.ValueSpec).Names {
				if name.IsExported() && !strings.HasPrefix(name.Name, "Err") {
					bad = append(bad, name.Name)
				}
			}
		}
	}
	return bad
}

func TestExportedVarsCheck(t *testing.T) {
	src := `package p
var ErrX = 1
var _ = 2
var internal = 3
var (
	Limit = 4
	ErrY = 5
)`
	f, err := parser.ParseFile(token.NewFileSet(), "p.go", src, 0)
	if err != nil {
		t.Fatal(err)
	}
	if got := exportedVars(f); len(got) != 1 || got[0] != "Limit" {
		t.Errorf("exportedVars = %v, want [Limit]", got)
	}
}
