package schema

import (
	"bytes"
	"encoding/json"
	"io/fs"
	"regexp"
	"testing"

	"github.com/santhosh-tekuri/jsonschema/v6"
)

var fileName = regexp.MustCompile(`^[a-z_]+\.v[0-9]+\.json$`)

// Every embedded schema follows the naming and $id conventions and compiles
// as draft 2020-12.
func TestSchemasCompile(t *testing.T) {
	entries, err := fs.ReadDir(FS(), ".")
	if err != nil {
		t.Fatal(err)
	}
	if len(entries) == 0 {
		t.Fatal("no schemas embedded")
	}
	for _, e := range entries {
		name := e.Name()
		t.Run(name, func(t *testing.T) {
			if !fileName.MatchString(name) {
				t.Errorf("file name %q does not match <name>.v<major>.json", name)
			}
			raw, err := Read(name)
			if err != nil {
				t.Fatal(err)
			}
			var meta struct {
				Schema string `json:"$schema"`
				ID     string `json:"$id"`
			}
			if err := json.Unmarshal(raw, &meta); err != nil {
				t.Fatal(err)
			}
			wantID := "https://github.com/harnesscore/harnesscore/schema/" + name
			if meta.ID != wantID || meta.Schema != "https://json-schema.org/draft/2020-12/schema" {
				t.Errorf("$id=%q $schema=%q, want %q and draft 2020-12", meta.ID, meta.Schema, wantID)
			}
			doc, err := jsonschema.UnmarshalJSON(bytes.NewReader(raw))
			if err != nil {
				t.Fatal(err)
			}
			c := jsonschema.NewCompiler()
			if err := c.AddResource(meta.ID, doc); err != nil {
				t.Fatal(err)
			}
			if _, err := c.Compile(meta.ID); err != nil {
				t.Errorf("does not compile: %v", err)
			}
		})
	}
	if _, err := Read("missing.v1.json"); err == nil {
		t.Error("reading a missing schema succeeded")
	}
}
