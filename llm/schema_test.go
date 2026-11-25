package llm_test

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"github.com/santhosh-tekuri/jsonschema/v6"

	"github.com/harnesscore/harnesscore/llm"
	"github.com/harnesscore/harnesscore/schema"
)

const messageSchemaID = "https://github.com/harnesscore/harnesscore/schema/message.v1.json"

func compileMessageSchema(t *testing.T) *jsonschema.Schema {
	t.Helper()
	raw, err := schema.Read("message.v1.json")
	if err != nil {
		t.Fatal(err)
	}
	doc, err := jsonschema.UnmarshalJSON(bytes.NewReader(raw))
	if err != nil {
		t.Fatal(err)
	}
	c := jsonschema.NewCompiler()
	if err := c.AddResource(messageSchemaID, doc); err != nil {
		t.Fatal(err)
	}
	sch, err := c.Compile(messageSchemaID)
	if err != nil {
		t.Fatal(err)
	}
	return sch
}

func fixtures(t *testing.T, dir string) map[string][]byte {
	t.Helper()
	paths, err := filepath.Glob(filepath.Join("..", "schema", "testdata", dir, "*.json"))
	if err != nil {
		t.Fatal(err)
	}
	if len(paths) == 0 {
		t.Fatalf("no fixtures in %s", dir)
	}
	out := make(map[string][]byte, len(paths))
	for _, p := range paths {
		b, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		out[filepath.Base(p)] = bytes.TrimSpace(b)
	}
	return out
}

// Golden: every valid fixture passes the schema and llm.Message.Validate, and
// round-trips through the Go type byte for byte.
func TestMessageGoldenFixtures(t *testing.T) {
	sch := compileMessageSchema(t)
	for name, data := range fixtures(t, "message") {
		t.Run(name, func(t *testing.T) {
			inst, err := jsonschema.UnmarshalJSON(bytes.NewReader(data))
			if err != nil {
				t.Fatal(err)
			}
			if err := sch.Validate(inst); err != nil {
				t.Fatalf("schema rejects valid fixture: %v", err)
			}
			var m llm.Message
			if err := json.Unmarshal(data, &m); err != nil {
				t.Fatal(err)
			}
			if err := m.Validate(); err != nil {
				t.Fatalf("Validate rejects valid fixture: %v", err)
			}
			got, err := json.Marshal(m)
			if err != nil {
				t.Fatal(err)
			}
			if !bytes.Equal(got, data) {
				t.Errorf("round trip changed the JSON\n got: %s\nwant: %s", got, data)
			}
		})
	}
}

// Both layers must reject every invalid fixture: the schema (what non-Go
// clients check) and Validate (what the Go harness checks).
func TestMessageInvalidFixtures(t *testing.T) {
	sch := compileMessageSchema(t)
	for name, data := range fixtures(t, "message_invalid") {
		t.Run(name, func(t *testing.T) {
			inst, err := jsonschema.UnmarshalJSON(bytes.NewReader(data))
			if err != nil {
				t.Fatal(err)
			}
			if err := sch.Validate(inst); err == nil {
				t.Error("schema accepts invalid fixture")
			}
			var m llm.Message
			if err := json.Unmarshal(data, &m); err == nil {
				if err := m.Validate(); err == nil {
					t.Error("Validate accepts invalid fixture")
				}
			}
		})
	}
}
