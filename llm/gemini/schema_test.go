package gemini

import (
	"encoding/json"
	"reflect"
	"testing"
)

func TestSanitizeSchema(t *testing.T) {
	cases := []struct {
		name, in, want string
	}{
		{
			name: "drops keywords Gemini rejects, recursively",
			in: `{"$schema":"x","$id":"y","type":"object","additionalProperties":false,
				"properties":{"tags":{"type":"array","items":{"type":"string","additionalProperties":false,"examples":["a"]}},
				"meta":{"type":"object","properties":{"k":{"type":"string"}},"additionalProperties":true}}}`,
			want: `{"type":"object","properties":{"tags":{"type":"array","items":{"type":"string"}},
				"meta":{"type":"object","properties":{"k":{"type":"string"}}}}}`,
		},
		{
			name: "type list with null becomes nullable",
			in:   `{"type":"object","properties":{"due":{"type":["string","null"],"format":"date"}}}`,
			want: `{"type":"object","properties":{"due":{"type":"string","nullable":true,"format":"date"}}}`,
		},
		{
			name: "string const becomes enum, others dropped",
			in:   `{"type":"object","properties":{"kind":{"const":"issue"},"n":{"const":3}}}`,
			want: `{"type":"object","properties":{"kind":{"enum":["issue"]},"n":{}}}`,
		},
		{
			name: "required keeps only existing properties",
			in:   `{"type":"object","properties":{"a":{"type":"string"}},"required":["a","ghost"]}`,
			want: `{"type":"object","properties":{"a":{"type":"string"}},"required":["a"]}`,
		},
		{
			name: "required dropped when nothing remains",
			in:   `{"type":"object","properties":{"a":{"type":"string"}},"required":["ghost"]}`,
			want: `{"type":"object","properties":{"a":{"type":"string"}}}`,
		},
		{
			name: "anyOf is cleaned, $ref dropped",
			in:   `{"type":"object","properties":{"v":{"anyOf":[{"type":"string","$comment":"x"},{"$ref":"#/$defs/n"}]}},"$defs":{"n":{"type":"number"}}}`,
			want: `{"type":"object","properties":{"v":{"anyOf":[{"type":"string"},{}]}}}`,
		},
		{
			name: "keeps allowed constraints",
			in:   `{"type":"object","properties":{"q":{"type":"string","minLength":1,"maxLength":50,"pattern":"^a","description":"query","default":"a"},"n":{"type":"integer","minimum":1,"maximum":9}}}`,
			want: `{"type":"object","properties":{"q":{"type":"string","minLength":1,"maxLength":50,"pattern":"^a","description":"query","default":"a"},"n":{"type":"integer","minimum":1,"maximum":9}}}`,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := SanitizeSchema(json.RawMessage(tc.in))
			if err != nil {
				t.Fatal(err)
			}
			var want map[string]any
			if err := json.Unmarshal([]byte(tc.want), &want); err != nil {
				t.Fatal(err)
			}
			// Compare via JSON so []string vs []any doesn't matter.
			gb, _ := json.Marshal(got)
			var g map[string]any
			_ = json.Unmarshal(gb, &g)
			if !reflect.DeepEqual(g, want) {
				t.Errorf("got  %s\nwant %s", gb, tc.want)
			}
		})
	}
}

func TestSanitizeSchemaNoParameters(t *testing.T) {
	for _, in := range []string{``, `{"type":"object"}`, `{"type":"object","properties":{}}`, `{"type":"object","additionalProperties":false}`} {
		got, err := SanitizeSchema(json.RawMessage(in))
		if err != nil || got != nil {
			t.Errorf("%q -> %v, %v; want nil (no parameters)", in, got, err)
		}
	}
	if _, err := SanitizeSchema(json.RawMessage(`[1]`)); err == nil {
		t.Error("non-object schema accepted")
	}
}
