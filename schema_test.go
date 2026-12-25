package harnesscore_test

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/santhosh-tekuri/jsonschema/v6"

	"github.com/harnesscore/harnesscore"
	"github.com/harnesscore/harnesscore/llm"
	"github.com/harnesscore/harnesscore/llm/llmtest"
	"github.com/harnesscore/harnesscore/schema"
	"github.com/harnesscore/harnesscore/store/memstore"
)

const schemaBase = "https://github.com/harnesscore/harnesscore/schema/"

// compileSchema compiles one schema with every embedded schema available,
// so cross-file references resolve offline.
func compileSchema(t *testing.T, name string) *jsonschema.Schema {
	t.Helper()
	c := jsonschema.NewCompiler()
	entries, err := fs.ReadDir(schema.FS(), ".")
	if err != nil {
		t.Fatal(err)
	}
	for _, e := range entries {
		raw, err := schema.Read(e.Name())
		if err != nil {
			t.Fatal(err)
		}
		doc, err := jsonschema.UnmarshalJSON(bytes.NewReader(raw))
		if err != nil {
			t.Fatal(err)
		}
		if err := c.AddResource(schemaBase+e.Name(), doc); err != nil {
			t.Fatal(err)
		}
	}
	sch, err := c.Compile(schemaBase + name)
	if err != nil {
		t.Fatal(err)
	}
	return sch
}

func validate(t *testing.T, sch *jsonschema.Schema, data []byte) error {
	t.Helper()
	inst, err := jsonschema.UnmarshalJSON(bytes.NewReader(data))
	if err != nil {
		t.Fatal(err)
	}
	return sch.Validate(inst)
}

func fixtures(t *testing.T, dir string) map[string][]byte {
	t.Helper()
	paths, err := filepath.Glob(filepath.Join("schema", "testdata", dir, "*.json"))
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

// Golden: valid fixtures pass the schema and round-trip through the Go type
// byte for byte; invalid ones fail the schema.
func TestGoldenFixtures(t *testing.T) {
	cases := []struct {
		schema, dir string
		newValue    func() any
	}{
		{"checkpoint.v1.json", "checkpoint", func() any { return new(harnesscore.Checkpoint) }},
		{"journal_entry.v1.json", "journal_entry", func() any { return new(harnesscore.Entry) }},
		{"event.v1.json", "event", func() any { return new(harnesscore.Event) }},
	}
	for _, c := range cases {
		sch := compileSchema(t, c.schema)
		for name, data := range fixtures(t, c.dir) {
			t.Run(c.dir+"/"+name, func(t *testing.T) {
				if err := validate(t, sch, data); err != nil {
					t.Fatalf("schema rejects valid fixture: %v", err)
				}
				v := c.newValue()
				if err := json.Unmarshal(data, v); err != nil {
					t.Fatal(err)
				}
				got, err := json.Marshal(v)
				if err != nil {
					t.Fatal(err)
				}
				if !bytes.Equal(got, data) {
					t.Errorf("round trip changed the JSON\n got: %s\nwant: %s", got, data)
				}
			})
		}
		for name, data := range fixtures(t, c.dir+"_invalid") {
			t.Run(c.dir+"_invalid/"+name, func(t *testing.T) {
				if validate(t, sch, data) == nil {
					t.Error("schema accepts invalid fixture")
				}
			})
		}
	}
}

// What the engine really writes matches the schemas: checkpoints, journal
// entries and events from a run with a tool call, a retry and a failure.
func TestEngineOutputMatchesSchemas(t *testing.T) {
	store := memstore.New()
	rec := &recorder{}
	ct := newCounterTools(t)
	rate := &llm.Error{Provider: "fake", Kind: llm.ErrRateLimit, Status: 429}
	client := llmtest.NewScripted(
		llmtest.Fail(rate),
		withUsage(llmtest.Reply(llm.TextPart("Checking."), call("c1", "get_order", `{"order_id":42}`), call("c2", "nope", `{}`)), "m", 5, 3),
		withUsage(text("Shipped."), "m", 9, 2),
	)
	e := newEngine(t, client, store, harnesscore.WithEvents(rec), harnesscore.WithPricing(llm.PriceTable{"m": {InputPerMTok: 1, OutputPerMTok: 2}}))
	st, err := e.Run(context.Background(), harnesscore.RunSpec{Model: "m", System: "sys", Input: "x", Tools: ct.src, Tenant: "t", MaxTokens: 100})
	if err != nil {
		t.Fatal(err)
	}
	failed, _ := newEngine(t, llmtest.NewScripted(), store, harnesscore.WithEvents(rec)).Run(context.Background(), harnesscore.RunSpec{Model: "m", Input: "x"})

	cpSchema := compileSchema(t, "checkpoint.v1.json")
	for _, id := range []string{st.RunID, failed.RunID} {
		b, _ := json.Marshal(load(t, store, id))
		if err := validate(t, cpSchema, b); err != nil {
			t.Errorf("checkpoint %s: %v\n%s", id, err, b)
		}
	}
	jSchema := compileSchema(t, "journal_entry.v1.json")
	for seq := range st.Seq {
		ent, found, err := store.Get(context.Background(), st.RunID, seq)
		if err != nil || !found {
			continue // c2 was refused, so it has no entry
		}
		b, _ := json.Marshal(ent)
		if err := validate(t, jSchema, b); err != nil {
			t.Errorf("journal entry %d: %v\n%s", seq, err, b)
		}
	}
	evSchema := compileSchema(t, "event.v1.json")
	for _, ev := range rec.all() {
		b, _ := json.Marshal(ev)
		if err := validate(t, evSchema, b); err != nil {
			t.Errorf("event %s: %v\n%s", ev.Type, err, b)
		}
	}
	if len(rec.all()) < 8 {
		t.Errorf("only %d events", len(rec.all()))
	}
}

// The approval and in-doubt paths also write schema-valid records.
func TestApprovalAndInDoubtOutputMatchesSchemas(t *testing.T) {
	ctx := context.Background()
	rec := &recorder{}
	cpSchema := compileSchema(t, "checkpoint.v1.json")
	jSchema := compileSchema(t, "journal_entry.v1.json")
	evSchema := compileSchema(t, "event.v1.json")
	checkRun := func(store harnesscore.Store, runID string) {
		t.Helper()
		cp := load(t, store, runID)
		b, _ := json.Marshal(cp)
		if err := validate(t, cpSchema, b); err != nil {
			t.Errorf("checkpoint: %v\n%s", err, b)
		}
		for seq := range cp.State.Seq + 1 {
			if ent, found, _ := store.Get(ctx, runID, seq); found {
				b, _ := json.Marshal(ent)
				if err := validate(t, jSchema, b); err != nil {
					t.Errorf("journal %d: %v\n%s", seq, err, b)
				}
			}
		}
	}

	// Suspended, then one call rejected and one approved.
	store := memstore.New()
	p := newPayTools(t, false)
	e := newEngine(t, llmtest.NewScripted(llmtest.Reply(call("c1", "refund", `{}`), call("c2", "refund", `{}`)), text("done")), store,
		harnesscore.WithApprover(&countingApprover{verdict: harnesscore.VerdictPending}), harnesscore.WithEvents(rec))
	if _, err := e.Run(ctx, harnesscore.RunSpec{RunID: "run-a", Model: "m", Input: "x", Tools: p.src}); !errors.Is(err, harnesscore.ErrSuspended) {
		t.Fatal(err)
	}
	checkRun(store, "run-a")
	_ = e.Decide(ctx, "run-a", "c1", harnesscore.Decision{Verdict: harnesscore.VerdictReject, Reason: "no", By: "m"})
	_ = e.Decide(ctx, "run-a", "c2", harnesscore.Decision{Verdict: harnesscore.VerdictApprove})
	if _, err := e.Resume(ctx, "run-a", p.src); err != nil {
		t.Fatal(err)
	}
	checkRun(store, "run-a")

	// In doubt after a crash mid-call.
	crashStore, pay, runID := crashMidPay(t, false)
	if ent, _, _ := crashStore.Get(ctx, runID, 1); ent.Pending {
		b, _ := json.Marshal(ent)
		if err := validate(t, jSchema, b); err != nil {
			t.Errorf("pending entry: %v\n%s", err, b)
		}
	}
	if _, err := newEngine(t, llmtest.NewScripted(text("unsure")), crashStore, harnesscore.WithEvents(rec)).Resume(ctx, runID, pay.src); err != nil {
		t.Fatal(err)
	}
	checkRun(crashStore, runID)

	seen := map[harnesscore.EventType]bool{}
	for _, ev := range rec.all() {
		seen[ev.Type] = true
		b, _ := json.Marshal(ev)
		if err := validate(t, evSchema, b); err != nil {
			t.Errorf("event %s: %v\n%s", ev.Type, err, b)
		}
	}
	for _, want := range []harnesscore.EventType{harnesscore.EventApprovalRequested, harnesscore.EventApprovalDecided, harnesscore.EventRunSuspended, harnesscore.EventToolCall} {
		if !seen[want] {
			t.Errorf("no %s event was checked", want)
		}
	}
}

func TestAgentStagesAndBudgetOutputMatchesSchemas(t *testing.T) {
	ctx := context.Background()
	rec := &recorder{}
	cpSchema := compileSchema(t, "checkpoint.v1.json")
	evSchema := compileSchema(t, "event.v1.json")
	ct := newCounterTools(t)
	v := harnesscore.ValidatorFunc(func(_ context.Context, req harnesscore.ValidationRequest) (harnesscore.Validation, error) {
		return harnesscore.Validation{OK: req.Fixes > 0, Feedback: "again"}, nil
	})
	same := func(id string) llmtest.Step { return llmtest.Reply(call(id, "get_order", `{}`)) }
	client := llmtest.NewScripted(text("plan"), same("a"), same("b"), same("c"), text("raw"), text("report"), text("raw 2"),
		withUsage(text("report 2"), "m", 500, 500))
	store := memstore.New()
	e := newEngine(t, client, store, harnesscore.WithEvents(rec), harnesscore.WithValidator(v))
	_, err := e.Run(ctx, harnesscore.RunSpec{
		RunID: "run-s", Model: "m", Input: "x", Tools: ct.src, PlanPrompt: "plan", ReportPrompt: "report",
		Budget: harnesscore.Budget{Tokens: 900, WallTime: time.Hour, ToolCalls: 10},
	})
	if err != nil {
		t.Fatal(err)
	}
	b, _ := json.Marshal(load(t, store, "run-s"))
	if err := validate(t, cpSchema, b); err != nil {
		t.Errorf("checkpoint: %v\n%s", err, b)
	}
	for _, s := range []string{`"stage":"report"`, `"plan":"plan"`, `"fixes":1`, `"tool_calls":3`, `"wall_time_ms":3600000`} {
		if !bytes.Contains(b, []byte(s)) {
			t.Errorf("checkpoint has no %s: %s", s, b)
		}
	}
	seen := map[harnesscore.EventType]bool{}
	for _, ev := range rec.all() {
		seen[ev.Type] = true
		b, _ := json.Marshal(ev)
		if err := validate(t, evSchema, b); err != nil {
			t.Errorf("event %s: %v\n%s", ev.Type, err, b)
		}
	}
	for _, want := range []harnesscore.EventType{harnesscore.EventStageStarted, harnesscore.EventValidated, harnesscore.EventStuckWarning} {
		if !seen[want] {
			t.Errorf("no %s event was checked", want)
		}
	}

	// A budget failure.
	client = llmtest.NewScripted(withUsage(same("d"), "m", 1000, 0), text("never asked"))
	_, err = newEngine(t, client, store).Run(ctx, harnesscore.RunSpec{RunID: "run-b", Model: "m", Input: "x", Tools: ct.src, Budget: harnesscore.Budget{Tokens: 10}})
	failKind(t, err, harnesscore.FailBudget)
	b, _ = json.Marshal(load(t, store, "run-b"))
	if err := validate(t, cpSchema, b); err != nil {
		t.Errorf("budget checkpoint: %v\n%s", err, b)
	}
}
