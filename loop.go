package harnesscore

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"time"

	"github.com/harnesscore/harnesscore/llm"
	"github.com/harnesscore/harnesscore/tools"
)

// run is one Run or Resume call in progress.
type run struct {
	e        *Engine
	st       State
	version  int // version of the last saved checkpoint
	src      tools.Source
	started  time.Time
	offered  []tools.Def
	llmTools []llm.Tool
	risk     map[string]tools.Risk
}

func (r *run) loop(ctx context.Context) (State, error) {
	if err := r.listTools(ctx); err != nil {
		return r.stop(ctx, err)
	}
	for {
		if ctx.Err() != nil {
			return r.cancelled(ctx)
		}
		// Tool calls the model asked for and that have no results yet. After
		// a crash, a run resumes here; the journal keeps finished calls from
		// running twice.
		if calls := r.pendingCalls(); len(calls) > 0 {
			fault := r.toolStep(ctx, calls)
			// Save before acting on a fault: the results are what happened.
			if err := r.save(ctx); err != nil {
				return r.stop(ctx, err)
			}
			if fault != nil {
				return r.fail(ctx, fault)
			}
			continue
		}
		if r.st.Turns >= r.st.MaxTurns {
			return r.fail(ctx, &RunError{Kind: FailMaxTurns, Message: fmt.Sprintf("reached the limit of %d turns", r.st.MaxTurns)})
		}
		resp, err := r.modelStep(ctx)
		if err != nil {
			return r.stop(ctx, err)
		}
		if len(resp.Message.ToolCalls()) == 0 {
			// The final reply is saved with the run's outcome, in one
			// checkpoint. A crash before that replays the reply from the
			// journal and decides again.
			switch resp.StopReason {
			case llm.StopEndTurn:
				return r.complete(ctx, resp.Message.Text())
			case llm.StopMaxTokens:
				return r.fail(ctx, &RunError{Kind: FailTruncated, Message: "the final reply was cut off at max_tokens; raise MaxTokens"})
			case llm.StopRefusal:
				return r.fail(ctx, &RunError{Kind: FailRefusal, Message: "the model declined, or the provider filtered the reply"})
			default:
				return r.fail(ctx, &RunError{Kind: FailUnexpectedStop, Message: fmt.Sprintf("the model stopped with %q and no tool calls", resp.StopReason)})
			}
		}
		if err := r.save(ctx); err != nil {
			return r.stop(ctx, err)
		}
	}
}

// pendingCalls returns the tool calls of the last message if it is the
// model's and has not been answered.
func (r *run) pendingCalls() []llm.ToolCall {
	if n := len(r.st.Messages); n > 0 && r.st.Messages[n-1].Role == llm.RoleAssistant {
		return r.st.Messages[n-1].ToolCalls()
	}
	return nil
}

// stop ends the run after err: cancelled if the context ended, failed for
// a *RunError, otherwise left running (resumable) and err returned.
func (r *run) stop(ctx context.Context, err error) (State, error) {
	if ctx.Err() != nil {
		return r.cancelled(ctx)
	}
	var re *RunError
	if errors.As(err, &re) {
		return r.fail(ctx, re)
	}
	r.e.logger.ErrorContext(ctx, "harnesscore: run stopped", "run_id", r.st.RunID, "tenant", r.st.Tenant, "error", err)
	return r.st, err
}

func (r *run) listTools(ctx context.Context) error {
	if r.src == nil {
		return nil
	}
	defs, err := r.src.List(ctx)
	if err != nil {
		return &RunError{Kind: FailTools, Message: fmt.Sprintf("listing tools: %v", err)}
	}
	r.risk = make(map[string]tools.Risk, len(defs))
	for _, d := range defs {
		if err := tools.ValidateName(d.Name); err != nil {
			return &RunError{Kind: FailTools, Message: err.Error()}
		}
		r.offered = append(r.offered, d)
		r.llmTools = append(r.llmTools, d.LLM())
		r.risk[d.Name] = d.Risk.Effective()
	}
	check := llm.Request{Model: r.st.Model, Messages: []llm.Message{llm.UserText("-")}, Tools: r.llmTools}
	if err := check.Validate(); err != nil {
		return &RunError{Kind: FailTools, Message: err.Error()}
	}
	return nil
}

// modelStep makes (or replays) one model call and records it in the state.
func (r *run) modelStep(ctx context.Context) (llm.Response, error) {
	req := llm.Request{
		Model: r.st.Model, System: r.st.System, Messages: r.st.Messages,
		Tools: r.llmTools, MaxTokens: r.st.MaxTokens,
	}
	fp, err := llmFingerprint(req)
	if err != nil {
		return llm.Response{}, err
	}
	seq := r.st.Seq
	start := time.Now()
	span := Span{ID: fmt.Sprintf("llm-%d", seq), ParentID: r.st.RunID, Start: start.UTC()}

	var resp llm.Response
	info := &LLMInfo{Seq: seq, Model: r.st.Model}
	ent, found, err := r.e.store.Get(ctx, r.st.RunID, seq)
	switch {
	case err != nil:
		return llm.Response{}, &RunError{Kind: FailStore, Message: fmt.Sprintf("reading journal entry %d: %v", seq, err)}
	case found:
		if ent.Kind != EntryLLMCall || ent.LLM == nil || ent.Fingerprint != fp {
			return llm.Response{}, &RunError{Kind: FailJournalMismatch, Message: fmt.Sprintf(
				"journal entry %d does not match the model request this run would send now (were the tools, model or messages changed?)", seq)}
		}
		resp = *ent.LLM
		info.Replayed = true
	default:
		release, err := r.e.limiter.Acquire(ctx, r.st.Tenant, LimitLLMCall)
		if err != nil {
			return llm.Response{}, context.Cause(ctx)
		}
		var attempts int
		resp, attempts, err = r.chat(ctx, req)
		release()
		info.Attempts = attempts
		if err != nil {
			info.Error = err.Error()
			span.DurationMS = time.Since(start).Milliseconds()
			r.emit(Event{Type: EventLLMCall, Span: &span, LLM: info})
			if ctx.Err() != nil {
				return llm.Response{}, context.Cause(ctx)
			}
			return llm.Response{}, &RunError{Kind: FailModel, ModelErrorKind: llm.KindOf(err), Message: err.Error()}
		}
		// Journal before the reply is used.
		e := Entry{
			SchemaVersion: JournalSchemaVersion, RunID: r.st.RunID, Seq: seq, Kind: EntryLLMCall,
			Fingerprint: fp, Time: span.Start, DurationMS: time.Since(start).Milliseconds(), LLM: &resp,
		}
		if err := r.put(ctx, e); err != nil {
			return llm.Response{}, &RunError{Kind: FailStore, Message: err.Error()}
		}
	}

	next := llm.Request{Model: r.st.Model, Messages: append(r.st.Messages[:len(r.st.Messages):len(r.st.Messages)], resp.Message), Tools: r.llmTools}
	if resp.Message.Role != llm.RoleAssistant {
		return llm.Response{}, &RunError{Kind: FailInvalidResponse, Message: fmt.Sprintf("reply has role %q, want assistant", resp.Message.Role)}
	}
	if err := next.Validate(); err != nil {
		return llm.Response{}, &RunError{Kind: FailInvalidResponse, Message: err.Error()}
	}

	r.st.Messages = next.Messages
	r.st.Turns++
	r.st.Seq++
	r.st.Usage = r.st.Usage.Add(resp.Usage)
	if cost, ok := r.e.pricing.Cost(resp.Model, resp.Usage); ok {
		r.st.CostUSD += cost
		info.CostUSD = &cost
	} else {
		r.st.CostUnknown = true
	}
	if resp.Model != "" {
		info.Model = resp.Model
	}
	info.StopReason, info.Usage = resp.StopReason, resp.Usage
	span.DurationMS = time.Since(start).Milliseconds()
	r.emit(Event{Type: EventLLMCall, Span: &span, LLM: info})
	return resp, nil
}

// chat calls the model, retrying under the engine's policy. It returns
// how many provider calls it made.
func (r *run) chat(ctx context.Context, req llm.Request) (llm.Response, int, error) {
	p := r.e.retry
	for attempt := 1; ; attempt++ {
		resp, err := r.e.client.Chat(ctx, req)
		if err == nil {
			return resp, attempt, nil
		}
		if ctx.Err() != nil || attempt >= p.MaxAttempts || r.st.RetriesUsed >= p.Budget {
			return llm.Response{}, attempt, err
		}
		wait, ok := p.delay(attempt, err)
		if !ok {
			return llm.Response{}, attempt, err
		}
		r.st.RetriesUsed++
		r.e.logger.WarnContext(ctx, "harnesscore: retrying model call", "run_id", r.st.RunID, "attempt", attempt, "wait", wait, "error", err)
		if sleep(ctx, wait) != nil {
			return llm.Response{}, attempt, err
		}
	}
}

// toolStep runs one turn's tool calls and appends their results. Each call
// is journaled as soon as it returns, so a crash mid-batch never repeats
// a finished call. The returned error, if any, should fail the run after
// the results are saved.
func (r *run) toolStep(ctx context.Context, calls []llm.ToolCall) *RunError {
	base := r.st.Seq
	seqOf := make(map[string]int, len(calls))
	for i, c := range calls {
		seqOf[c.ID] = base + i
	}
	var (
		mu       sync.Mutex
		replayed = make(map[string]bool)
		fault    *RunError
	)
	setFault := func(re *RunError) {
		mu.Lock()
		defer mu.Unlock()
		if fault == nil {
			fault = re
		}
	}

	journal := func(next tools.CallFunc) tools.CallFunc {
		return func(cctx context.Context, req tools.Request) (tools.Result, error) {
			seq := seqOf[req.Call.ID]
			fp := toolFingerprint(req.Call.Name, req.Call.Arguments)
			ent, found, err := r.e.store.Get(cctx, r.st.RunID, seq)
			if err != nil {
				// Unknown whether it ran before: don't run it again.
				setFault(&RunError{Kind: FailStore, Message: fmt.Sprintf("reading journal entry %d: %v", seq, err)})
				return tools.Result{}, err
			}
			if found {
				if ent.Kind != EntryToolCall || ent.Tool == nil || ent.Fingerprint != fp {
					re := &RunError{Kind: FailJournalMismatch, Message: fmt.Sprintf(
						"journal entry %d does not match tool call %s with these arguments", seq, req.Call.Name)}
					setFault(re)
					return tools.Result{}, re
				}
				mu.Lock()
				replayed[req.Call.ID] = true
				mu.Unlock()
				if ent.Tool.Error != "" {
					return tools.Result{}, errors.New(ent.Tool.Error)
				}
				return tools.Result{Content: ent.Tool.Content, IsError: ent.Tool.IsError}, nil
			}
			start := time.Now()
			res, err := next(cctx, req)
			if err != nil && cctx.Err() != nil {
				return res, err // stopped, not finished: nothing to record
			}
			te := &ToolEntry{CallID: req.Call.ID, Name: req.Call.Name, Content: res.Content, IsError: res.IsError}
			if err != nil {
				te.Error = err.Error()
			}
			e := Entry{
				SchemaVersion: JournalSchemaVersion, RunID: r.st.RunID, Seq: seq, Kind: EntryToolCall,
				Fingerprint: fp, Time: start.UTC(), DurationMS: time.Since(start).Milliseconds(), Tool: te,
			}
			if perr := r.put(cctx, e); perr != nil {
				setFault(&RunError{Kind: FailStore, Message: perr.Error()})
			}
			return res, err
		}
	}
	limit := func(next tools.CallFunc) tools.CallFunc {
		return func(cctx context.Context, req tools.Request) (tools.Result, error) {
			release, err := r.e.limiter.Acquire(cctx, r.st.Tenant, LimitToolCall)
			if err != nil {
				return tools.Result{}, err
			}
			defer release()
			return next(cctx, req)
		}
	}

	src := r.src
	if src == nil {
		src = emptySource{}
	}
	ics := append([]tools.Interceptor{journal, limit}, r.e.interceptors...)
	outcomes := tools.NewExecutor(src, tools.WithInterceptors(ics...)).Run(ctx, r.offered, calls)

	parts := make([]llm.Part, 0, len(outcomes))
	for _, o := range outcomes {
		parts = append(parts, llm.ToolResultPart(o.Result))
		seq := seqOf[o.Call.ID]
		info := &ToolInfo{
			Seq: seq, CallID: o.Call.ID, Name: o.Call.Name, Risk: r.risk[o.Call.Name],
			IsError: o.Result.IsError, Replayed: replayed[o.Call.ID],
		}
		if o.Err != nil {
			info.Error = o.Err.Error()
		}
		end := time.Now()
		r.emit(Event{Type: EventToolCall, Tool: info, Span: &Span{
			ID: fmt.Sprintf("tool-%d", seq), ParentID: r.st.RunID,
			Start: end.Add(-o.Duration).UTC(), DurationMS: o.Duration.Milliseconds(),
		}})
	}
	r.st.Messages = append(r.st.Messages, llm.Message{Role: llm.RoleTool, Parts: parts})
	r.st.Seq += len(calls)
	return fault
}

func (r *run) complete(ctx context.Context, output string) (State, error) {
	r.st.Status, r.st.Output = StatusCompleted, output
	if err := r.save(ctx); err != nil {
		return r.st, err
	}
	r.end(EventRunCompleted)
	return r.st, nil
}

// fail marks the run failed, stores and logs the error, and publishes it.
func (r *run) fail(ctx context.Context, re *RunError) (State, error) {
	r.st.Status, r.st.Error = StatusFailed, re
	r.e.logger.ErrorContext(ctx, "harnesscore: run failed", "run_id", r.st.RunID, "tenant", r.st.Tenant,
		"kind", re.Kind, "error", re.Message)
	if err := r.save(ctx); err != nil {
		r.e.logger.ErrorContext(ctx, "harnesscore: could not store run failure", "run_id", r.st.RunID, "error", err)
	}
	r.end(EventRunFailed)
	return r.st, re
}

func (r *run) cancelled(ctx context.Context) (State, error) {
	r.st.Status = StatusCancelled
	if err := r.save(ctx); err != nil {
		r.e.logger.ErrorContext(ctx, "harnesscore: could not store cancellation", "run_id", r.st.RunID, "error", err)
	}
	r.end(EventRunCancelled)
	return r.st, context.Cause(ctx)
}

func (r *run) end(t EventType) {
	r.emit(Event{
		Type: t, Error: r.st.Error,
		Span: &Span{ID: r.st.RunID, Start: r.started.UTC(), DurationMS: time.Since(r.started).Milliseconds()},
		Run: &RunInfo{
			Status: r.st.Status, Turns: r.st.Turns, Usage: r.st.Usage,
			CostUSD: r.st.CostUSD, CostUnknown: r.st.CostUnknown,
		},
	})
}

// save writes the next checkpoint. It runs even if ctx has ended.
func (r *run) save(ctx context.Context) error {
	sctx, cancel := context.WithTimeout(context.WithoutCancel(ctx), storeTimeout)
	defer cancel()
	r.st.UpdatedAt = time.Now().UTC()
	cp := Checkpoint{SchemaVersion: CheckpointSchemaVersion, Version: r.version + 1, State: r.st}
	if err := r.e.store.Save(sctx, cp); err != nil {
		return fmt.Errorf("harnesscore: saving checkpoint %d of run %s: %w", cp.Version, r.st.RunID, err)
	}
	r.version++
	return nil
}

// put writes a journal entry. It runs even if ctx has ended: the call
// happened and must not be repeated.
func (r *run) put(ctx context.Context, e Entry) error {
	sctx, cancel := context.WithTimeout(context.WithoutCancel(ctx), storeTimeout)
	defer cancel()
	if err := r.e.store.Put(sctx, e); err != nil {
		return fmt.Errorf("harnesscore: writing journal entry %d of run %s: %w", e.Seq, e.RunID, err)
	}
	return nil
}

func (r *run) emit(ev Event) {
	ev.SchemaVersion = EventSchemaVersion
	ev.RunID, ev.Tenant = r.st.RunID, r.st.Tenant
	if ev.Time.IsZero() {
		ev.Time = time.Now().UTC()
	}
	r.e.sink.Publish(ev)
}

type emptySource struct{}

func (emptySource) List(context.Context) ([]tools.Def, error) { return nil, nil }
func (emptySource) Call(context.Context, tools.Request) (tools.Result, error) {
	return tools.Result{}, errors.New("no tools")
}
