package ardvane

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"sync"
	"time"

	"github.com/ardvane/ardvane/llm"
	"github.com/ardvane/ardvane/tools"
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
	risk     map[string]tools.Risk // effective risk of each offered tool
	repeat   map[string]bool       // offered tools that are Idempotent
	// baseActiveMS is State.ActiveMS when this Run or Resume call started.
	baseActiveMS int64
}

func (r *run) loop(ctx context.Context) (State, error) {
	if err := r.listTools(ctx); err != nil {
		return r.stop(ctx, err)
	}
	for {
		if ctx.Err() != nil {
			return r.cancelled(ctx)
		}
		if re := r.overBudget(); re != nil {
			return r.fail(ctx, re)
		}
		// Tool calls the model asked for and that have no results yet. After
		// a crash, a run resumes here; the journal keeps finished calls from
		// running twice.
		if calls := r.pendingCalls(); len(calls) > 0 {
			if re := r.overToolBudget(len(calls)); re != nil {
				return r.fail(ctx, re)
			}
			suspend, err := r.approve(ctx, calls)
			if err != nil {
				return r.stop(ctx, err)
			}
			if suspend {
				return r.suspend(ctx)
			}
			fault := r.toolStep(ctx, calls)
			stuck := r.checkStuck(fault == nil)
			// Save before acting on a fault: the results are what happened.
			if err := r.save(ctx); err != nil {
				return r.stop(ctx, err)
			}
			if fault == nil {
				fault = stuck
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
			// The final reply is saved with the run's outcome, or with the
			// next stage's instruction, in one checkpoint. A crash before
			// that replays the reply from the journal and decides again.
			switch resp.StopReason {
			case llm.StopEndTurn:
				next, err := r.advance(ctx, resp.Message.Text())
				if err != nil {
					return r.stop(ctx, err)
				}
				if !next {
					return r.complete(ctx, resp.Message.Text())
				}
				if err := r.save(ctx); err != nil {
					return r.stop(ctx, err)
				}
				continue
			case llm.StopMaxTokens:
				return r.fail(ctx, &RunError{Kind: FailTruncated, Message: "the final reply was cut off at max_tokens; raise MaxTokens"})
			case llm.StopRefusal:
				return r.fail(ctx, &RunError{Kind: FailRefusal, Message: "the model declined, or the provider filtered the reply"})
			default:
				return r.fail(ctx, &RunError{Kind: FailUnexpectedStop, Message: fmt.Sprintf("the model stopped with %q and no tool calls", resp.StopReason)})
			}
		}
		if r.st.Stage == StagePlan {
			// The model went straight to work: there is no plan.
			r.st.Stage = StageAct
			r.emit(Event{Type: EventStageStarted, Stage: StageAct})
		}
		if err := r.save(ctx); err != nil {
			return r.stop(ctx, err)
		}
	}
}

// checkStuck looks for the model repeating itself after a tool step: it
// warns the model (in the conversation, so a resumed run sees the same) or
// returns the error that fails the run. warn is false when the step failed.
func (r *run) checkStuck(warn bool) *RunError {
	p := r.e.stuck
	if p.Warn == 0 && p.Fail == 0 {
		return nil
	}
	n := repeats(r.st.Messages)
	switch {
	case p.Fail > 0 && n >= p.Fail:
		return &RunError{Kind: FailStuck, Message: fmt.Sprintf(
			"the model made the same tool calls %d times in a row and got the same results each time", n)}
	case warn && p.Warn > 0 && n >= p.Warn:
		r.st.Messages = append(r.st.Messages, llm.UserText(stuckWarning(n)))
		r.emit(Event{Type: EventStuckWarning, Stuck: &StuckInfo{Repeats: n}})
		r.e.logger.Warn("ardvane: model is repeating itself", "run_id", r.st.RunID, "repeats", n)
	}
	return nil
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
	r.e.logger.ErrorContext(ctx, "ardvane: run stopped", "run_id", r.st.RunID, "tenant", r.st.Tenant, "error", err)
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
	r.repeat = make(map[string]bool, len(defs))
	for _, d := range defs {
		if err := tools.ValidateName(d.Name); err != nil {
			return &RunError{Kind: FailTools, Message: err.Error()}
		}
		r.offered = append(r.offered, d)
		r.llmTools = append(r.llmTools, d.LLM())
		r.risk[d.Name] = d.Risk.Effective()
		r.repeat[d.Name] = d.Idempotent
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
		Tools: r.llmTools, MaxTokens: r.st.MaxTokens, Effort: r.st.Effort,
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
			if llm.IsRetryable(err) {
				// The provider is down, overloaded or rate limited for now,
				// and the retries ran out: that says nothing about the run,
				// so it stays resumable instead of failing for good.
				if serr := r.save(ctx); serr != nil {
					return llm.Response{}, serr
				}
				return llm.Response{}, fmt.Errorf("%w (%s): %w", ErrProviderUnavailable, llm.KindOf(err), err)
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
	info.StopReason, info.Usage, info.Origin = resp.StopReason, resp.Usage, resp.Message.Origin
	span.DurationMS = time.Since(start).Milliseconds()
	r.emit(Event{Type: EventLLMCall, Span: &span, LLM: info})
	return resp, nil
}

// chat calls the model, retrying under the engine's policy. It returns
// how many provider calls it made.
func (r *run) chat(ctx context.Context, req llm.Request) (llm.Response, int, error) {
	p := r.e.retry
	for attempt := 1; ; attempt++ {
		resp, err := r.call(ctx, req)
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
		r.e.logger.WarnContext(ctx, "ardvane: retrying model call", "run_id", r.st.RunID, "attempt", attempt, "wait", wait, "error", err)
		if sleep(ctx, wait) != nil {
			return llm.Response{}, attempt, err
		}
	}
}

// call makes one provider call within the engine's model timeout. Running
// out of that time is reported as an llm timeout, whatever error the client
// returned, so the retry policy treats it the same for every client.
func (r *run) call(ctx context.Context, req llm.Request) (llm.Response, error) {
	cctx, cancel := context.WithTimeout(ctx, r.e.modelTimeout)
	defer cancel()
	resp, err := r.e.client.Chat(cctx, req)
	if err != nil && ctx.Err() == nil && errors.Is(cctx.Err(), context.DeadlineExceeded) {
		return llm.Response{}, &llm.Error{Kind: llm.ErrTimeout, Message: fmt.Sprintf(
			"no reply within %s (see WithModelTimeout)", r.e.modelTimeout), Err: err}
	}
	return resp, err
}

// toolStep runs one turn's tool calls and appends their results; rejected
// calls get a rejection instead of running. Each call is journaled as soon
// as it returns, so a crash mid-batch never repeats a finished call, and a
// write or destructive call is journaled as started before it runs, so a
// crash during the call is noticed on resume (see the in-doubt rule in
// Resume). The returned error, if any, should fail the run after the
// results are saved.
func (r *run) toolStep(ctx context.Context, calls []llm.ToolCall) *RunError {
	base := r.st.Seq
	seqOf := make(map[string]int, len(calls))
	for i, c := range calls {
		seqOf[c.ID] = base + i
	}
	var (
		mu       sync.Mutex
		replayed = make(map[string]bool)
		inDoubt  = make(map[string]bool)
		attempts = make(map[string]int)
		// retries counts tool retries for the run's budget. It lives here,
		// under mu, not in r.st: a call cut off by its timeout or by
		// cancellation can still be running when Run returns.
		retries = r.st.ToolRetriesUsed
		fault   *RunError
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
			req.IdempotencyKey = idempotencyKey(r.st.RunID, seq)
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
				if !ent.Pending {
					mu.Lock()
					replayed[req.Call.ID] = true
					mu.Unlock()
					if ent.Tool.Error != "" {
						return tools.Result{}, errors.New(ent.Tool.Error)
					}
					return tools.Result{Content: ent.Tool.Content, IsError: ent.Tool.IsError}, nil
				}
				// Started but never finished: the process stopped during the
				// call, so its effect is unknown. Only a read or an
				// idempotent tool (same key, no second effect) may run again.
				if r.risk[req.Call.Name] != tools.RiskRead && !r.repeat[req.Call.Name] {
					res := tools.Result{IsError: true, Content: fmt.Sprintf("The outcome of %s is unknown: the run was interrupted while "+
						"this call was in progress, so it may or may not have taken effect. It was not run again, to avoid doing it twice. "+
						"Check whether it took effect before trying again.", req.Call.Name)}
					mu.Lock()
					inDoubt[req.Call.ID] = true
					mu.Unlock()
					e := Entry{
						SchemaVersion: JournalSchemaVersion, RunID: r.st.RunID, Seq: seq, Kind: EntryToolCall, Fingerprint: fp,
						Time: time.Now().UTC(), Tool: &ToolEntry{CallID: req.Call.ID, Name: req.Call.Name, Content: res.Content, IsError: true, InDoubt: true},
					}
					if perr := r.put(cctx, e); perr != nil {
						setFault(&RunError{Kind: FailStore, Message: perr.Error()})
					}
					return res, nil
				}
			} else if r.risk[req.Call.Name] != tools.RiskRead {
				// Record the intent first, so a crash during the call is
				// noticed. If that fails, don't run it.
				e := Entry{
					SchemaVersion: JournalSchemaVersion, RunID: r.st.RunID, Seq: seq, Kind: EntryToolCall, Fingerprint: fp,
					Pending: true, Time: time.Now().UTC(), Tool: &ToolEntry{CallID: req.Call.ID, Name: req.Call.Name},
				}
				if perr := r.put(cctx, e); perr != nil {
					setFault(&RunError{Kind: FailStore, Message: perr.Error()})
					return tools.Result{}, perr
				}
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
	// retry repeats a call that failed with a temporary error, when that is
	// safe (a read, or an idempotent tool: same key, no second effect). It
	// sits inside journal, so the journal records one call with its final
	// result, and every attempt carries the same IdempotencyKey.
	retry := func(next tools.CallFunc) tools.CallFunc {
		return func(cctx context.Context, req tools.Request) (tools.Result, error) {
			p := r.e.toolRetry
			name := req.Call.Name
			safe := r.risk[name] == tools.RiskRead || r.repeat[name]
			for attempt := 1; ; attempt++ {
				res, err := next(cctx, req)
				mu.Lock()
				attempts[req.Call.ID] = attempt
				again := err == nil && res.IsError && res.Temporary && safe && attempt < p.MaxAttempts &&
					cctx.Err() == nil && retries < p.Budget
				if again {
					retries++
				}
				mu.Unlock()
				if !again {
					if attempt > 1 && err == nil && res.IsError && res.Temporary {
						res.Content += fmt.Sprintf(" (This call was tried %d times and failed each time.)", attempt)
					}
					return res, err
				}
				wait := backoff(p.BaseDelay, p.MaxDelay, attempt)
				r.e.logger.WarnContext(cctx, "ardvane: retrying tool call", "run_id", r.st.RunID, "tool", name,
					"attempt", attempt, "wait", wait, "error", res.Content)
				if sleep(cctx, wait) != nil {
					return res, nil
				}
			}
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
	results := make(map[string]llm.ToolResult, len(calls))
	var runnable []llm.ToolCall
	for _, c := range calls {
		if d, ok := r.st.Approvals[c.ID]; ok && d.Verdict == VerdictReject {
			results[c.ID] = rejected(c, d)
			continue
		}
		runnable = append(runnable, c)
	}
	ics := append([]tools.Interceptor{journal, retry, limit}, r.e.interceptors...)
	outcomes := tools.NewExecutor(src, tools.WithInterceptors(ics...)).Run(ctx, r.offered, runnable)
	mu.Lock()
	r.st.ToolRetriesUsed = retries
	tries := maps.Clone(attempts)
	mu.Unlock()

	for _, o := range outcomes {
		results[o.Call.ID] = o.Result
		seq := seqOf[o.Call.ID]
		info := &ToolInfo{
			Seq: seq, CallID: o.Call.ID, Name: o.Call.Name, Risk: r.risk[o.Call.Name],
			IsError: o.Result.IsError, Replayed: replayed[o.Call.ID], InDoubt: inDoubt[o.Call.ID],
		}
		if n := tries[o.Call.ID]; n > 1 {
			info.Attempts = n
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
	parts := make([]llm.Part, 0, len(calls))
	for _, c := range calls {
		parts = append(parts, llm.ToolResultPart(results[c.ID]))
	}
	r.st.Messages = append(r.st.Messages, llm.Message{Role: llm.RoleTool, Parts: parts})
	r.st.Seq += len(calls)
	r.st.ToolCalls += len(calls)
	return fault
}

// suspend saves the run as waiting for approval decisions.
func (r *run) suspend(ctx context.Context) (State, error) {
	r.st.Status = StatusSuspended
	if err := r.save(ctx); err != nil {
		return r.st, err
	}
	r.end(EventRunSuspended)
	return r.st, ErrSuspended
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
	r.e.logger.ErrorContext(ctx, "ardvane: run failed", "run_id", r.st.RunID, "tenant", r.st.Tenant,
		"kind", re.Kind, "error", re.Message)
	if err := r.save(ctx); err != nil {
		r.e.logger.ErrorContext(ctx, "ardvane: could not store run failure", "run_id", r.st.RunID, "error", err)
	}
	r.end(EventRunFailed)
	return r.st, re
}

func (r *run) cancelled(ctx context.Context) (State, error) {
	if errors.Is(context.Cause(ctx), errWallTime) {
		return r.fail(ctx, wallTimeErr(r.st.Budget.WallTime))
	}
	r.st.Status = StatusCancelled
	if err := r.save(ctx); err != nil {
		r.e.logger.ErrorContext(ctx, "ardvane: could not store cancellation", "run_id", r.st.RunID, "error", err)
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
			CostUSD: r.st.CostUSD, CostUnknown: r.st.CostUnknown, ToolCalls: r.st.ToolCalls,
		},
	})
}

// save writes the next checkpoint. It runs even if ctx has ended.
func (r *run) save(ctx context.Context) error {
	sctx, cancel := context.WithTimeout(context.WithoutCancel(ctx), storeTimeout)
	defer cancel()
	r.st.UpdatedAt = time.Now().UTC()
	r.st.ActiveMS = r.activeTime().Milliseconds()
	cp := Checkpoint{SchemaVersion: CheckpointSchemaVersion, Version: r.version + 1, State: r.st}
	if err := r.e.store.Save(sctx, cp); err != nil {
		return fmt.Errorf("ardvane: saving checkpoint %d of run %s: %w", cp.Version, r.st.RunID, err)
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
		return fmt.Errorf("ardvane: writing journal entry %d of run %s: %w", e.Seq, e.RunID, err)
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
