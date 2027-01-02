package ardvane

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"errors"
	"fmt"
	"log/slog"
	"slices"
	"sync"
	"time"

	"github.com/ardvane/ardvane/guard"
	"github.com/ardvane/ardvane/llm"
	"github.com/ardvane/ardvane/tools"
)

// DefaultMaxTurns caps model calls per run when neither the Engine nor the
// RunSpec sets a limit.
const DefaultMaxTurns = 50

// DefaultModelTimeout bounds one provider call when the Engine sets no other
// limit (WithModelTimeout). It is generous because a long reply from a
// reasoning model can take minutes; its job is to end calls that would
// otherwise wait forever on a provider that stopped answering.
const DefaultModelTimeout = 10 * time.Minute

// storeTimeout bounds checkpoint and journal writes. They run even after the
// run's context ends, because losing a record of something that happened is
// worse than finishing a little late.
const storeTimeout = 30 * time.Second

var (
	// ErrRunActive means the run is already being run by this Engine.
	ErrRunActive = errors.New("ardvane: run is already active")
	// ErrCancelled is the cause of a run stopped by Engine.Cancel.
	ErrCancelled = errors.New("ardvane: run cancelled")
	// ErrProviderUnavailable is returned by Run and Resume when a model call
	// still fails after its retries with an error that should pass (rate
	// limit, overload, timeout, server or network error). The run is saved
	// as it was and can be resumed later; the provider's error is wrapped.
	// Errors that won't pass by waiting (a bad key, an unknown model, no
	// credit) fail the run with FailModel instead.
	ErrProviderUnavailable = errors.New("ardvane: the model provider is unavailable for now; resume the run later")
)

// Engine runs agents: it owns the loop of model calls and tool calls,
// saves a checkpoint after each step and journals every call.
//
// All configuration lives on the Engine (never in package variables), so
// differently configured Engines can share one process. An Engine is safe
// for concurrent use.
type Engine struct {
	client       llm.Client
	store        Store
	sink         EventSink
	limiter      Limiter
	pricing      llm.PriceTable
	retry        RetryPolicy
	toolRetry    ToolRetryPolicy
	logger       *slog.Logger
	maxTurns     int
	modelTimeout time.Duration
	interceptors []tools.Interceptor
	approver     Approver
	approvalFor  []tools.Risk
	guard        guard.Policy
	guardHooks   []guard.Hook
	budget       Budget
	stuck        StuckPolicy
	validator    Validator
	maxFixes     int

	mu     sync.Mutex
	active map[string]context.CancelCauseFunc
}

// Option configures an Engine.
type Option func(*Engine)

// WithEvents sends the engine's events to sink (see bus.Bus and
// NewJSONLSink).
func WithEvents(sink EventSink) Option { return func(e *Engine) { e.sink = sink } }

// WithLimiter applies per-tenant limits (see NewTenantLimiter).
func WithLimiter(l Limiter) Option { return func(e *Engine) { e.limiter = l } }

// WithPricing prices model calls. Without a price for a model, runs report
// CostUnknown.
func WithPricing(t llm.PriceTable) Option { return func(e *Engine) { e.pricing = t } }

// WithRetry sets the retry policy for model calls.
func WithRetry(p RetryPolicy) Option { return func(e *Engine) { e.retry = p } }

// WithToolRetry sets the retry policy for tool calls that fail with a
// temporary error (see ToolRetryPolicy). MaxAttempts 1 turns it off.
func WithToolRetry(p ToolRetryPolicy) Option { return func(e *Engine) { e.toolRetry = p } }

// WithLogger sets where failures are logged (default slog.Default()).
func WithLogger(l *slog.Logger) Option { return func(e *Engine) { e.logger = l } }

// WithModelTimeout bounds each provider call, retries included one by one
// (default DefaultModelTimeout). A call that runs out of time counts as a
// timeout, which the retry policy retries. It must be positive: a provider
// that stops answering must never hang a run.
func WithModelTimeout(d time.Duration) Option { return func(e *Engine) { e.modelTimeout = d } }

// WithMaxTurns sets the default turn limit for runs that don't set one.
func WithMaxTurns(n int) Option { return func(e *Engine) { e.maxTurns = n } }

// WithToolInterceptors wraps every tool call, for example to add
// credentials to Request.Meta. The first is the outermost. Calls replayed
// from the journal skip them, because they don't run again.
func WithToolInterceptors(in ...tools.Interceptor) Option {
	return func(e *Engine) { e.interceptors = append(e.interceptors, in...) }
}

// New returns an Engine that calls models with client and keeps
// checkpoints and the journal in store (store/memstore in memory,
// store/filestore on disk).
func New(client llm.Client, store Store, opts ...Option) (*Engine, error) {
	if client == nil {
		return nil, errors.New("ardvane: New needs an llm.Client")
	}
	if store == nil {
		return nil, errors.New("ardvane: New needs a Store (memstore.New() keeps runs in memory)")
	}
	e := &Engine{
		client:       client,
		store:        store,
		sink:         nopSink{},
		limiter:      noLimiter{},
		retry:        DefaultRetryPolicy(),
		toolRetry:    DefaultToolRetryPolicy(),
		logger:       slog.Default(),
		maxTurns:     DefaultMaxTurns,
		modelTimeout: DefaultModelTimeout,
		approvalFor:  []tools.Risk{tools.RiskDestructive},
		stuck:        DefaultStuckPolicy(),
		maxFixes:     DefaultMaxFixes,
		active:       make(map[string]context.CancelCauseFunc),
	}
	for _, o := range opts {
		o(e)
	}
	if e.sink == nil {
		e.sink = nopSink{}
	}
	if e.limiter == nil {
		e.limiter = noLimiter{}
	}
	if e.logger == nil {
		e.logger = slog.Default()
	}
	if e.maxTurns <= 0 {
		e.maxTurns = DefaultMaxTurns
	}
	e.retry = e.retry.normalized()
	e.toolRetry = e.toolRetry.normalized()
	if err := e.budget.validate(); err != nil {
		return nil, fmt.Errorf("ardvane: WithBudget: %w", err)
	}
	if e.stuck.Warn < 0 || e.stuck.Fail < 0 {
		return nil, errors.New("ardvane: WithStuckPolicy: counts must not be negative")
	}
	if e.modelTimeout <= 0 {
		return nil, errors.New("ardvane: WithModelTimeout must be positive")
	}
	if e.maxFixes < 0 {
		return nil, errors.New("ardvane: WithMaxFixes must not be negative")
	}
	if err := e.guard.Validate(); err != nil {
		return nil, fmt.Errorf("ardvane: WithGuard: %w", err)
	}
	for _, h := range e.guardHooks {
		if h.Name == "" || h.Check == nil {
			return nil, errors.New("ardvane: WithGuardHook needs a name and a Check function")
		}
	}
	return e, nil
}

// RunSpec describes a new run.
type RunSpec struct {
	// RunID names the run; empty means a random ID. Reusing an existing ID
	// fails with ErrConflict.
	RunID string
	// Tenant is the host's key for Limiter (an organisation, a user).
	Tenant string
	// Model is the model ID passed to the client. Required.
	Model  string
	System string
	// Input is the user's message. Set it or Messages, not both.
	Input string
	// Messages is a prepared conversation that starts with a user message.
	Messages []llm.Message
	// Tools are the tools offered to the model. They are listed once per
	// Run or Resume call, so the tool set stays fixed within it.
	Tools     tools.Source
	MaxTurns  int
	MaxTokens int
	// Effort sets how much the model reasons (see llm.Effort). Empty
	// leaves the provider's default for the model.
	Effort llm.Effort
	// Budget caps what the run may spend. Its set fields override the
	// Engine's WithBudget.
	Budget Budget
	// PlanPrompt, if set, adds a plan stage: the model is first asked for a
	// plan with this instruction (DefaultPlanPrompt is a good start), then
	// told to carry it out. See Stage.
	PlanPrompt string
	// ReportPrompt, if set, adds a report stage: when the model has
	// finished working, it is asked for its final answer with this
	// instruction, for example the format the answer should take.
	ReportPrompt string
}

// Run starts a run and drives it until it completes, fails or is
// cancelled. It returns the final state. The error is a *RunError if the
// run failed, the cancellation cause if it was cancelled,
// ErrProviderUnavailable (wrapped) if the provider was unavailable after
// retries, and any other error if the run could not be started or saved.
// In the last three cases the run can be resumed.
func (e *Engine) Run(ctx context.Context, spec RunSpec) (State, error) {
	if spec.Model == "" {
		return State{}, errors.New("ardvane: RunSpec.Model is required")
	}
	msgs := spec.Messages
	switch {
	case spec.Input != "" && len(msgs) > 0:
		return State{}, errors.New("ardvane: set RunSpec.Input or Messages, not both")
	case spec.Input != "":
		msgs = []llm.Message{llm.UserText(spec.Input)}
	case len(msgs) == 0:
		return State{}, errors.New("ardvane: RunSpec needs Input or Messages")
	}
	if msgs[len(msgs)-1].Role == llm.RoleAssistant {
		// Its tool calls would run without the model having been asked.
		return State{}, errors.New("ardvane: RunSpec.Messages must not end with an assistant message")
	}
	if spec.RunID == "" {
		spec.RunID = newRunID()
	}
	if spec.MaxTurns <= 0 {
		spec.MaxTurns = e.maxTurns
	}
	if spec.MaxTokens < 0 {
		return State{}, errors.New("ardvane: RunSpec.MaxTokens must not be negative")
	}
	budget := spec.Budget.or(e.budget)
	if err := budget.validate(); err != nil {
		return State{}, fmt.Errorf("ardvane: RunSpec.Budget: %w", err)
	}
	if budget.CostUSD > 0 {
		if _, ok := e.pricing.Cost(spec.Model, llm.Usage{}); !ok {
			return State{}, fmt.Errorf("ardvane: the run has a cost budget, but the Engine has no price for model %q (see WithPricing)", spec.Model)
		}
	}
	stage := StageAct
	if spec.PlanPrompt != "" {
		stage = StagePlan
		msgs = append(slices.Clip(msgs), llm.UserText(spec.PlanPrompt))
	}
	now := time.Now().UTC()
	st := State{
		RunID: spec.RunID, Tenant: spec.Tenant, Status: StatusRunning,
		Model: spec.Model, System: spec.System, Messages: msgs,
		MaxTurns: spec.MaxTurns, MaxTokens: spec.MaxTokens, Effort: spec.Effort,
		Budget: budget, Stage: stage, ReportPrompt: spec.ReportPrompt,
		CreatedAt: now, UpdatedAt: now,
	}
	probe := llm.Request{Model: st.Model, Messages: st.Messages, Effort: st.Effort}
	if err := probe.Validate(); err != nil {
		return State{}, fmt.Errorf("ardvane: invalid RunSpec: %w", err)
	}
	return e.drive(ctx, st, 0, spec.Tools, EventRunStarted)
}

// Resume continues a run from its last checkpoint: one interrupted by a
// crash, cancelled, or suspended for approval. Calls already in the journal
// are not made again; their recorded results are reused. A write cut off
// by a crash is run again only if its tool is Idempotent; otherwise the
// model is told its outcome is unknown. src must offer the same tools as
// before. A completed or failed run is returned as it is.
func (e *Engine) Resume(ctx context.Context, runID string, src tools.Source) (State, error) {
	cp, err := e.store.Load(ctx, runID)
	if err != nil {
		return State{}, fmt.Errorf("ardvane: resume %s: %w", runID, err)
	}
	st := cp.State
	if st.Status.Done() {
		if st.Error != nil {
			return st, st.Error
		}
		return st, nil
	}
	st.Status = StatusRunning
	return e.drive(ctx, st, cp.Version, src, EventRunResumed)
}

// Cancel stops an active run of this Engine. The run saves its state as
// cancelled and can be resumed later. It reports whether the run was
// active.
func (e *Engine) Cancel(runID string) bool {
	e.mu.Lock()
	cancel, ok := e.active[runID]
	e.mu.Unlock()
	if ok {
		cancel(ErrCancelled)
	}
	return ok
}

func (e *Engine) drive(ctx context.Context, st State, version int, src tools.Source, start EventType) (State, error) {
	ctx, cancel := context.WithCancelCause(ctx)
	defer cancel(nil)
	e.mu.Lock()
	if _, busy := e.active[st.RunID]; busy {
		e.mu.Unlock()
		return State{}, fmt.Errorf("%w: %s", ErrRunActive, st.RunID)
	}
	e.active[st.RunID] = cancel
	e.mu.Unlock()
	defer func() {
		e.mu.Lock()
		delete(e.active, st.RunID)
		e.mu.Unlock()
	}()

	release, err := e.limiter.Acquire(ctx, st.Tenant, LimitRun)
	if err != nil {
		return State{}, fmt.Errorf("ardvane: waiting for a run slot: %w", context.Cause(ctx))
	}
	defer release()

	r := &run{e: e, st: st, version: version, src: src, started: time.Now(), baseActiveMS: st.ActiveMS}
	if w := st.Budget.WallTime; w > 0 {
		var stop context.CancelFunc
		ctx, stop = context.WithTimeoutCause(ctx, w-time.Duration(st.ActiveMS)*time.Millisecond, errWallTime)
		defer stop()
	}
	if version == 0 {
		if err := r.save(ctx); err != nil {
			return State{}, err
		}
	}
	r.emit(Event{Type: start})
	return r.loop(ctx)
}

func newRunID() string {
	var b [12]byte
	_, _ = rand.Read(b[:]) // crypto/rand.Read never fails (Go 1.24+)
	return "run_" + hex.EncodeToString(b[:])
}
