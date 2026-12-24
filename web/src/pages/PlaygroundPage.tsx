import {
  CheckCircle2,
  Cpu,
  Delete,
  PenTool,
  RefreshCw,
  Send,
  Sparkles,
  UserCheck,
  XCircle,
} from 'lucide-react';
import { motion } from 'motion/react';
import { useCallback, useEffect, useState } from 'react';
import {
  DataStateCard,
  SectionHeader,
  SemanticObjectCard,
} from '../components/ui/DataState';
import { Icon, SwapIcon } from '../components/ui/Icon';
import {
  Button,
  Card,
  HandoffContainer,
  PillGroup,
  Skeleton,
} from '../components/ui/Primitives';
import { MessageString, SymbolChip } from '../components/ui/SymbolChip';
import {
  composePlaygroundMessage,
  fetchNextPlaygroundTask,
  fmtPct,
  type PlaygroundAnswerResponse,
  type PlaygroundComposeResponse,
  type PlaygroundNextResponse,
  submitPlaygroundAnswer,
  useRunDetail,
  useRuns,
} from '../lib/api';
import { useAppStore } from '../store/useAppStore';

type PlaygroundMode = 'listener' | 'composer';

export function PlaygroundPage() {
  const runsQuery = useRuns();
  const stats = useAppStore((s) => s.playgroundStats);
  const recordRound = useAppStore((s) => s.recordPlaygroundRound);
  const pushToast = useAppStore((s) => s.pushToast);

  const [mode, setMode] = useState<PlaygroundMode>('listener');
  const [runId, setRunId] = useState<string>('tierA_M6_iterated');

  // Mode 1: Be the Listener state
  const [challenge, setChallenge] = useState<PlaygroundNextResponse | null>(null);
  const [loadingTask, setLoadingTask] = useState<boolean>(true);
  const [taskError, setTaskError] = useState<string | null>(null);
  const [result, setResult] = useState<PlaygroundAnswerResponse | null>(null);
  const [eliminated, setEliminated] = useState<Record<number, boolean>>({});
  const [pulsingSlot, setPulsingSlot] = useState<number | null>(null);

  // Mode 2: Write a Message (Live Neural Listener Inference)
  const [draftTokens, setDraftTokens] = useState<number[]>([1, 4, 2, 0]);
  const [composeSeed, setComposeSeed] = useState<number>(42);
  const [composeOut, setComposeOut] = useState<PlaygroundComposeResponse | null>(null);
  const [composing, setComposing] = useState<boolean>(false);

  const runDetail = useRunDetail(runId);
  const referentialRuns = (runsQuery.data?.items ?? []).filter((r) => r.game === 'referential');

  const loadNextChallenge = useCallback(async (targetRunId: string) => {
    setLoadingTask(true);
    setTaskError(null);
    setResult(null);
    setEliminated({});
    try {
      const next = await fetchNextPlaygroundTask(targetRunId, 4);
      setChallenge(next);
    } catch (err) {
      setTaskError(err instanceof Error ? err.message : 'Failed to sample challenge');
    } finally {
      setLoadingTask(false);
    }
  }, []);

  useEffect(() => {
    void loadNextChallenge(runId);
  }, [loadNextChallenge, runId]);

  const handlePickCandidate = async (slot: number) => {
    if (!challenge || result) return;
    setPulsingSlot(slot);
    window.setTimeout(() => setPulsingSlot(null), 460);
    try {
      const graded = await submitPlaygroundAnswer(challenge.challenge_token, slot);
      setResult(graded);
      recordRound(graded.correct, graded.agent_correct);
    } catch (err) {
      pushToast({
        title: 'Could not grade response',
        detail: err instanceof Error ? err.message : undefined,
        tone: 'warning',
      });
    }
  };

  const runLiveComposer = useCallback(
    async (tokens: number[], seedVal: number) => {
      if (tokens.length === 0) return;
      setComposing(true);
      try {
        const res = await composePlaygroundMessage(runId, tokens, seedVal);
        setComposeOut(res);
      } catch (err) {
        pushToast({
          title: 'Inference request failed',
          detail: err instanceof Error ? err.message : undefined,
          tone: 'warning',
        });
      } finally {
        setComposing(false);
      }
    },
    [pushToast, runId],
  );

  useEffect(() => {
    if (mode === 'composer') {
      void runLiveComposer(draftTokens, composeSeed);
    }
  }, [composeSeed, draftTokens, mode, runLiveComposer]);

  if (taskError) {
    return (
      <div className="mx-auto max-w-5xl px-4 py-12">
        <DataStateCard
          tone="error"
          title="Could not connect to Playground inference engine"
          description={taskError}
          actionLabel="Retry Playground"
          onAction={() => void loadNextChallenge(runId)}
        />
      </div>
    );
  }

  const vocabSize = runDetail.data?.vocab_size ?? 16;
  const maxLen = runDetail.data?.max_len ?? 4;
  const useEos = runDetail.data?.use_eos ?? true;

  return (
    <div className="mx-auto max-w-7xl space-y-6 px-4 py-8">
      <SectionHeader
        eyebrow="LIVE NEURAL INFERENCE • PLAYGROUND"
        title="Decode or Speak the Emergent Language"
        description="Compete head-to-head against the trained GRU Listener from the Speaker's discrete utterance, or compose your own symbol sequence to test live PyTorch Listener inference."
      />

      {/* MODE & FEATURED MODEL BAR + SCOREBOARD */}
      <Card className="space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <PillGroup
            ariaLabel="Choose Playground interaction mode"
            value={mode}
            onChange={setMode}
            options={[
              { value: 'listener', label: 'Be the Listener (Human vs Agent)' },
              { value: 'composer', label: 'Write a Message (Live PyTorch)' },
            ]}
          />

          <div
            className="font-mono-tabular flex items-center gap-4 rounded-xl px-4 py-2 text-xs"
            style={{
              backgroundColor: 'var(--bg-sunken)',
              border: '1px solid var(--border-subtle)',
            }}
          >
            <span className="inline-flex items-center gap-1.5">
              <Icon icon={UserCheck} size={16} />
              You:{' '}
              <strong>
                {stats.userCorrect}/{stats.attempts}
              </strong>{' '}
              ({stats.attempts ? Math.round((stats.userCorrect / stats.attempts) * 100) : 0}%)
            </span>
            <span className="inline-flex items-center gap-1.5">
              <Icon icon={Cpu} size={16} />
              Neural Listener:{' '}
              <strong style={{ color: 'var(--accent-primary)' }}>
                {stats.agentCorrect}/{stats.attempts}
              </strong>{' '}
              ({stats.attempts ? Math.round((stats.agentCorrect / stats.attempts) * 100) : 0}%)
            </span>
          </div>
        </div>

        {referentialRuns.length > 0 ? (
          <PillGroup
            ariaLabel="Select live neural speaker-listener model"
            value={runId}
            onChange={(next) => {
              setRunId(next);
              setDraftTokens([1, 2, 3, 0]);
            }}
            options={referentialRuns.map((r) => ({
              value: r.run_id,
              label: r.title.replace(/^Tier A • |^Tier B CUB-200 • /, ''),
              badge: r.has_live_weights ? 'Live fp16' : 'Demo',
            }))}
          />
        ) : null}
      </Card>

      {mode === 'listener' ? (
        <HandoffContainer
          stateKey={`listener-${runId}-${challenge?.challenge_token.slice(-10) ?? 'loading'}`}
          isLoading={loadingTask || !challenge}
          skeleton={
            <div className="space-y-4">
              <Skeleton className="h-32 w-full" />
              <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
                <Skeleton className="h-44" />
                <Skeleton className="h-44" />
                <Skeleton className="h-44" />
                <Skeleton className="h-44" />
              </div>
            </div>
          }
        >
          {challenge ? (
            <div className="space-y-6">
              {/* SPEAKER UTTERANCE STAGE */}
              <Card hero className="space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider">
                      <Icon icon={Sparkles} size={16} />
                      <span style={{ color: 'var(--accent-primary)' }}>
                        Trained Speaker Utterance ({challenge.live_inference ? 'Live PyTorch' : 'Cached'})
                      </span>
                    </div>
                    <p className="mt-1 text-xs" style={{ color: 'var(--text-secondary)' }}>
                      Click a candidate card (or swipe right) to choose; swipe left to eliminate a
                      distractor.
                    </p>
                  </div>

                  <Button
                    variant="secondary"
                    icon={RefreshCw}
                    onClick={() => void loadNextChallenge(runId)}
                  >
                    Next Round
                  </Button>
                </div>

                <div className="flex flex-wrap items-center gap-3">
                  <MessageString
                    tokens={challenge.message}
                    useEos={useEos}
                    decode
                    size="lg"
                    runId={runId}
                  />
                </div>

                {/* Morpheme Hints after answering (or progressive disclosure) */}
                {result ? (
                  <div
                    className="flex flex-wrap items-center gap-3 rounded-xl p-3 text-sm"
                    style={{
                      backgroundColor: 'var(--bg-surface)',
                      border: '1px solid var(--border-strong)',
                    }}
                  >
                    <SwapIcon
                      stateKey={result.correct ? 'win' : 'lose'}
                      icon={result.correct ? CheckCircle2 : XCircle}
                      size={20}
                    />
                    <div className="flex-1">
                      <div className="font-semibold">
                        {result.correct ? 'Correct decode!' : 'Not quite — convention mismatch'}
                      </div>
                      <div className="text-xs" style={{ color: 'var(--text-secondary)' }}>
                        {result.explanation}
                      </div>
                    </div>
                    <Button
                      variant="primary"
                      icon={RefreshCw}
                      onClick={() => void loadNextChallenge(runId)}
                    >
                      Play Another
                    </Button>
                  </div>
                ) : null}
              </Card>

              {/* CANDIDATE CARDS WITH SWIPE LEFT (ELIMINATE) / SWIPE RIGHT OR CLICK (CHOOSE + PULSE) */}
              <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
                {challenge.candidates.map((cand) => {
                  const isElim = Boolean(eliminated[cand.slot]) && !result;
                  const isTarget = result?.target_slot === cand.slot;
                  const isUserPick = result?.chosen_slot === cand.slot;
                  const agentProb = result?.agent_confidences[cand.slot];

                  return (
                    <motion.div
                      key={cand.slot}
                      drag={result ? false : 'x'}
                      dragConstraints={{ left: 0, right: 0 }}
                      dragElastic={0.3}
                      onDragEnd={(_, info) => {
                        if (result) return;
                        if (info.offset.x < -75) {
                          setEliminated((prev) => ({ ...prev, [cand.slot]: !prev[cand.slot] }));
                        } else if (info.offset.x > 75) {
                          void handlePickCandidate(cand.slot);
                        }
                      }}
                      className={pulsingSlot === cand.slot ? 'animate-pulse-confirm rounded-xl' : ''}
                    >
                      <SemanticObjectCard
                        label={cand.label}
                        attributes={cand.attributes}
                        tier={challenge.tier}
                        highlighted={Boolean(isTarget)}
                        dimmed={isElim}
                        onClick={result ? undefined : () => void handlePickCandidate(cand.slot)}
                        badge={
                          result ? (
                            <span
                              className="font-mono-tabular rounded-md px-1.5 py-0.5 text-[10px] font-bold"
                              style={{
                                backgroundColor: isTarget
                                  ? 'oklch(0.58 0.16 154 / 0.18)'
                                  : isUserPick
                                    ? 'oklch(0.56 0.19 24 / 0.18)'
                                    : 'var(--bg-surface)',
                                color: isTarget
                                  ? 'var(--status-success)'
                                  : isUserPick
                                    ? 'var(--status-danger)'
                                    : 'var(--text-muted)',
                              }}
                            >
                              {isTarget ? 'TARGET' : isUserPick ? 'YOUR PICK' : `#${cand.slot + 1}`}
                            </span>
                          ) : (
                            <button
                              type="button"
                              aria-label={
                                isElim
                                  ? `Restore candidate ${cand.slot + 1}`
                                  : `Eliminate candidate ${cand.slot + 1}`
                              }
                              onClick={(e) => {
                                e.stopPropagation();
                                setEliminated((prev) => ({
                                  ...prev,
                                  [cand.slot]: !prev[cand.slot],
                                }));
                              }}
                              className="font-mono-tabular cursor-pointer rounded-md px-1.5 py-0.5 text-[10px]"
                              style={{
                                backgroundColor: 'var(--bg-surface)',
                                border: '1px solid var(--border-subtle)',
                                color: 'var(--text-muted)',
                              }}
                            >
                              {isElim ? 'Restore' : 'Eliminate'}
                            </button>
                          )
                        }
                        footer={
                          agentProb !== undefined ? (
                            <div className="space-y-1">
                              <div className="flex justify-between text-[11px]">
                                <span style={{ color: 'var(--text-muted)' }}>
                                  Agent P(pick) {result?.agent_choice === cand.slot ? '★' : ''}
                                </span>
                                <span className="font-mono-tabular font-semibold">
                                  {fmtPct(agentProb, 1)}
                                </span>
                              </div>
                              <div
                                className="h-1.5 w-full overflow-hidden rounded-full"
                                style={{ backgroundColor: 'var(--bg-surface)' }}
                              >
                                <div
                                  className="h-full rounded-full"
                                  style={{
                                    width: `${Math.min(100, agentProb * 100)}%`,
                                    backgroundColor: isTarget
                                      ? 'var(--status-success)'
                                      : 'var(--accent-primary)',
                                  }}
                                />
                              </div>
                            </div>
                          ) : (
                            <div className="text-[11px] font-medium" style={{ color: 'var(--accent-primary)' }}>
                              Click or swipe → to choose
                            </div>
                          )
                        }
                      />
                    </motion.div>
                  );
                })}
              </div>
            </div>
          ) : null}
        </HandoffContainer>
      ) : (
        /* MODE 2: WRITE A MESSAGE — LIVE NEURAL LISTENER INFERENCE */
        <div className="space-y-6">
          <Card className="space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-2">
                <Icon icon={PenTool} size={20} />
                <div>
                  <h2 className="text-base font-semibold">
                    Compose a Discrete Message (Max Length L={maxLen})
                  </h2>
                  <p className="text-xs" style={{ color: 'var(--text-secondary)' }}>
                    Tap symbols below to assemble a message string; the live PyTorch GRU Listener
                    scores 6 held-out candidate meanings immediately.
                  </p>
                </div>
              </div>

              <div className="flex items-center gap-2">
                <Button
                  variant="secondary"
                  icon={Delete}
                  disabled={draftTokens.length <= 1}
                  onClick={() => setDraftTokens((t) => t.slice(0, -1))}
                >
                  Backspace
                </Button>
                <Button
                  variant="secondary"
                  icon={RefreshCw}
                  onClick={() => setComposeSeed((s) => s + 7)}
                >
                  Resample Candidates
                </Button>
                <Button
                  variant="primary"
                  icon={Send}
                  pulseOnClick
                  disabled={composing}
                  onClick={() => void runLiveComposer(draftTokens, composeSeed)}
                >
                  Query Listener
                </Button>
              </div>
            </div>

            {/* CURRENT COMPOSED STRING */}
            <div
              className="flex min-h-14 flex-wrap items-center justify-between gap-3 rounded-xl px-4 py-2.5"
              style={{
                backgroundColor: 'var(--bg-sunken)',
                border: '1px solid var(--border-strong)',
              }}
            >
              <MessageString tokens={draftTokens} useEos={useEos} size="lg" runId={runId} />
              <span className="font-mono-tabular text-xs" style={{ color: 'var(--text-muted)' }}>
                {draftTokens.length}/{maxLen} tokens
              </span>
            </div>

            {/* SYMBOL KEYBOARD */}
            <div className="flex flex-wrap gap-1.5">
              {Array.from({ length: vocabSize }).map((_, symId) => {
                const legendItem = runDetail.data?.symbol_legend.find((s) => s.symbol_id === symId);
                return (
                  <SymbolChip
                    key={symId}
                    symbolId={symId}
                    useEos={useEos}
                    size="md"
                    subtitle={legendItem?.summary}
                    onClick={() => {
                      setDraftTokens((curr) =>
                        curr.length >= maxLen ? [...curr.slice(1), symId] : [...curr, symId],
                      );
                    }}
                  />
                );
              })}
            </div>
          </Card>

          {/* LIVE LISTENER RANKED CANDIDATES */}
          {composeOut ? (
            <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
              {composeOut.candidates.map((cand) => {
                const picked = composeOut.picked_slot === cand.slot;
                const prob = cand.confidence ?? 0;
                return (
                  <SemanticObjectCard
                    key={cand.slot}
                    label={cand.label}
                    attributes={cand.attributes}
                    tier={runDetail.data?.tier}
                    highlighted={picked}
                    badge={
                      picked ? (
                        <span
                          className="font-mono-tabular rounded-md px-2 py-0.5 text-[10px] font-bold"
                          style={{
                            backgroundColor: 'var(--accent-soft)',
                            color: 'var(--accent-primary)',
                          }}
                        >
                          LISTENER PICK
                        </span>
                      ) : undefined
                    }
                    footer={
                      <div className="space-y-1">
                        <div className="flex justify-between text-xs">
                          <span style={{ color: 'var(--text-muted)' }}>Neural Softmax</span>
                          <span className="font-mono-tabular font-bold">{fmtPct(prob, 1)}</span>
                        </div>
                        <div
                          className="h-2 w-full overflow-hidden rounded-full"
                          style={{ backgroundColor: 'var(--bg-surface)' }}
                        >
                          <div
                            className="h-full rounded-full transition-all duration-200"
                            style={{
                              width: `${Math.min(100, prob * 100)}%`,
                              backgroundColor: picked
                                ? 'var(--accent-primary)'
                                : 'var(--text-muted)',
                            }}
                          />
                        </div>
                      </div>
                    }
                  />
                );
              })}
            </div>
          ) : null}
        </div>
      )}
    </div>
  );
}
