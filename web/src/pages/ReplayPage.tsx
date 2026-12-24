import {
  Bookmark,
  BookmarkCheck,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Copy,
  Download,
  FlaskConical,
  MoreHorizontal,
  Pause,
  Play,
  RotateCcw,
  Trash2,
  XCircle,
} from 'lucide-react';
import { motion } from 'motion/react';
import { useEffect, useState } from 'react';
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
  IconButton,
  MaskedScroller,
  OriginPopover,
  PillGroup,
  RubberSlider,
  Skeleton,
} from '../components/ui/Primitives';
import { MessageString } from '../components/ui/SymbolChip';
import {
  type EpisodeItem,
  fmtDec,
  fmtPct,
  type GridworldFrame,
  useRunDetail,
  useRunEpisodes,
  useRuns,
} from '../lib/api';
import { useAppStore } from '../store/useAppStore';

const LANDMARK_OKLCH: Record<string, string> = {
  crimson: 'oklch(0.60 0.21 24)',
  amber: 'oklch(0.74 0.17 78)',
  emerald: 'oklch(0.66 0.17 156)',
  cobalt: 'oklch(0.60 0.19 258)',
};

function GridworldEpisodePlayer({
  frames,
  runId,
}: {
  frames: GridworldFrame[];
  runId: string;
}) {
  const [stepIdx, setStepIdx] = useState(0);
  const [playing, setPlaying] = useState(false);

  useEffect(() => {
    if (!playing || frames.length <= 1) return;
    const t = window.setInterval(() => {
      setStepIdx((prev) => {
        if (prev + 1 >= frames.length) {
          setPlaying(false);
          return frames.length - 1;
        }
        return prev + 1;
      });
    }, 620);
    return () => window.clearInterval(t);
  }, [frames.length, playing]);

  const frame = frames[Math.min(stepIdx, frames.length - 1)];
  if (!frame) return null;
  const gSize = frame.grid_size || 7;
  const wallSet = new Set(frame.walls.map(([r, c]) => `${r},${c}`));

  // Trace walker paths up to stepIdx
  const walkerTrails = frame.walkers.map((w) => {
    const pts: [number, number][] = [];
    for (let s = 0; s <= Math.min(stepIdx, frames.length - 1); s++) {
      const ws = frames[s].walkers.find((x) => x.walker_id === w.walker_id);
      if (ws) pts.push(ws.pos);
    }
    return { walkerId: w.walker_id, pts };
  });

  return (
    <div className="space-y-4">
      {/* GUIDE BROADCAST HEADER ABOVE GRID */}
      <div
        className="flex flex-wrap items-center justify-between gap-3 rounded-xl p-3"
        style={{
          backgroundColor: 'var(--bg-sunken)',
          border: '1px solid var(--border-subtle)',
        }}
      >
        <div className="flex items-center gap-2.5">
          <span
            className="font-mono-tabular rounded-lg px-2.5 py-1 text-xs font-semibold"
            style={{
              backgroundColor: 'var(--accent-soft)',
              border: '1px solid var(--border-accent)',
              color: 'var(--accent-primary)',
            }}
          >
            Guide Tower @ Step {frame.step}
          </span>
          <MessageString tokens={frame.message} useEos={false} decode size="md" runId={runId} />
        </div>

        <div className="flex items-center gap-2">
          <Button
            variant="secondary"
            onClick={() => {
              if (stepIdx >= frames.length - 1) setStepIdx(0);
              setPlaying((p) => !p);
            }}
          >
            <SwapIcon stateKey={playing ? 'pause' : 'play'} icon={playing ? Pause : Play} size={16} />
            <span>{playing ? 'Pause' : 'Play trajectory'}</span>
          </Button>
          <IconButton
            icon={RotateCcw}
            ariaLabel="Restart trajectory"
            onClick={() => {
              setPlaying(false);
              setStepIdx(0);
            }}
          />
        </div>
      </div>

      <div className="grid gap-4 md:grid-cols-12">
        {/* 7x7 SVG SPATIAL GRIDWORLD */}
        <div className="flex justify-center md:col-span-7">
          <svg
            viewBox={`0 0 ${gSize * 48} ${gSize * 48}`}
            role="img"
            aria-label={`7 by 7 Guide-and-Navigate gridworld at step ${frame.step}`}
            className="h-72 w-72 rounded-2xl p-2 sm:h-80 sm:w-80"
            style={{
              backgroundColor: 'var(--bg-sunken)',
              border: '1px solid var(--border-strong)',
            }}
          >
            {Array.from({ length: gSize }).map((_, r) =>
              Array.from({ length: gSize }).map((__, c) => {
                const isWall = wallSet.has(`${r},${c}`);
                return (
                  <rect
                    key={`${r}-${c}`}
                    x={c * 48 + 2}
                    y={r * 48 + 2}
                    width={44}
                    height={44}
                    rx={8}
                    fill={isWall ? 'var(--text-muted)' : 'var(--bg-surface)'}
                    fillOpacity={isWall ? 0.35 : 0.9}
                    stroke="var(--border-subtle)"
                    strokeWidth={1}
                  />
                );
              }),
            )}

            {/* Walker Trajectory Polylines */}
            {walkerTrails.map((tr) =>
              tr.pts.length > 1 ? (
                <polyline
                  key={`trail-${tr.walkerId}`}
                  fill="none"
                  stroke={tr.walkerId === 0 ? 'var(--accent-primary)' : 'oklch(0.68 0.17 160)'}
                  strokeWidth={3.5}
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  strokeDasharray={tr.walkerId === 0 ? undefined : '5 4'}
                  points={tr.pts.map(([r, c]) => `${c * 48 + 24},${r * 48 + 24}`).join(' ')}
                />
              ) : null,
            )}

            {/* Coloured Landmarks */}
            {frame.landmarks.map((lm) => {
              const [r, c] = lm.pos;
              const col = LANDMARK_OKLCH[lm.color] ?? 'var(--accent-primary)';
              return (
                <g key={`lm-${lm.landmark_id}`}>
                  <rect
                    x={c * 48 + 8}
                    y={r * 48 + 8}
                    width={32}
                    height={32}
                    rx={9}
                    fill={col}
                    fillOpacity={0.22}
                    stroke={col}
                    strokeWidth={2.2}
                  />
                  <text
                    x={c * 48 + 24}
                    y={r * 48 + 28}
                    textAnchor="middle"
                    fontSize="12"
                    fontWeight="700"
                    fill="var(--text-primary)"
                  >
                    L{lm.landmark_id}
                  </text>
                </g>
              );
            })}

            {/* Walkers */}
            {frame.walkers.map((w) => {
              const [r, c] = w.pos;
              const offset = w.walker_id === 0 ? -4 : 5;
              return (
                <g key={`w-${w.walker_id}`}>
                  <circle
                    cx={c * 48 + 24 + (frame.walkers.length > 1 ? offset : 0)}
                    cy={r * 48 + 24 + (frame.walkers.length > 1 ? offset : 0)}
                    r={12}
                    fill={w.walker_id === 0 ? 'var(--accent-primary)' : 'oklch(0.64 0.17 160)'}
                    stroke="var(--bg-surface)"
                    strokeWidth={2.5}
                  />
                  <text
                    x={c * 48 + 24 + (frame.walkers.length > 1 ? offset : 0)}
                    y={r * 48 + 28 + (frame.walkers.length > 1 ? offset : 0)}
                    textAnchor="middle"
                    fontSize="10"
                    fontWeight="700"
                    fill="var(--accent-primary-fg)"
                  >
                    W{w.walker_id + 1}
                  </text>
                </g>
              );
            })}
          </svg>
        </div>

        {/* WALKER GOALS & STEP SCRUBBER */}
        <div className="flex flex-col justify-between space-y-3 md:col-span-5">
          <div className="space-y-2">
            <div className="text-xs font-semibold uppercase tracking-wider" style={{ color: 'var(--text-muted)' }}>
              Goal Assignments (Hidden from Walkers)
            </div>
            {frame.walkers.map((w) => {
              const goalLm = frame.landmarks[w.goal_landmark_id];
              return (
                <div
                  key={w.walker_id}
                  className="flex items-center justify-between rounded-xl px-3 py-2 text-xs"
                  style={{
                    backgroundColor: 'var(--bg-elevated)',
                    border: '1px solid var(--border-subtle)',
                  }}
                >
                  <div>
                    <div className="font-semibold">
                      Walker W{w.walker_id + 1} → L{w.goal_landmark_id} ({goalLm?.color}{' '}
                      {goalLm?.shape})
                    </div>
                    <div style={{ color: 'var(--text-secondary)' }}>
                      Action: <span className="font-mono-tabular">{frame.actions[w.walker_id] ?? 'stay'}</span>
                    </div>
                  </div>
                  <span
                    className="font-mono-tabular font-semibold"
                    style={{ color: w.success ? 'var(--status-success)' : 'var(--text-muted)' }}
                  >
                    {w.success ? 'Reached' : `(${w.pos[0]},${w.pos[1]})`}
                  </span>
                </div>
              );
            })}
          </div>

          {frames.length > 1 ? (
            <RubberSlider
              label="Step Scrubber"
              min={0}
              max={frames.length - 1}
              step={1}
              value={stepIdx}
              valueLabel={`Step ${frame.step} / ${frames.length - 1}`}
              onChange={(s) => {
                setPlaying(false);
                setStepIdx(s);
              }}
            />
          ) : null}
        </div>
      </div>
    </div>
  );
}

interface SwipeableEpisodeCardProps {
  ep: EpisodeItem;
  runId: string;
  runTitle: string;
  tier: string;
  useEos: boolean;
  expanded: boolean;
  isBookmarked: boolean;
  onToggleExpand: () => void;
  onBookmark: () => void;
  onDismiss: () => void;
}

function SwipeableEpisodeCard({
  ep,
  runId,
  runTitle,
  tier,
  useEos,
  expanded,
  isBookmarked,
  onToggleExpand,
  onBookmark,
  onDismiss,
}: SwipeableEpisodeCardProps) {
  const pushToast = useAppStore((s) => s.pushToast);
  const setActiveSection = useAppStore((s) => s.setActiveSection);
  const [pulsing, setPulsing] = useState(false);

  const targetCard =
    ep.game === 'referential'
      ? ep.candidates?.find((c) => c.is_target) ?? ep.candidates?.[ep.target_slot ?? 0]
      : undefined;

  const targetTitle =
    ep.game === 'navigation'
      ? `${ep.num_walkers ?? 1}-Walker Spatial Trajectory (${ep.total_steps ?? 0} steps)`
      : targetCard?.label ?? `Object #${ep.episode_id}`;

  const triggerBookmarkPulse = () => {
    setPulsing(false);
    window.requestAnimationFrame(() => setPulsing(true));
    window.setTimeout(() => setPulsing(false), 460);
    onBookmark();
  };

  return (
    <motion.div
      layout
      layoutId={`episode-card-${runId}-${ep.episode_id}`}
      drag={expanded ? false : 'x'}
      dragConstraints={{ left: 0, right: 0 }}
      dragElastic={0.28}
      onDragEnd={(_, info) => {
        if (info.offset.x > 95) {
          triggerBookmarkPulse();
        } else if (info.offset.x < -95) {
          onDismiss();
        }
      }}
      transition={{ layout: { duration: 0.28, ease: [0.22, 1, 0.36, 1] } }}
      style={{
        backgroundColor: 'var(--bg-surface)',
        border: expanded ? '1.5px solid var(--border-accent)' : '1px solid var(--border-subtle)',
        boxShadow: 'var(--shadow-card)',
      }}
      className={`rounded-2xl p-4 sm:p-5 ${pulsing ? 'animate-pulse-confirm' : ''}`}
    >
      {/* COLLAPSED / SHARED HEADER */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <button
          type="button"
          onClick={onToggleExpand}
          aria-expanded={expanded}
          className="flex flex-1 cursor-pointer flex-wrap items-center gap-3 text-left"
        >
          <span
            className="font-mono-tabular inline-flex items-center gap-1 rounded-lg px-2.5 py-1 text-xs font-semibold"
            style={{
              backgroundColor: ep.correct
                ? 'oklch(0.58 0.16 154 / 0.15)'
                : 'oklch(0.56 0.19 24 / 0.15)',
              color: ep.correct ? 'var(--status-success)' : 'var(--status-danger)',
            }}
          >
            <Icon icon={ep.correct ? CheckCircle2 : XCircle} size={16} />
            <span>Ep #{ep.episode_id}</span>
          </span>

          <span
            className="font-mono-tabular rounded-md px-2 py-0.5 text-[11px] uppercase"
            style={{
              backgroundColor: 'var(--bg-elevated)',
              border: '1px solid var(--border-subtle)',
              color: 'var(--text-muted)',
            }}
          >
            {ep.split}
          </span>

          <span className="text-sm font-semibold">{targetTitle.replace(/_/g, ' ')}</span>
          <MessageString tokens={ep.message} useEos={useEos} decode={expanded} size="sm" runId={runId} />
        </button>

        {/* BOOKMARK (PULSE TO CONFIRM), EXPAND SWAP ICON & ORIGIN-AWARE MENU */}
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            aria-label={isBookmarked ? 'Remove episode bookmark' : 'Bookmark episode'}
            onClick={triggerBookmarkPulse}
            style={{
              backgroundColor: isBookmarked ? 'var(--accent-soft)' : 'var(--bg-elevated)',
              border: '1px solid var(--border-subtle)',
              color: isBookmarked ? 'var(--accent-primary)' : 'var(--text-secondary)',
            }}
            className="inline-flex min-h-11 min-w-11 cursor-pointer items-center justify-center rounded-xl transition-transform active:scale-95"
          >
            <SwapIcon
              stateKey={isBookmarked ? 'saved' : 'unsaved'}
              icon={isBookmarked ? BookmarkCheck : Bookmark}
              size={20}
            />
          </button>

          <OriginPopover
            trigger={({ toggle }) => (
              <IconButton icon={MoreHorizontal} ariaLabel="Episode actions menu" onClick={toggle} />
            )}
          >
            {(close) => (
              <div className="space-y-1 text-xs">
                <button
                  type="button"
                  onClick={() => {
                    void navigator.clipboard?.writeText(
                      `${window.location.origin}/#replay?run=${runId}&ep=${ep.episode_id}`,
                    );
                    pushToast({ title: 'Copied episode link to clipboard' });
                    close();
                  }}
                  className="flex min-h-10 w-full cursor-pointer items-center gap-2 rounded-xl px-3 py-2 text-left hover:opacity-85"
                  style={{ backgroundColor: 'var(--bg-elevated)' }}
                >
                  <Icon icon={Copy} size={16} />
                  <span>Copy episode link</span>
                </button>
                <button
                  type="button"
                  onClick={() => {
                    const blob = new Blob([JSON.stringify(ep, null, 2)], {
                      type: 'application/json',
                    });
                    const url = URL.createObjectURL(blob);
                    const a = document.createElement('a');
                    a.href = url;
                    a.download = `${runId}_episode_${ep.episode_id}.json`;
                    a.click();
                    URL.revokeObjectURL(url);
                    pushToast({ title: `Exported episode #${ep.episode_id} JSON` });
                    close();
                  }}
                  className="flex min-h-10 w-full cursor-pointer items-center gap-2 rounded-xl px-3 py-2 text-left hover:opacity-85"
                  style={{ backgroundColor: 'var(--bg-elevated)' }}
                >
                  <Icon icon={Download} size={16} />
                  <span>Export episode JSON</span>
                </button>
                <button
                  type="button"
                  onClick={() => {
                    close();
                    setActiveSection('language-lab');
                  }}
                  className="flex min-h-10 w-full cursor-pointer items-center gap-2 rounded-xl px-3 py-2 text-left hover:opacity-85"
                  style={{ backgroundColor: 'var(--bg-elevated)' }}
                >
                  <Icon icon={FlaskConical} size={16} />
                  <span>Open run in Language Lab</span>
                </button>
                <button
                  type="button"
                  onClick={() => {
                    close();
                    onDismiss();
                  }}
                  className="flex min-h-10 w-full cursor-pointer items-center gap-2 rounded-xl px-3 py-2 text-left"
                  style={{
                    backgroundColor: 'oklch(0.55 0.19 24 / 0.11)',
                    color: 'var(--status-danger)',
                  }}
                >
                  <Icon icon={Trash2} size={16} />
                  <span>Dismiss card</span>
                </button>
              </div>
            )}
          </OriginPopover>

          <button
            type="button"
            aria-label={expanded ? 'Collapse episode details' : 'Expand episode details'}
            onClick={onToggleExpand}
            style={{
              backgroundColor: 'var(--bg-elevated)',
              border: '1px solid var(--border-subtle)',
            }}
            className="inline-flex min-h-11 min-w-11 cursor-pointer items-center justify-center rounded-xl"
          >
            <SwapIcon
              stateKey={expanded ? 'up' : 'down'}
              icon={expanded ? ChevronUp : ChevronDown}
              size={20}
            />
          </button>
        </div>
      </div>

      {/* EXPANDED IN-PLACE BODY (EXPAND THE SAME ELEMENT — NO MODAL!) */}
      {expanded ? (
        <motion.div
          initial={{ opacity: 0, y: 6 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.22 }}
          className="mt-5 space-y-5 pt-4"
          style={{ borderTop: '1px solid var(--border-subtle)' }}
        >
          {/* DECOMPOSED REWARD BREAKDOWN */}
          <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4">
            {[
              { label: 'Task Reward', val: fmtDec(ep.reward_breakdown.task_reward, 3) },
              { label: 'Entropy Bonus', val: `+${fmtDec(ep.reward_breakdown.entropy_bonus, 4)}` },
              { label: 'Length / Step Penalty', val: fmtDec(ep.reward_breakdown.length_penalty, 4) },
              { label: 'Total Shaped Return', val: fmtDec(ep.reward_breakdown.total_reward, 4) },
            ].map((r) => (
              <div
                key={r.label}
                className="rounded-xl px-3 py-2 text-xs"
                style={{
                  backgroundColor: 'var(--bg-sunken)',
                  border: '1px solid var(--border-subtle)',
                }}
              >
                <div style={{ color: 'var(--text-muted)' }}>{r.label}</div>
                <div className="font-mono-tabular mt-0.5 text-sm font-bold">{r.val}</div>
              </div>
            ))}
          </div>

          {ep.game === 'navigation' && ep.frames ? (
            <GridworldEpisodePlayer frames={ep.frames} runId={runId} />
          ) : (
            <div className="space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                <span className="font-semibold" style={{ color: 'var(--text-secondary)' }}>
                  Speaker Decoded Message & Listener Candidate Softmax Confidences ({runTitle})
                </span>
                <MessageString tokens={ep.message} useEos={useEos} decode size="md" runId={runId} />
              </div>

              <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                {(ep.candidates ?? []).map((cand) => {
                  const isTarget = Boolean(cand.is_target);
                  const isChosen = ep.listener_choice === cand.slot;
                  return (
                    <SemanticObjectCard
                      key={cand.slot}
                      label={cand.label}
                      attributes={cand.attributes}
                      tier={tier}
                      highlighted={isTarget}
                      badge={
                        <span
                          className="font-mono-tabular rounded-md px-1.5 py-0.5 text-[10px] font-bold"
                          style={{
                            backgroundColor: isTarget
                              ? 'oklch(0.58 0.16 154 / 0.18)'
                              : isChosen
                                ? 'oklch(0.56 0.19 24 / 0.18)'
                                : 'var(--bg-surface)',
                            color: isTarget
                              ? 'var(--status-success)'
                              : isChosen
                                ? 'var(--status-danger)'
                                : 'var(--text-muted)',
                          }}
                        >
                          {isTarget ? 'TARGET' : isChosen ? 'PICKED' : `#${cand.slot + 1}`}
                        </span>
                      }
                      footer={
                        <div className="space-y-1">
                          <div className="flex justify-between text-[11px]">
                            <span style={{ color: 'var(--text-muted)' }}>Listener P(pick)</span>
                            <span className="font-mono-tabular font-semibold">
                              {fmtPct(cand.confidence, 1)}
                            </span>
                          </div>
                          <div
                            className="h-1.5 w-full overflow-hidden rounded-full"
                            style={{ backgroundColor: 'var(--bg-surface)' }}
                          >
                            <div
                              className="h-full rounded-full"
                              style={{
                                width: `${Math.min(100, cand.confidence * 100)}%`,
                                backgroundColor: isTarget
                                  ? 'var(--status-success)'
                                  : 'var(--accent-primary)',
                              }}
                            />
                          </div>
                        </div>
                      }
                    />
                  );
                })}
              </div>
            </div>
          )}
        </motion.div>
      ) : null}
    </motion.div>
  );
}

export function ReplayPage() {
  const runsQuery = useRuns();
  const selectedRunId = useAppStore((s) => s.selectedRunId);
  const setSelectedRunId = useAppStore((s) => s.setSelectedRunId);
  const bookmarks = useAppStore((s) => s.bookmarks);
  const toggleBookmark = useAppStore((s) => s.toggleBookmark);
  const dismissedEpisodes = useAppStore((s) => s.dismissedEpisodes);
  const dismissEpisode = useAppStore((s) => s.dismissEpisode);
  const pushToast = useAppStore((s) => s.pushToast);

  const [splitFilter, setSplitFilter] = useState<'all' | 'test' | 'val'>('all');
  const [expandedId, setExpandedId] = useState<number | null>(0);

  const runDetail = useRunDetail(selectedRunId);
  const episodesQuery = useRunEpisodes(selectedRunId, splitFilter);

  const visibleItems = (episodesQuery.data?.items ?? []).filter(
    (e) => !dismissedEpisodes[`${selectedRunId}:${e.episode_id}`],
  );

  if (episodesQuery.isError) {
    return (
      <div className="mx-auto max-w-5xl px-4 py-12">
        <DataStateCard
          tone="error"
          title="Could not load conversation episodes"
          description="Ensure the FastAPI backend is reachable so sampled Referential and Gridworld episodes can load."
          actionLabel="Retry episodes"
          onAction={() => void episodesQuery.refetch()}
        />
      </div>
    );
  }

  return (
    <div className="mx-auto max-w-7xl space-y-6 px-4 py-8">
      <SectionHeader
        eyebrow="EPISODE INSPECTOR • CONVERSATION REPLAY"
        title="Conversation & Trajectory Replay"
        description="Click any episode card to expand it in-place (shared layout, no modal). Swipe cards right to bookmark with Pulse-to-Confirm, or swipe left to dismiss."
      />

      <Card className="space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <PillGroup
            ariaLabel="Filter episodes by data split"
            value={splitFilter}
            onChange={(next) => {
              setSplitFilter(next);
              setExpandedId(null);
            }}
            options={[
              { value: 'all', label: 'All Splits' },
              { value: 'test', label: 'Held-Out Compositional Test' },
              { value: 'val', label: 'Validation Split' },
            ]}
          />
          <span className="text-xs" style={{ color: 'var(--text-muted)' }}>
            Tip: Drag card → right to bookmark • Drag ← left to dismiss
          </span>
        </div>

        {runsQuery.data ? (
          <PillGroup
            ariaLabel="Choose run for episode replay"
            value={selectedRunId}
            onChange={(id) => {
              setSelectedRunId(id);
              setExpandedId(0);
            }}
            options={runsQuery.data.items.map((r) => ({
              value: r.run_id,
              label: r.title.replace(/^Tier A • |^Tier B CUB-200 • |^Game 2 Gridworld • /, ''),
              badge: r.game === 'navigation' ? 'Grid' : 'Ref',
            }))}
          />
        ) : null}
      </Card>

      <HandoffContainer
        stateKey={`${selectedRunId}-${splitFilter}`}
        isLoading={episodesQuery.isLoading}
        skeleton={
          <div className="space-y-3">
            <Skeleton className="h-24 w-full" />
            <Skeleton className="h-24 w-full" />
            <Skeleton className="h-24 w-full" />
          </div>
        }
      >
        {visibleItems.length === 0 ? (
          <DataStateCard
            title="No episodes in this view"
            description="Either all cards in this filter were dismissed or this split has no recorded episodes (Game 2 runs record held-out test trajectories)."
            actionLabel="Reset view & show all"
            onAction={() => {
              setSplitFilter('all');
              useAppStore.setState({ dismissedEpisodes: {} });
            }}
          />
        ) : (
          <MaskedScroller maxHeightClass="max-h-[760px]">
            <div className="space-y-3">
              {visibleItems.map((ep) => {
                const key = `${selectedRunId}:${ep.episode_id}`;
                const isSaved = bookmarks.some((b) => b.key === key);
                const targetCard = ep.candidates?.find((c) => c.is_target);
                return (
                  <SwipeableEpisodeCard
                    key={key}
                    ep={ep}
                    runId={selectedRunId}
                    runTitle={runDetail.data?.title ?? selectedRunId}
                    tier={runDetail.data?.tier ?? 'tier_a'}
                    useEos={runDetail.data?.use_eos ?? ep.game === 'referential'}
                    expanded={expandedId === ep.episode_id}
                    isBookmarked={isSaved}
                    onToggleExpand={() =>
                      setExpandedId((curr) => (curr === ep.episode_id ? null : ep.episode_id))
                    }
                    onBookmark={() => {
                      const added = toggleBookmark({
                        runId: selectedRunId,
                        runTitle: runDetail.data?.title ?? selectedRunId,
                        episodeId: ep.episode_id,
                        game: ep.game,
                        message: ep.message,
                        targetLabel:
                          targetCard?.label ??
                          (ep.game === 'navigation'
                            ? `Gridworld ${ep.total_steps ?? 0} steps`
                            : `Episode #${ep.episode_id}`),
                        correct: ep.correct,
                      });
                      pushToast({
                        title: added
                          ? `Bookmarked Episode #${ep.episode_id}`
                          : `Removed Episode #${ep.episode_id}`,
                        detail: added ? 'Stored in your local Notebook.' : undefined,
                      });
                    }}
                    onDismiss={() => {
                      dismissEpisode(selectedRunId, ep.episode_id);
                      pushToast({ title: `Dismissed Episode #${ep.episode_id}` });
                    }}
                  />
                );
              })}
            </div>
          </MaskedScroller>
        )}
      </HandoffContainer>
    </div>
  );
}
