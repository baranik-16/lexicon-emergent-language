import * as d3 from 'd3';
import { Activity } from 'lucide-react';
import { useMemo, useState } from 'react';
import { DataStateCard, SectionHeader } from '../components/ui/DataState';
import { Icon } from '../components/ui/Icon';
import { Card, HandoffContainer, MaskReveal, PillGroup, Skeleton } from '../components/ui/Primitives';
import { fmtDec, type PhaseMarker, type RewardPoint, useRunReward, useRuns } from '../lib/api';
import { useAppStore } from '../store/useAppStore';

type TrackKey = keyof Pick<
  RewardPoint,
  | 'task_reward'
  | 'entropy_bonus'
  | 'length_penalty'
  | 'speaker_entropy'
  | 'mean_length'
  | 'train_acc'
  | 'val_acc'
  | 'loss'
>;

const TRACKS: { key: TrackKey; label: string; hue: number }[] = [
  { key: 'task_reward', label: 'Task reward', hue: 258 },
  { key: 'entropy_bonus', label: 'Entropy bonus', hue: 155 },
  { key: 'length_penalty', label: 'Length / step penalty', hue: 24 },
  { key: 'speaker_entropy', label: 'Speaker entropy (nats)', hue: 300 },
  { key: 'mean_length', label: 'Mean message length', hue: 70 },
  { key: 'train_acc', label: 'Train accuracy', hue: 200 },
  { key: 'val_acc', label: 'Validation accuracy', hue: 120 },
  { key: 'loss', label: 'Loss', hue: 340 },
];

const W = 900;
const TRACK_H = 74;
const PAD_L = 150;
const PAD_R = 16;

interface TrackProps {
  curve: RewardPoint[];
  track: (typeof TRACKS)[number];
  markers: PhaseMarker[];
  xScale: d3.ScaleLinear<number, number>;
  hoverStep: number | null;
  isDark: boolean;
}

function Track({ curve, track, markers, xScale, hoverStep, isDark }: TrackProps) {
  const pts = curve
    .map((p) => ({ step: p.step, v: p[track.key] }))
    .filter((p): p is { step: number; v: number } => typeof p.v === 'number' && !Number.isNaN(p.v));
  if (pts.length === 0) return null;
  const ext = d3.extent(pts, (p) => p.v) as [number, number];
  const lo = ext[0] === ext[1] ? ext[0] - 0.5 : ext[0];
  const hi = ext[0] === ext[1] ? ext[1] + 0.5 : ext[1];
  const y = d3.scaleLinear().domain([lo, hi]).range([TRACK_H - 10, 10]);
  const line = d3
    .line<{ step: number; v: number }>()
    .x((d) => xScale(d.step))
    .y((d) => y(d.v))
    .curve(d3.curveMonotoneX);
  const color = `oklch(${isDark ? 0.76 : 0.52} 0.16 ${track.hue})`;
  const hoverPt =
    hoverStep !== null
      ? pts.reduce((best, p) => (Math.abs(p.step - hoverStep) < Math.abs(best.step - hoverStep) ? p : best), pts[0])
      : null;

  return (
    <g>
      <rect x={PAD_L} y={2} width={W - PAD_L - PAD_R} height={TRACK_H - 4} rx={8} fill="var(--bg-sunken)" />
      <text x={8} y={TRACK_H / 2 - 4} fontSize="11" fontWeight="600" fill="var(--text-primary)">
        {track.label}
      </text>
      <text x={8} y={TRACK_H / 2 + 12} fontSize="10" fill="var(--text-muted)" className="font-mono-tabular">
        {hoverPt ? fmtDec(hoverPt.v, 4) : `${fmtDec(ext[0], 3)} → ${fmtDec(ext[1], 3)}`}
      </text>
      {markers.map((m) => (
        <line
          key={`${track.key}-${m.step}-${m.kind}`}
          x1={xScale(m.step)}
          x2={xScale(m.step)}
          y1={4}
          y2={TRACK_H - 4}
          stroke="var(--border-strong)"
          strokeDasharray="3 3"
        />
      ))}
      <path d={line(pts) ?? ''} fill="none" stroke={color} strokeWidth={2} />
      {hoverPt ? <circle cx={xScale(hoverPt.step)} cy={y(hoverPt.v)} r={4} fill={color} stroke="var(--bg-surface)" strokeWidth={1.5} /> : null}
    </g>
  );
}

export function RewardLensPage() {
  const runsQuery = useRuns();
  const selectedRunId = useAppStore((s) => s.selectedRunId);
  const setSelectedRunId = useAppStore((s) => s.setSelectedRunId);
  const isDark = useAppStore((s) => s.theme === 'dark');
  const reward = useRunReward(selectedRunId);
  const [hoverStep, setHoverStep] = useState<number | null>(null);

  const curve = useMemo(() => reward.data?.curve ?? [], [reward.data?.curve]);
  const markers = useMemo(() => reward.data?.phase_markers ?? [], [reward.data?.phase_markers]);
  const xScale = useMemo(() => {
    const ext = d3.extent(curve, (p) => p.step) as [number | undefined, number | undefined];
    return d3
      .scaleLinear()
      .domain([ext[0] ?? 0, ext[1] ?? 1])
      .range([PAD_L + 8, W - PAD_R - 8]);
  }, [curve]);

  const visibleTracks = TRACKS.filter((t) => curve.some((p) => typeof p[t.key] === 'number'));
  const totalH = visibleTracks.length * TRACK_H + 30;

  if (reward.isError || runsQuery.isError) {
    return (
      <div className="mx-auto max-w-5xl px-4 py-12">
        <DataStateCard
          tone="error"
          title="Could not load reward timelines"
          description="Make sure the FastAPI server is running so per-run reward component logs can be read from /artifacts."
          actionLabel="Retry"
          onAction={() => void reward.refetch()}
        />
      </div>
    );
  }

  return (
    <div className="mx-auto max-w-7xl space-y-6 px-4 py-8">
      <SectionHeader
        eyebrow="TRAINING DYNAMICS • REWARD LENS"
        title="Reward Components Over Training"
        description="Every reward term is logged separately. Hover the timeline to read synchronized values; dashed verticals mark detected emergence jumps, cultural bottlenecks, and partner resets."
      />

      <Card>
        {runsQuery.data ? (
          <PillGroup
            ariaLabel="Select run for reward timeline"
            value={selectedRunId}
            onChange={setSelectedRunId}
            options={runsQuery.data.items.map((r) => ({
              value: r.run_id,
              label: r.title.replace(/^Tier A • |^Tier B CUB-200 • |^Game 2 Gridworld • /, ''),
            }))}
          />
        ) : null}
      </Card>

      <HandoffContainer
        stateKey={selectedRunId}
        isLoading={reward.isLoading}
        skeleton={<Skeleton className="h-[640px] w-full" />}
      >
        <div className="space-y-6">
          <MaskReveal>
            <Card className="space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <Icon icon={Activity} size={20} />
                  <h2 className="text-base font-semibold">{reward.data?.title}</h2>
                </div>
                <span className="font-mono-tabular text-xs" style={{ color: 'var(--text-muted)' }}>
                  {curve.length} logged steps • {markers.length} phase markers
                  {hoverStep !== null ? ` • step ${hoverStep}` : ''}
                </span>
              </div>
              <div className="masked-scroller-x overflow-x-auto">
                <svg
                  viewBox={`0 0 ${W} ${totalH}`}
                  role="img"
                  aria-label={`Stacked reward timeline with ${visibleTracks.length} tracks over ${curve.length} steps`}
                  className="w-full min-w-[640px]"
                  onMouseMove={(e) => {
                    const rect = e.currentTarget.getBoundingClientRect();
                    const xView = ((e.clientX - rect.left) / rect.width) * W;
                    if (xView < PAD_L) {
                      setHoverStep(null);
                      return;
                    }
                    setHoverStep(Math.round(xScale.invert(xView)));
                  }}
                  onMouseLeave={() => setHoverStep(null)}
                >
                  {visibleTracks.map((t, i) => (
                    <g key={t.key} transform={`translate(0, ${i * TRACK_H})`}>
                      <Track
                        curve={curve}
                        track={t}
                        markers={markers}
                        xScale={xScale}
                        hoverStep={hoverStep}
                        isDark={isDark}
                      />
                    </g>
                  ))}
                  {hoverStep !== null ? (
                    <line
                      x1={xScale(hoverStep)}
                      x2={xScale(hoverStep)}
                      y1={0}
                      y2={visibleTracks.length * TRACK_H}
                      stroke="var(--accent-primary)"
                      strokeOpacity={0.5}
                    />
                  ) : null}
                  {xScale.ticks(8).map((tk) => (
                    <text
                      key={tk}
                      x={xScale(tk)}
                      y={totalH - 8}
                      textAnchor="middle"
                      fontSize="10"
                      fill="var(--text-muted)"
                    >
                      {tk}
                    </text>
                  ))}
                </svg>
              </div>
            </Card>
          </MaskReveal>

          {markers.length > 0 ? (
            <Card className="space-y-2">
              <h3 className="text-sm font-semibold">Phase markers</h3>
              <ul className="grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
                {markers.map((m) => (
                  <li key={`${m.step}-${m.kind}-${m.label}`}>
                    <button
                      type="button"
                      onClick={() => setHoverStep(m.step)}
                      className="flex min-h-11 w-full cursor-pointer items-center justify-between gap-2 rounded-xl px-3 py-2 text-left text-xs"
                      style={{ backgroundColor: 'var(--bg-elevated)', border: '1px solid var(--border-subtle)' }}
                    >
                      <span>{m.label}</span>
                      <span className="font-mono-tabular" style={{ color: 'var(--text-muted)' }}>
                        step {m.step}
                      </span>
                    </button>
                  </li>
                ))}
              </ul>
            </Card>
          ) : null}
        </div>
      </HandoffContainer>
    </div>
  );
}
