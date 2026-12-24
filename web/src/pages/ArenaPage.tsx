import * as d3 from 'd3';
import { Award, ChevronDown, ChevronUp, GitCompare, Sliders } from 'lucide-react';
import { motion } from 'motion/react';
import { useMemo, useState } from 'react';
import { DataStateCard, SectionHeader } from '../components/ui/DataState';
import { Icon, SwapIcon } from '../components/ui/Icon';
import {
  Card,
  HandoffContainer,
  MaskReveal,
  PillGroup,
  RubberSlider,
  Skeleton,
} from '../components/ui/Primitives';
import {
  fmtDec,
  fmtPct,
  formatMethodName,
  type LeaderboardEntry,
  useAblations,
  useLeaderboard,
} from '../lib/api';

type BenchmarkKey = 'TierA_Symbolic' | 'TierB_CUB200' | 'Game2_Gridworld';
type MetricKey =
  | 'test_acc_mean'
  | 'topsim_mean'
  | 'posdis_mean'
  | 'bosdis_mean'
  | 'composite_structure_mean'
  | 'cross_play_mean';

const SWEEP_TITLES: Record<string, string> = {
  vocab_size: 'Vocabulary Size (V)',
  max_len: 'Message Length (L)',
  num_attributes_values: 'World Complexity (F × V_val)',
  num_candidates: 'Distractor Pressure (C)',
  hidden_dim: 'Agent GRU Capacity (Hidden Dim)',
  entropy_coef: 'Speaker Entropy Bonus (β_H)',
  population_size: 'Community Population Size (N)',
  partner_resets: 'Periodic Partner Resets',
  iterated_bottleneck: 'Cultural Bottleneck Size (B)',
};

function getMetricValue(entry: LeaderboardEntry, key: MetricKey): number {
  return entry[key] ?? 0;
}

export function ArenaPage() {
  const lbQuery = useLeaderboard();
  const abQuery = useAblations();

  const [benchmark, setBenchmark] = useState<BenchmarkKey>('TierA_Symbolic');
  const [metric, setMetric] = useState<MetricKey>('test_acc_mean');
  const [compareOpen, setCompareOpen] = useState(true);
  const [methodA, setMethodA] = useState<string>('');
  const [methodB, setMethodB] = useState<string>('');

  const [selectedSweep, setSelectedSweep] = useState<string>('vocab_size');
  const [sliderStep, setSliderStep] = useState<number>(2);

  const benchEntries = useMemo(() => {
    const raw = (lbQuery.data?.entries ?? []).filter((e) => e.benchmark === benchmark);
    return [...raw].sort((a, b) => getMetricValue(b, metric) - getMetricValue(a, metric));
  }, [benchmark, lbQuery.data?.entries, metric]);

  const activeA = useMemo(
    () => benchEntries.find((e) => e.method === methodA) ?? benchEntries[0],
    [benchEntries, methodA],
  );
  const activeB = useMemo(
    () => benchEntries.find((e) => e.method === methodB) ?? benchEntries[1] ?? benchEntries[0],
    [benchEntries, methodB],
  );

  const benchPaired = useMemo(
    () => (lbQuery.data?.paired_tests ?? []).filter((p) => p.benchmark === benchmark),
    [benchmark, lbQuery.data?.paired_tests],
  );

  const sweepPoints = useMemo(() => {
    return abQuery.data?.sweeps?.[selectedSweep] ?? [];
  }, [abQuery.data?.sweeps, selectedSweep]);

  const clampedSliderIdx = Math.max(0, Math.min(sweepPoints.length - 1, sliderStep));
  const activeSweepPt = sweepPoints[clampedSliderIdx];

  if (lbQuery.isError || abQuery.isError) {
    return (
      <div className="mx-auto max-w-5xl px-4 py-12">
        <DataStateCard
          tone="error"
          title="Could not load Method Arena leaderboard"
          description="Verify that the FastAPI server is running on port 8000 so locked multi-seed evaluations and ablations can be displayed."
          actionLabel="Retry Method Arena"
          onAction={() => {
            void lbQuery.refetch();
            void abQuery.refetch();
          }}
        />
      </div>
    );
  }

  const isPercentMetric = metric === 'test_acc_mean' || metric === 'cross_play_mean';
  const maxVal = Math.max(
    1,
    ...benchEntries.map((e) => getMetricValue(e, metric)),
  );

  // D3 SVG scales for ablation dual-curve
  const svgW = 560;
  const svgH = 220;
  const pad = { top: 20, right: 24, bottom: 36, left: 44 };
  const xScale = d3
    .scalePoint<string>()
    .domain(sweepPoints.map((p) => p.param_label))
    .range([pad.left, svgW - pad.right])
    .padding(0.25);
  const yScale = d3
    .scaleLinear()
    .domain([0, 1])
    .range([svgH - pad.bottom, pad.top]);

  const accLine = d3
    .line<(typeof sweepPoints)[number]>()
    .x((d) => xScale(d.param_label) ?? pad.left)
    .y((d) => yScale(d.test_acc_mean))
    .curve(d3.curveMonotoneX);

  const topsimLine = d3
    .line<(typeof sweepPoints)[number]>()
    .x((d) => xScale(d.param_label) ?? pad.left)
    .y((d) => yScale(Math.max(0, d.topsim_mean)))
    .curve(d3.curveMonotoneX);

  return (
    <div className="mx-auto max-w-7xl space-y-6 px-4 py-8">
      <SectionHeader
        eyebrow="STATISTICAL LEADERBOARD • METHOD ARENA"
        title="Multi-Seed Comparison & 9-Axis Ablations"
        description="Zero-test-leakage Optuna-tuned methods evaluated on locked compositional test combinations and unseen bird species, with 95% bootstrap confidence intervals and Wilcoxon-Holm paired tests."
      />

      {/* BENCHMARK & METRIC PILL SELECTORS */}
      <Card className="space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <PillGroup
            ariaLabel="Select benchmark domain"
            value={benchmark}
            onChange={(next) => {
              setBenchmark(next);
              setMethodA('');
              setMethodB('');
            }}
            options={[
              { value: 'TierA_Symbolic', label: 'Tier A Symbolic', badge: '10 seeds' },
              { value: 'TierB_CUB200', label: 'Tier B CUB-200 Birds', badge: '5 seeds' },
              { value: 'Game2_Gridworld', label: 'Game 2 Gridworld MARL', badge: '5 seeds' },
            ]}
          />
        </div>

        <PillGroup
          ariaLabel="Rank leaderboard by metric"
          value={metric}
          onChange={setMetric}
          options={[
            { value: 'test_acc_mean', label: 'Held-Out Accuracy' },
            { value: 'topsim_mean', label: 'TopSim (ρ)' },
            { value: 'posdis_mean', label: 'PosDis' },
            { value: 'bosdis_mean', label: 'BosDis' },
            { value: 'composite_structure_mean', label: 'Composite Structure' },
            { value: 'cross_play_mean', label: benchmark === 'Game2_Gridworld' ? 'Comm Gain' : 'Cross-Play' },
          ]}
        />
      </Card>

      <HandoffContainer
        stateKey={`${benchmark}-${metric}`}
        isLoading={lbQuery.isLoading}
        skeleton={
          <div className="space-y-4">
            <Skeleton className="h-72 w-full" />
            <Skeleton className="h-64 w-full" />
          </div>
        }
      >
        <div className="space-y-6">
          {/* LEADERBOARD TABLE WITH 95% BOOTSTRAP CI WHISKERS */}
          <Card className="space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Icon icon={Award} size={20} />
                <h2 className="text-base font-semibold">
                  Ranked Methods ({benchmark.replace(/_/g, ' ')})
                </h2>
              </div>
              <span className="font-mono-tabular text-xs" style={{ color: 'var(--text-muted)' }}>
                Chance = {benchmark === 'Game2_Gridworld' ? '25.0% blind ceiling' : '12.5% (1/8)'}
                {benchmark === 'TierB_CUB200' ? ' • Continuous ResNet-50 Bound = 75.4%' : ''}
              </span>
            </div>

            <div className="space-y-3">
              {benchEntries.map((entry, idx) => {
                const val = getMetricValue(entry, metric);
                const ciLow =
                  metric === 'test_acc_mean'
                    ? entry.test_acc_ci_low
                    : metric === 'topsim_mean'
                      ? entry.topsim_ci_low
                      : null;
                const ciHigh =
                  metric === 'test_acc_mean'
                    ? entry.test_acc_ci_high
                    : metric === 'topsim_mean'
                      ? entry.topsim_ci_high
                      : null;
                const barW = Math.max(4, (val / maxVal) * 100);

                return (
                  <div
                    key={entry.method}
                    className="rounded-xl p-3.5"
                    style={{
                      backgroundColor: idx === 0 ? 'var(--accent-soft)' : 'var(--bg-elevated)',
                      border:
                        idx === 0
                          ? '1.5px solid var(--border-accent)'
                          : '1px solid var(--border-subtle)',
                    }}
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2 text-sm">
                      <div className="flex items-center gap-2.5">
                        <span
                          className="font-mono-tabular inline-flex h-6 w-6 items-center justify-center rounded-md text-xs font-bold"
                          style={{
                            backgroundColor: 'var(--bg-surface)',
                            border: '1px solid var(--border-subtle)',
                          }}
                        >
                          {idx + 1}
                        </span>
                        <span className="font-semibold">{formatMethodName(entry.method)}</span>
                        <span className="font-mono-tabular text-xs" style={{ color: 'var(--text-muted)' }}>
                          ({entry.num_seeds} seeds • IQM {fmtPct(entry.test_acc_iqm, 1)})
                        </span>
                      </div>

                      <div className="font-mono-tabular flex items-center gap-2 font-bold">
                        <span className="text-base">
                          {isPercentMetric ? fmtPct(val, 2) : fmtDec(val, 4)}
                        </span>
                        {ciLow !== null && ciHigh !== null ? (
                          <span className="text-xs font-normal" style={{ color: 'var(--text-secondary)' }}>
                            [
                            {isPercentMetric
                              ? `${fmtPct(ciLow, 1)}, ${fmtPct(ciHigh, 1)}`
                              : `${fmtDec(ciLow, 3)}, ${fmtDec(ciHigh, 3)}`}
                            ]
                          </span>
                        ) : null}
                      </div>
                    </div>

                    {/* Visual Bar + 95% CI Whisker */}
                    <div
                      className="relative mt-2.5 h-2.5 w-full overflow-hidden rounded-full"
                      style={{ backgroundColor: 'var(--bg-sunken)' }}
                    >
                      <div
                        className="h-full rounded-full transition-all duration-300"
                        style={{
                          width: `${Math.min(100, barW)}%`,
                          backgroundColor: 'var(--accent-primary)',
                        }}
                      />
                      {ciLow !== null && ciHigh !== null ? (
                        <div
                          aria-hidden="true"
                          className="absolute top-1/2 h-1.5 -translate-y-1/2 rounded-full"
                          style={{
                            left: `${Math.max(0, (ciLow / maxVal) * 100)}%`,
                            width: `${Math.max(1.5, ((ciHigh - ciLow) / maxVal) * 100)}%`,
                            backgroundColor: 'var(--text-primary)',
                            opacity: 0.7,
                          }}
                        />
                      ) : null}
                    </div>

                    {/* All-Metric Sub-Strip */}
                    <div
                      className="font-mono-tabular mt-2.5 flex flex-wrap gap-x-4 gap-y-1 text-[11px]"
                      style={{ color: 'var(--text-secondary)' }}
                    >
                      <span>Acc: {fmtPct(entry.test_acc_mean, 2)}</span>
                      <span>TopSim: {fmtDec(entry.topsim_mean, 3)}</span>
                      <span>PosDis: {fmtDec(entry.posdis_mean, 3)}</span>
                      <span>BosDis: {fmtDec(entry.bosdis_mean, 3)}</span>
                      <span>
                        {benchmark === 'Game2_Gridworld' ? 'Comm Gain' : 'Cross-Play'}:{' '}
                        {fmtPct(entry.cross_play_mean, 1)}
                      </span>
                    </div>
                  </div>
                );
              })}
            </div>

            {/* Paired Wilcoxon-Holm Summary */}
            {benchPaired.length > 0 ? (
              <div
                className="rounded-xl p-3 text-xs"
                style={{
                  backgroundColor: 'var(--bg-sunken)',
                  border: '1px solid var(--border-subtle)',
                  color: 'var(--text-secondary)',
                }}
              >
                <strong style={{ color: 'var(--text-primary)' }}>
                  Paired Matched-Seed Wilcoxon Signed-Rank Tests (Holm-Bonferroni):
                </strong>{' '}
                {benchPaired
                  .map(
                    (p) =>
                      `${formatMethodName(p.reference_method)} vs ${formatMethodName(p.compared_method)} (Δ=${(p.mean_diff_ref_minus_comp * 100).toFixed(2)}%, p_Holm=${p.p_value_holm.toFixed(4)})`,
                  )
                  .join(' • ')}
              </div>
            ) : null}
          </Card>

          {/* EXPANDING SIDE-BY-SIDE METHOD COMPARISON CARD */}
          <motion.div
            layout
            style={{
              backgroundColor: 'var(--bg-surface)',
              border: '1px solid var(--border-subtle)',
              boxShadow: 'var(--shadow-card)',
            }}
            className="rounded-2xl p-5"
          >
            <div className="flex items-center justify-between gap-3">
              <button
                type="button"
                onClick={() => setCompareOpen((o) => !o)}
                aria-expanded={compareOpen}
                className="flex flex-1 cursor-pointer items-center gap-2.5 text-left"
              >
                <Icon icon={GitCompare} size={20} />
                <div>
                  <div className="text-base font-semibold">
                    Side-by-Side Head-to-Head Method Comparator
                  </div>
                  <div className="text-xs" style={{ color: 'var(--text-secondary)' }}>
                    Compare accuracy, compositional structure, and social interoperability between
                    any two methods
                  </div>
                </div>
              </button>
              <button
                type="button"
                aria-label="Toggle method comparison card"
                onClick={() => setCompareOpen((o) => !o)}
                style={{
                  backgroundColor: 'var(--bg-elevated)',
                  border: '1px solid var(--border-subtle)',
                }}
                className="inline-flex min-h-11 min-w-11 cursor-pointer items-center justify-center rounded-xl"
              >
                <SwapIcon
                  stateKey={compareOpen ? 'open' : 'closed'}
                  icon={compareOpen ? ChevronUp : ChevronDown}
                  size={20}
                />
              </button>
            </div>

            {compareOpen && activeA && activeB ? (
              <div className="mt-5 space-y-4 pt-4" style={{ borderTop: '1px solid var(--border-subtle)' }}>
                <div className="grid gap-3 sm:grid-cols-2">
                  <div>
                    <label
                      htmlFor="cmp-method-a"
                      className="mb-1 block text-xs font-medium"
                      style={{ color: 'var(--text-muted)' }}
                    >
                      Method A
                    </label>
                    <select
                      id="cmp-method-a"
                      value={activeA.method}
                      onChange={(e) => setMethodA(e.target.value)}
                      style={{
                        backgroundColor: 'var(--bg-elevated)',
                        border: '1px solid var(--border-subtle)',
                        color: 'var(--text-primary)',
                      }}
                      className="min-h-11 w-full rounded-xl px-3 text-sm"
                    >
                      {benchEntries.map((e) => (
                        <option key={e.method} value={e.method}>
                          {formatMethodName(e.method)}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label
                      htmlFor="cmp-method-b"
                      className="mb-1 block text-xs font-medium"
                      style={{ color: 'var(--text-muted)' }}
                    >
                      Method B
                    </label>
                    <select
                      id="cmp-method-b"
                      value={activeB.method}
                      onChange={(e) => setMethodB(e.target.value)}
                      style={{
                        backgroundColor: 'var(--bg-elevated)',
                        border: '1px solid var(--border-subtle)',
                        color: 'var(--text-primary)',
                      }}
                      className="min-h-11 w-full rounded-xl px-3 text-sm"
                    >
                      {benchEntries.map((e) => (
                        <option key={e.method} value={e.method}>
                          {formatMethodName(e.method)}
                        </option>
                      ))}
                    </select>
                  </div>
                </div>

                <div className="grid gap-2.5 sm:grid-cols-3 lg:grid-cols-6">
                  {(
                    [
                      ['Held-Out Acc', 'test_acc_mean', true],
                      ['TopSim (ρ)', 'topsim_mean', false],
                      ['PosDis', 'posdis_mean', false],
                      ['BosDis', 'bosdis_mean', false],
                      ['Structure', 'composite_structure_mean', false],
                      ['Cross-Play', 'cross_play_mean', true],
                    ] as const
                  ).map(([lbl, k, pct]) => {
                    const va = activeA[k];
                    const vb = activeB[k];
                    const diff = va - vb;
                    return (
                      <div
                        key={k}
                        className="rounded-xl p-3 text-xs"
                        style={{
                          backgroundColor: 'var(--bg-sunken)',
                          border: '1px solid var(--border-subtle)',
                        }}
                      >
                        <div style={{ color: 'var(--text-muted)' }}>{lbl}</div>
                        <div className="font-mono-tabular mt-1 font-bold">
                          A: {pct ? fmtPct(va, 1) : fmtDec(va, 3)}
                        </div>
                        <div className="font-mono-tabular font-semibold" style={{ color: 'var(--text-secondary)' }}>
                          B: {pct ? fmtPct(vb, 1) : fmtDec(vb, 3)}
                        </div>
                        <div
                          className="font-mono-tabular mt-1 text-[11px] font-semibold"
                          style={{
                            color:
                              Math.abs(diff) < 1e-4
                                ? 'var(--text-muted)'
                                : diff > 0
                                  ? 'var(--status-success)'
                                  : 'var(--status-warning)',
                          }}
                        >
                          Δ {diff >= 0 ? '+' : ''}
                          {pct ? `${(diff * 100).toFixed(1)}%` : diff.toFixed(3)}
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            ) : null}
          </motion.div>

          {/* 9-AXIS ABLATION EXPLORER WITH RUBBER-BAND SLIDER */}
          <MaskReveal delay={0.1}>
            <Card className="space-y-5">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="flex items-center gap-2">
                  <Icon icon={Sliders} size={20} />
                  <div>
                    <h2 className="text-base font-semibold">9-Axis Controlled Ablation Explorer</h2>
                    <p className="text-xs" style={{ color: 'var(--text-secondary)' }}>
                      Scrub channel capacity (V, L), population size (N), cultural bottleneck (B),
                      distractor count (C), and entropy pressure.
                    </p>
                  </div>
                </div>
              </div>

              {abQuery.data ? (
                <PillGroup
                  ariaLabel="Select ablation sweep axis"
                  value={selectedSweep}
                  onChange={(sw) => {
                    setSelectedSweep(sw);
                    setSliderStep(0);
                  }}
                  options={abQuery.data.available_sweeps.map((sw) => ({
                    value: sw,
                    label: SWEEP_TITLES[sw] ?? sw,
                  }))}
                />
              ) : null}

              {sweepPoints.length > 0 ? (
                <div className="grid gap-6 lg:grid-cols-12">
                  <div className="space-y-4 lg:col-span-5">
                    <RubberSlider
                      label={`${SWEEP_TITLES[selectedSweep] ?? selectedSweep} (Rubber-band ends)`}
                      min={0}
                      max={Math.max(0, sweepPoints.length - 1)}
                      step={1}
                      value={clampedSliderIdx}
                      valueLabel={activeSweepPt?.param_label ?? ''}
                      onChange={setSliderStep}
                    />

                    {activeSweepPt ? (
                      <div
                        className="grid grid-cols-2 gap-2.5 rounded-xl p-4"
                        style={{
                          backgroundColor: 'var(--bg-elevated)',
                          border: '1px solid var(--border-subtle)',
                        }}
                      >
                        <div>
                          <div className="text-xs" style={{ color: 'var(--text-muted)' }}>
                            Held-Out Accuracy
                          </div>
                          <div className="font-mono-tabular mt-0.5 text-xl font-bold">
                            {fmtPct(activeSweepPt.test_acc_mean, 2)}
                          </div>
                          <div className="font-mono-tabular text-[11px]" style={{ color: 'var(--text-muted)' }}>
                            ±{fmtPct(activeSweepPt.test_acc_std, 2)} ({activeSweepPt.num_seeds} seeds)
                          </div>
                        </div>
                        <div>
                          <div className="text-xs" style={{ color: 'var(--text-muted)' }}>
                            TopSim (ρ)
                          </div>
                          <div className="font-mono-tabular mt-0.5 text-xl font-bold">
                            {fmtDec(activeSweepPt.topsim_mean, 3)}
                          </div>
                          <div className="font-mono-tabular text-[11px]" style={{ color: 'var(--text-muted)' }}>
                            BosDis {fmtDec(activeSweepPt.bosdis_mean, 3)} • PosDis{' '}
                            {fmtDec(activeSweepPt.posdis_mean, 3)}
                          </div>
                        </div>
                      </div>
                    ) : null}
                  </div>

                  {/* Dual-Curve SVG Ablation Chart */}
                  <div className="lg:col-span-7">
                    <svg
                      viewBox={`0 0 ${svgW} ${svgH}`}
                      role="img"
                      aria-label={`Ablation curves for ${SWEEP_TITLES[selectedSweep] ?? selectedSweep}`}
                      className="w-full rounded-xl p-2"
                      style={{
                        backgroundColor: 'var(--bg-sunken)',
                        border: '1px solid var(--border-subtle)',
                      }}
                    >
                      {[0, 0.25, 0.5, 0.75, 1.0].map((tick) => (
                        <g key={tick}>
                          <line
                            x1={pad.left}
                            x2={svgW - pad.right}
                            y1={yScale(tick)}
                            y2={yScale(tick)}
                            stroke="var(--border-subtle)"
                            strokeDasharray="3 3"
                          />
                          <text
                            x={pad.left - 8}
                            y={yScale(tick) + 4}
                            textAnchor="end"
                            fontSize="10"
                            fill="var(--text-muted)"
                          >
                            {tick.toFixed(2)}
                          </text>
                        </g>
                      ))}

                      <path
                        d={accLine(sweepPoints) ?? ''}
                        fill="none"
                        stroke="var(--accent-primary)"
                        strokeWidth={2.6}
                      />
                      <path
                        d={topsimLine(sweepPoints) ?? ''}
                        fill="none"
                        stroke="var(--status-success)"
                        strokeWidth={2.4}
                        strokeDasharray="5 3"
                      />

                      {sweepPoints.map((pt, i) => {
                        const cx = xScale(pt.param_label) ?? pad.left;
                        const active = i === clampedSliderIdx;
                        return (
                          <g
                            key={pt.param_label}
                            className="cursor-pointer"
                            onClick={() => setSliderStep(i)}
                          >
                            <circle
                              cx={cx}
                              cy={yScale(pt.test_acc_mean)}
                              r={active ? 6 : 4}
                              fill="var(--accent-primary)"
                              stroke="var(--bg-surface)"
                              strokeWidth={1.8}
                            />
                            <circle
                              cx={cx}
                              cy={yScale(Math.max(0, pt.topsim_mean))}
                              r={active ? 6 : 4}
                              fill="var(--status-success)"
                              stroke="var(--bg-surface)"
                              strokeWidth={1.8}
                            />
                            <text
                              x={cx}
                              y={svgH - 10}
                              textAnchor="middle"
                              fontSize="10"
                              fontWeight={active ? '700' : '500'}
                              fill={active ? 'var(--text-primary)' : 'var(--text-muted)'}
                            >
                              {pt.param_label}
                            </text>
                          </g>
                        );
                      })}
                    </svg>
                    <div className="mt-1.5 flex items-center justify-end gap-4 text-xs" style={{ color: 'var(--text-secondary)' }}>
                      <span className="inline-flex items-center gap-1.5">
                        <span
                          className="h-2.5 w-2.5 rounded-full"
                          style={{ backgroundColor: 'var(--accent-primary)' }}
                        />
                        Held-Out Accuracy
                      </span>
                      <span className="inline-flex items-center gap-1.5">
                        <span
                          className="h-2.5 w-2.5 rounded-full"
                          style={{ backgroundColor: 'var(--status-success)' }}
                        />
                        Topographic Similarity (TopSim)
                      </span>
                    </div>
                  </div>
                </div>
              ) : null}
            </Card>
          </MaskReveal>
        </div>
      </HandoffContainer>
    </div>
  );
}
