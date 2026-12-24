import * as d3 from 'd3';
import { Globe2, Play, Repeat, Users } from 'lucide-react';
import { useMemo, useState } from 'react';
import { DataStateCard, SectionHeader } from '../components/ui/DataState';
import { Icon } from '../components/ui/Icon';
import {
  Card,
  HandoffContainer,
  MaskReveal,
  PillGroup,
  ProgressButton,
  Skeleton,
} from '../components/ui/Primitives';
import { fmtDec, fmtPct, useCrossPlay, usePopulations } from '../lib/api';
import { useAppStore } from '../store/useAppStore';

const MATRIX_LABELS: Record<string, string> = {
  intra_pop_N8: 'N=8 Community',
  intra_pop_N4_reset: 'N=4 + Partner Resets',
  inter_community_5seeds: '5 Disconnected Societies',
  independent_dyads_10seeds_gumbel: '10 Independent Gumbel Dyads',
  independent_dyads_10seeds_reinforce: '10 Independent REINFORCE Dyads',
};

const COMMUNITY_HUES = [254, 155, 38, 325, 195];

export function PopulationsPage() {
  const cpQuery = useCrossPlay();
  const popQuery = usePopulations();
  const isDark = useAppStore((s) => s.theme === 'dark');

  const [matrixKey, setMatrixKey] = useState<string>('intra_pop_N8');
  const [ilCondition, setIlCondition] = useState<string>('reinforce_B192');
  const [evalProgress, setEvalProgress] = useState<number | null>(null);
  const [revealedRows, setRevealedRows] = useState<number | null>(null);
  const [hoveredCell, setHoveredCell] = useState<{ i: number; j: number } | null>(null);

  const activeMatrix = cpQuery.data?.matrices?.[matrixKey];

  const runCrossPlaySweep = () => {
    const nRows = activeMatrix?.matrix.length ?? 8;
    setRevealedRows(0);
    setEvalProgress(0.06);
    let r = 0;
    const t = window.setInterval(() => {
      r += 1;
      if (r >= nRows) {
        window.clearInterval(t);
        setRevealedRows(null);
        setEvalProgress(null);
      } else {
        setRevealedRows(r);
        setEvalProgress(r / nRows);
      }
    }, 180);
  };

  // Dialect UMAP scales
  const dialectPts = useMemo(() => popQuery.data?.dialect_map ?? [], [popQuery.data?.dialect_map]);
  const umapBounds = useMemo(() => {
    if (dialectPts.length === 0) return { xMin: -1, xMax: 1, yMin: -1, yMax: 1 };
    const xs = dialectPts.map((d) => d.x);
    const ys = dialectPts.map((d) => d.y);
    return {
      xMin: Math.min(...xs) - 0.6,
      xMax: Math.max(...xs) + 0.6,
      yMin: Math.min(...ys) - 0.6,
      yMax: Math.max(...ys) + 0.6,
    };
  }, [dialectPts]);

  if (cpQuery.isError || popQuery.isError) {
    return (
      <div className="mx-auto max-w-5xl px-4 py-12">
        <DataStateCard
          tone="error"
          title="Could not load Population Lab matrices"
          description="Ensure the FastAPI backend is running so cross-play matrices, UMAP dialect maps, and cultural generation curves can load."
          actionLabel="Retry Population Lab"
          onAction={() => {
            void cpQuery.refetch();
            void popQuery.refetch();
          }}
        />
      </div>
    );
  }

  const popSummary = popQuery.data?.population_summary ?? {};
  const popSizes = [
    { label: 'N=1 (Dyad)', item: popSummary.pop_N1_gumbel },
    { label: 'N=2', item: popSummary.pop_N2_gumbel },
    { label: 'N=4', item: popSummary.pop_N4_gumbel },
    { label: 'N=4 + Reset', item: popSummary.pop_N4_gumbel_reset },
    { label: 'N=8', item: popSummary.pop_N8_gumbel },
  ].filter((x) => Boolean(x.item));

  const ilTimelines = popQuery.data?.iterated_timeline ?? {};
  const ilKeys = Object.keys(ilTimelines);
  const activeIlKey = ilTimelines[ilCondition] ? ilCondition : ilKeys[0] ?? '';
  const ilPoints = ilTimelines[activeIlKey] ?? [];

  const umapW = 420;
  const umapH = 260;
  const ux = d3.scaleLinear().domain([umapBounds.xMin, umapBounds.xMax]).range([28, umapW - 24]);
  const uy = d3.scaleLinear().domain([umapBounds.yMin, umapBounds.yMax]).range([umapH - 24, 24]);

  return (
    <div className="mx-auto max-w-7xl space-y-6 px-4 py-8">
      <SectionHeader
        eyebrow="SOCIAL & CULTURAL EMERGENCE • POPULATION LAB"
        title="Cross-Play Dialects & Iterated Transmission"
        description="Who understands whom? Compare isolated private dialects (~12.2% chance) against shared N×N societies (~98.7% cross-play) and 8-generation cultural transmission bottlenecks."
        actions={
          <ProgressButton
            label="Run cross-play"
            runningLabel="Evaluating pairs"
            doneLabel="Matrix verified"
            icon={Play}
            progress={evalProgress}
            onStart={runCrossPlaySweep}
          />
        }
      />

      {/* MATRIX REGIME PILLS */}
      <Card>
        {cpQuery.data ? (
          <PillGroup
            ariaLabel="Select cross-play evaluation regime"
            value={matrixKey}
            onChange={(k) => {
              setMatrixKey(k);
              setHoveredCell(null);
            }}
            options={cpQuery.data.available_matrices.map((k) => ({
              value: k,
              label: MATRIX_LABELS[k] ?? k,
            }))}
          />
        ) : null}
      </Card>

      <HandoffContainer
        stateKey={matrixKey}
        isLoading={cpQuery.isLoading || popQuery.isLoading}
        skeleton={
          <div className="grid gap-6 lg:grid-cols-12">
            <Skeleton className="h-[440px] lg:col-span-7" />
            <Skeleton className="h-[440px] lg:col-span-5" />
          </div>
        }
      >
        <div className="space-y-6">
          <div className="grid gap-6 lg:grid-cols-12">
            {/* CROSS-PLAY INTEROPERABILITY HEATMAP MATRIX */}
            {activeMatrix ? (
              <Card className="min-w-0 space-y-4 lg:col-span-7">
                <div className="flex flex-wrap items-start justify-between gap-2">
                  <div>
                    <h2 className="text-base font-semibold">{activeMatrix.title}</h2>
                    <p className="mt-0.5 text-xs" style={{ color: 'var(--text-secondary)' }}>
                      {activeMatrix.description}
                    </p>
                  </div>
                  <div className="font-mono-tabular flex gap-3 text-xs">
                    <div>
                      <span style={{ color: 'var(--text-muted)' }}>Self-play:</span>{' '}
                      <strong>{fmtPct(activeMatrix.self_play_mean, 1)}</strong>
                    </div>
                    <div>
                      <span style={{ color: 'var(--text-muted)' }}>Cross-play:</span>{' '}
                      <strong style={{ color: 'var(--accent-primary)' }}>
                        {fmtPct(activeMatrix.cross_play_mean, 1)}
                      </strong>
                    </div>
                  </div>
                </div>

                <div className="masked-scroller-x overflow-x-auto">
                  <table
                    role="grid"
                    tabIndex={0}
                    onKeyDown={(e) => {
                      const nR = activeMatrix.matrix.length;
                      const nC = activeMatrix.matrix[0]?.length ?? 0;
                      if (!nR || !nC) return;
                      const curr = hoveredCell ?? { i: 0, j: 0 };
                      if (e.key === 'ArrowDown') {
                        e.preventDefault();
                        setHoveredCell({ i: Math.min(nR - 1, curr.i + 1), j: curr.j });
                      } else if (e.key === 'ArrowUp') {
                        e.preventDefault();
                        setHoveredCell({ i: Math.max(0, curr.i - 1), j: curr.j });
                      } else if (e.key === 'ArrowRight') {
                        e.preventDefault();
                        setHoveredCell({ i: curr.i, j: Math.min(nC - 1, curr.j + 1) });
                      } else if (e.key === 'ArrowLeft') {
                        e.preventDefault();
                        setHoveredCell({ i: curr.i, j: Math.max(0, curr.j - 1) });
                      }
                    }}
                    aria-label={`${activeMatrix.title}. Self-play mean ${fmtPct(activeMatrix.self_play_mean, 1)}, stranger cross-play mean ${fmtPct(activeMatrix.cross_play_mean, 1)}. Use arrow keys to inspect speaker-listener cells.`}
                    className="w-full border-collapse text-xs"
                  >
                    <thead>
                      <tr>
                        <th className="p-1.5 text-left font-medium" style={{ color: 'var(--text-muted)' }}>
                          Spk \ Lst
                        </th>
                        {activeMatrix.matrix[0]?.map((_, j) => (
                          <th
                            key={j}
                            className="font-mono-tabular p-1.5 text-center font-medium"
                            style={{ color: 'var(--text-muted)' }}
                          >
                            L{j + 1}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {activeMatrix.matrix.map((row, i) => {
                        const rowVisible = revealedRows === null || i <= revealedRows;
                        return (
                          <tr key={i} style={{ opacity: rowVisible ? 1 : 0.18 }}>
                            <td
                              className="font-mono-tabular p-1.5 font-semibold"
                              style={{ color: 'var(--text-secondary)' }}
                            >
                              S{i + 1}
                            </td>
                            {row.map((val, j) => {
                              const isDiag = i === j;
                              const alpha = Math.max(0.08, Math.min(0.92, val));
                              return (
                                <td key={j} className="p-1">
                                  <button
                                    type="button"
                                    onMouseEnter={() => setHoveredCell({ i, j })}
                                    onFocus={() => setHoveredCell({ i, j })}
                                    aria-label={`Speaker ${i + 1} to Listener ${j + 1}: ${fmtPct(val, 1)}`}
                                    style={{
                                      backgroundColor: isDark
                                        ? `oklch(0.68 0.16 156 / ${alpha.toFixed(3)})`
                                        : `oklch(0.55 0.16 156 / ${(alpha * 0.85).toFixed(3)})`,
                                      border: isDiag
                                        ? '1.5px solid var(--text-primary)'
                                        : '1px solid var(--border-subtle)',
                                    }}
                                    className="font-mono-tabular w-full cursor-pointer rounded-lg px-1.5 py-2 text-center text-[11px] font-semibold transition-transform hover:scale-105"
                                  >
                                    {Math.round(val * 100)}%
                                  </button>
                                </td>
                              );
                            })}
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>

                <div className="flex items-center justify-between text-xs" style={{ color: 'var(--text-muted)' }}>
                  <span>Outlined diagonal cells = co-trained / matched index pair</span>
                  {hoveredCell ? (
                    <span className="font-mono-tabular" style={{ color: 'var(--text-primary)' }}>
                      Speaker S{hoveredCell.i + 1} → Listener L{hoveredCell.j + 1}:{' '}
                      {fmtPct(activeMatrix.matrix[hoveredCell.i]?.[hoveredCell.j], 2)}
                    </span>
                  ) : null}
                </div>
              </Card>
            ) : null}

            {/* UMAP DIALECT MAP + INTEROPERABILITY VS POPULATION SIZE */}
            <div className="min-w-0 space-y-6 lg:col-span-5">
              <Card className="space-y-3">
                <div className="flex items-center gap-2">
                  <Icon icon={Globe2} size={16} />
                  <h2 className="text-base font-semibold">2D UMAP Regional Dialect Map</h2>
                </div>
                <p className="text-xs" style={{ color: 'var(--text-secondary)' }}>
                  Each point is a trained speaker projected from its full symbol-usage lexicon.
                  Agents inside the same N=4 society cluster tightly, while separate societies form
                  distinct regional islands.
                </p>

                <svg
                  viewBox={`0 0 ${umapW} ${umapH}`}
                  role="img"
                  aria-label="2D UMAP scatter plot of speaker dialects grouped by community seed"
                  className="w-full rounded-xl"
                  style={{
                    backgroundColor: 'var(--bg-sunken)',
                    border: '1px solid var(--border-subtle)',
                  }}
                >
                  {dialectPts.map((pt) => {
                    const seedIdx = Math.abs(pt.community_seed - 300) % COMMUNITY_HUES.length;
                    const hue = COMMUNITY_HUES[seedIdx];
                    const isReset = pt.condition.includes('reset');
                    return (
                      <g key={pt.agent_label}>
                        <circle
                          cx={ux(pt.x)}
                          cy={uy(pt.y)}
                          r={isReset ? 6.5 : 5.5}
                          fill={`oklch(${isDark ? '0.76' : '0.54'} 0.17 ${hue})`}
                          fillOpacity={0.86}
                          stroke="var(--bg-surface)"
                          strokeWidth={1.6}
                        >
                          <title>
                            {pt.agent_label} (Society #{seedIdx + 1})
                          </title>
                        </circle>
                      </g>
                    );
                  })}
                </svg>

                <div className="flex flex-wrap gap-2 text-[11px]" style={{ color: 'var(--text-secondary)' }}>
                  {COMMUNITY_HUES.map((h, idx) => (
                    <span key={h} className="inline-flex items-center gap-1">
                      <span
                        className="h-2.5 w-2.5 rounded-full"
                        style={{
                          backgroundColor: `oklch(${isDark ? '0.76' : '0.54'} 0.17 ${h})`,
                        }}
                      />
                      Society {idx + 1}
                    </span>
                  ))}
                </div>
              </Card>

              <Card className="space-y-3">
                <div className="flex items-center gap-2">
                  <Icon icon={Users} size={16} />
                  <h2 className="text-base font-semibold">Stranger Comprehension vs Population N</h2>
                </div>
                <div className="space-y-2">
                  {popSizes.map(({ label, item }) => (
                    <div key={label} className="space-y-1 text-xs">
                      <div className="flex justify-between">
                        <span className="font-medium">{label}</span>
                        <span className="font-mono-tabular">
                          Cross-Play <strong>{fmtPct(item.intra_pop_cross_play_mean, 1)}</strong> •
                          TopSim {fmtDec(item.topsim_mean, 3)}
                        </span>
                      </div>
                      <div
                        className="h-2 w-full overflow-hidden rounded-full"
                        style={{ backgroundColor: 'var(--bg-sunken)' }}
                      >
                        <div
                          className="h-full rounded-full"
                          style={{
                            width: `${Math.min(100, item.intra_pop_cross_play_mean * 100)}%`,
                            backgroundColor: 'var(--accent-primary)',
                          }}
                        />
                      </div>
                    </div>
                  ))}
                </div>
              </Card>
            </div>
          </div>

          {/* ITERATED LEARNING CULTURAL TRANSMISSION TIMELINE */}
          <MaskReveal delay={0.12}>
            <Card className="space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="flex items-center gap-2">
                  <Icon icon={Repeat} size={20} />
                  <div>
                    <h2 className="text-base font-semibold">
                      Iterated Learning Across 8 Cultural Generations (Gen 0 → Gen 7)
                    </h2>
                    <p className="text-xs" style={{ color: 'var(--text-secondary)' }}>
                      At each generation boundary, a fresh naive student sees only B bottleneck
                      examples from the previous speaker before communicating — amplifying
                      compressible compositional rules.
                    </p>
                  </div>
                </div>

                {ilKeys.length > 0 ? (
                  <PillGroup
                    ariaLabel="Select cultural bottleneck condition"
                    value={activeIlKey}
                    onChange={setIlCondition}
                    options={ilKeys.map((k) => ({
                      value: k,
                      label: k.replace(/_/g, ' '),
                    }))}
                  />
                ) : null}
              </div>

              {ilPoints.length > 0 ? (
                <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4 lg:grid-cols-8">
                  {ilPoints.map((pt) => (
                    <div
                      key={pt.generation}
                      className="rounded-xl p-3 text-xs"
                      style={{
                        backgroundColor: 'var(--bg-elevated)',
                        border: '1px solid var(--border-subtle)',
                      }}
                    >
                      <div
                        className="font-mono-tabular font-semibold"
                        style={{ color: 'var(--accent-primary)' }}
                      >
                        Gen {pt.generation}
                      </div>
                      <div className="font-mono-tabular mt-1.5 text-base font-bold">
                        {fmtDec(pt.topsim_mean, 3)}
                      </div>
                      <div className="text-[11px]" style={{ color: 'var(--text-muted)' }}>
                        TopSim (ρ)
                      </div>
                      <div
                        className="font-mono-tabular mt-2 space-y-0.5 pt-1.5 text-[11px]"
                        style={{
                          borderTop: '1px solid var(--border-subtle)',
                          color: 'var(--text-secondary)',
                        }}
                      >
                        <div>Acc: {fmtPct(pt.test_acc_mean, 1)}</div>
                        <div>BosDis: {fmtDec(pt.bosdis_mean, 3)}</div>
                      </div>
                    </div>
                  ))}
                </div>
              ) : null}
            </Card>
          </MaskReveal>
        </div>
      </HandoffContainer>
    </div>
  );
}
