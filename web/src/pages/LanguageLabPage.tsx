import { BookmarkPlus, Eye, Play, Sparkles, X } from 'lucide-react';
import { useEffect, useMemo, useRef, useState } from 'react';
import {
  DataStateCard,
  SectionHeader,
  SemanticObjectCard,
} from '../components/ui/DataState';
import { DecodeText } from '../components/ui/DecodeText';
import { Icon, SwapIcon } from '../components/ui/Icon';
import {
  Button,
  Card,
  HandoffContainer,
  Input,
  MaskedScroller,
  MaskReveal,
  PillGroup,
  ProgressButton,
  RubberSlider,
  Skeleton,
} from '../components/ui/Primitives';
import { MessageString, SymbolChip } from '../components/ui/SymbolChip';
import {
  fmtDec,
  fmtPct,
  type LanguageCheckpointResponse,
  useRunDetail,
  useRunLanguage,
  useRuns,
} from '../lib/api';
import { getSymbolVisual } from '../lib/symbols';
import { useAppStore } from '../store/useAppStore';

type TierFilter = 'all' | 'tier_a' | 'tier_b' | 'gridworld';

interface MatrixCanvasProps {
  data: LanguageCheckpointResponse;
  useEos: boolean;
  isDark: boolean;
  focusedSymbolId: number | null;
  onSelectSymbol: (symbolId: number) => void;
}

/**
 * High-FPS HiDPI HTML5 Canvas Message-Meaning Matrix paired with an accessible
 * keyboard-navigable cell overlay (arrow-key traversal + ARIA summary + Stage-the-Focus).
 */
function MessageMeaningCanvas({
  data,
  useEos,
  isDark,
  focusedSymbolId,
  onSelectSymbol,
}: MatrixCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [activeCell, setActiveCell] = useState<{ r: number; c: number }>({ r: 0, c: 0 });

  const mm = data.message_meaning_matrix;
  const rows = mm.row_labels;
  const numRows = rows.length;
  const numCols = data.max_len;

  const rowH = 28;
  const labelW = 196;
  const colW = Math.max(76, Math.floor(380 / Math.max(numCols, 1)));
  const headerH = 30;
  const totalW = labelW + numCols * colW + 8;
  const totalH = headerH + numRows * rowH + 8;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = typeof window !== 'undefined' ? window.devicePixelRatio || 1 : 1;
    canvas.width = Math.floor(totalW * dpr);
    canvas.height = Math.floor(totalH * dpr);
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, totalW, totalH);

    ctx.font = '600 11px Inter, system-ui, sans-serif';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = isDark ? 'rgba(225, 228, 240, 0.72)' : 'rgba(42, 46, 66, 0.72)';

    for (let c = 0; c < numCols; c++) {
      const cx = labelW + c * colW + colW / 2;
      ctx.textAlign = 'center';
      ctx.fillText(`Pos ${c}`, cx, headerH / 2);
    }

    for (let r = 0; r < numRows; r++) {
      const y = headerH + r * rowH;
      const rowHasFocused =
        focusedSymbolId === null ||
        mm.dominant_symbol_grid[r]?.some((s) => s === focusedSymbolId);

      ctx.save();
      ctx.globalAlpha = rowHasFocused ? 0.92 : 0.25;
      ctx.textAlign = 'left';
      ctx.font = '500 11px JetBrains Mono, monospace';
      ctx.fillStyle = isDark ? 'rgba(235, 238, 248, 0.88)' : 'rgba(32, 36, 54, 0.88)';
      const cleanLabel = rows[r].replace(/^has_/, '').slice(0, 25);
      ctx.fillText(cleanLabel, 6, y + rowH / 2);
      ctx.restore();

      for (let c = 0; c < numCols; c++) {
        const sym = mm.dominant_symbol_grid[r]?.[c] ?? 0;
        const prob = mm.dominant_prob_grid[r]?.[c] ?? 0;
        const vis = getSymbolVisual(sym, isDark, useEos);
        const isDimmed = focusedSymbolId !== null && sym !== focusedSymbolId;
        const isSelectedCell = activeCell.r === r && activeCell.c === c;

        const x = labelW + c * colW + 3;
        const cellW = colW - 6;
        const cellH = rowH - 4;
        const cy = y + 2;

        ctx.save();
        ctx.globalAlpha = isDimmed ? 0.14 : Math.max(0.24, Math.min(0.96, 0.22 + prob * 0.78));
        ctx.fillStyle = vis.solidCell;
        ctx.beginPath();
        ctx.roundRect(x, cy, cellW, cellH, 6);
        ctx.fill();
        ctx.restore();

        if (isSelectedCell || (focusedSymbolId !== null && sym === focusedSymbolId)) {
          ctx.save();
          ctx.strokeStyle = isDark ? 'rgba(255,255,255,0.86)' : 'rgba(22,25,40,0.82)';
          ctx.lineWidth = isSelectedCell ? 1.8 : 1.2;
          ctx.beginPath();
          ctx.roundRect(x, cy, cellW, cellH, 6);
          ctx.stroke();
          ctx.restore();
        }

        ctx.save();
        ctx.globalAlpha = isDimmed ? 0.18 : 0.96;
        ctx.fillStyle = isDark ? '#fbfaf8' : '#131622';
        ctx.font = '600 11px JetBrains Mono, monospace';
        ctx.textAlign = 'center';
        ctx.fillText(`${vis.glyph} s${sym} (${Math.round(prob * 100)}%)`, x + cellW / 2, cy + cellH / 2);
        ctx.restore();
      }
    }
  }, [activeCell, data, focusedSymbolId, isDark, mm, numCols, numRows, rows, totalH, totalW, useEos, colW]);

  const currentSym = mm.dominant_symbol_grid[activeCell.r]?.[activeCell.c] ?? 0;
  const currentProb = mm.dominant_prob_grid[activeCell.r]?.[activeCell.c] ?? 0;
  const currentRow = rows[activeCell.r] ?? '';

  return (
    <div className="space-y-2">
      <div
        role="grid"
        tabIndex={0}
        aria-label={`Message-Meaning Matrix for ${data.run_id} at ${data.step_label}. ${numRows} attribute-value rows by ${numCols} message positions. Use arrow keys to inspect cells and Enter to focus a symbol. Active cell: ${currentRow}, Position ${activeCell.c}, dominant symbol s${currentSym} (${Math.round(currentProb * 100)}%).`}
        onKeyDown={(e) => {
          if (e.key === 'ArrowDown') {
            e.preventDefault();
            setActiveCell((p) => ({ ...p, r: Math.min(numRows - 1, p.r + 1) }));
          } else if (e.key === 'ArrowUp') {
            e.preventDefault();
            setActiveCell((p) => ({ ...p, r: Math.max(0, p.r - 1) }));
          } else if (e.key === 'ArrowRight') {
            e.preventDefault();
            setActiveCell((p) => ({ ...p, c: Math.min(numCols - 1, p.c + 1) }));
          } else if (e.key === 'ArrowLeft') {
            e.preventDefault();
            setActiveCell((p) => ({ ...p, c: Math.max(0, p.c - 1) }));
          } else if (e.key === 'Enter' || e.key === ' ') {
            e.preventDefault();
            onSelectSymbol(currentSym);
          }
        }}
        className="masked-scroller-x overflow-x-auto rounded-xl p-1"
        style={{
          backgroundColor: 'var(--bg-sunken)',
          border: '1px solid var(--border-subtle)',
        }}
      >
        <MaskedScroller maxHeightClass="max-h-[470px]">
          <canvas
            ref={canvasRef}
            style={{ width: `${totalW}px`, height: `${totalH}px` }}
            className="cursor-pointer select-none"
            onClick={(e) => {
              const rect = e.currentTarget.getBoundingClientRect();
              const x = e.clientX - rect.left;
              const y = e.clientY - rect.top;
              if (x < labelW || y < headerH) return;
              const c = Math.floor((x - labelW) / colW);
              const r = Math.floor((y - headerH) / rowH);
              if (r >= 0 && r < numRows && c >= 0 && c < numCols) {
                setActiveCell({ r, c });
                const clickedSym = mm.dominant_symbol_grid[r]?.[c];
                if (clickedSym !== undefined) onSelectSymbol(clickedSym);
              }
            }}
          />
        </MaskedScroller>
      </div>
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs" style={{ color: 'var(--text-muted)' }}>
        <span className="font-mono-tabular">
          Active cell: <strong style={{ color: 'var(--text-primary)' }}>{currentRow}</strong> • Pos{' '}
          {activeCell.c} → Symbol s{currentSym} ({Math.round(currentProb * 100)}% dominant emission)
        </span>
        <span>Click any cell or use ↑↓←→ + Enter to Stage the Focus</span>
      </div>
    </div>
  );
}

export function LanguageLabPage() {
  const runsQuery = useRuns();
  const selectedRunId = useAppStore((s) => s.selectedRunId);
  const setSelectedRunId = useAppStore((s) => s.setSelectedRunId);
  const focusedSymbolId = useAppStore((s) => s.focusedSymbolId);
  const setFocusedSymbolId = useAppStore((s) => s.setFocusedSymbolId);
  const symbolNotes = useAppStore((s) => s.symbolNotes);
  const upsertSymbolNote = useAppStore((s) => s.upsertSymbolNote);
  const pushToast = useAppStore((s) => s.pushToast);
  const isDark = useAppStore((s) => s.theme === 'dark');

  const [tierFilter, setTierFilter] = useState<TierFilter>('all');
  const [ckptIdx, setCkptIdx] = useState<number | null>(null);
  const [evolutionProgress, setEvolutionProgress] = useState<number | null>(null);
  const [noteDraft, setNoteDraft] = useState('');

  const runDetail = useRunDetail(selectedRunId);
  const checkpoints = runDetail.data?.checkpoints ?? [];
  const effectiveIdx =
    ckptIdx !== null && ckptIdx < checkpoints.length
      ? ckptIdx
      : Math.max(0, checkpoints.length - 1);
  const activeCkptId = checkpoints[effectiveIdx]?.checkpoint_id ?? null;

  const langQuery = useRunLanguage(selectedRunId, activeCkptId);

  // Reset checkpoint scrubber to latest when switching runs
  useEffect(() => {
    setCkptIdx(null);
    setEvolutionProgress(null);
  }, [selectedRunId]);

  // Sync inline symbol naming input with selected symbol
  useEffect(() => {
    if (focusedSymbolId === null) {
      setNoteDraft('');
      return;
    }
    const existing = symbolNotes[`${selectedRunId}:${focusedSymbolId}`];
    setNoteDraft(existing?.customName ?? '');
  }, [focusedSymbolId, selectedRunId, symbolNotes]);

  const filteredRuns = useMemo(() => {
    const all = runsQuery.data?.items ?? [];
    if (tierFilter === 'all') return all;
    return all.filter((r) => r.tier === tierFilter);
  }, [runsQuery.data?.items, tierFilter]);

  // Replay Language Evolution (Button to Progress)
  const startEvolutionReplay = () => {
    if (checkpoints.length <= 1) {
      pushToast({
        title: 'Single final snapshot',
        detail: 'Select a Referential run (6–8 checkpoints) to animate multi-stage emergence.',
      });
      return;
    }
    setCkptIdx(0);
    setEvolutionProgress(0.05);
    let step = 0;
    const total = checkpoints.length;
    const timer = window.setInterval(() => {
      step += 1;
      if (step >= total) {
        window.clearInterval(timer);
        setCkptIdx(total - 1);
        setEvolutionProgress(null);
      } else {
        setCkptIdx(step);
        setEvolutionProgress((step + 1) / total);
      }
    }, 520);
  };

  const lang = langQuery.data;
  const useEos = runDetail.data?.use_eos ?? true;

  const focusedMeta = useMemo(() => {
    if (focusedSymbolId === null || !lang) return null;
    return lang.symbol_legend.find((s) => s.symbol_id === focusedSymbolId) ?? null;
  }, [focusedSymbolId, lang]);

  const matchingCount = useMemo(() => {
    if (focusedSymbolId === null || !lang) return 0;
    return lang.objects.filter((o) => o.message.includes(focusedSymbolId)).length;
  }, [focusedSymbolId, lang]);

  if (runsQuery.isError || runDetail.isError) {
    return (
      <div className="mx-auto max-w-5xl px-4 py-12">
        <DataStateCard
          tone="error"
          title="Unable to load Language Lab artefacts"
          description="Verify that the FastAPI server is running on port 8000 and /artifacts contains the exported language tables."
          actionLabel="Retry loading"
          onAction={() => {
            void runsQuery.refetch();
            void runDetail.refetch();
          }}
        />
      </div>
    );
  }

  return (
    <div className="mx-auto max-w-7xl space-y-6 px-4 py-8">
      <SectionHeader
        eyebrow="HERO INSTRUMENT • LANGUAGE LAB"
        title="Read the Emergent Lexicon"
        description="Inspect which discrete symbols track which object attributes across message positions, scrub across training or cultural generations, and click any symbol to Stage the Focus."
        actions={
          <ProgressButton
            label="Replay language evolution"
            runningLabel="Evolving"
            doneLabel="Evolution complete"
            icon={Play}
            progress={evolutionProgress}
            onStart={startEvolutionReplay}
          />
        }
      />

      {/* TIER & RUN FILTER PILLS */}
      <Card className="space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <PillGroup
            ariaLabel="Filter runs by domain tier"
            value={tierFilter}
            onChange={(next) => {
              setTierFilter(next);
              const all = runsQuery.data?.items ?? [];
              const candidates = next === 'all' ? all : all.filter((r) => r.tier === next);
              if (candidates.length > 0 && !candidates.some((c) => c.run_id === selectedRunId)) {
                setSelectedRunId(candidates[0].run_id);
              }
            }}
            options={[
              { value: 'all', label: 'All Domains', badge: '8' },
              { value: 'tier_a', label: 'Tier A Symbolic', badge: '4' },
              { value: 'tier_b', label: 'CUB-200 Real Birds', badge: '2' },
              { value: 'gridworld', label: 'Game 2 Gridworld', badge: '2' },
            ]}
          />

          {focusedSymbolId !== null ? (
            <Button variant="secondary" icon={X} onClick={() => setFocusedSymbolId(null)}>
              Clear Symbol Focus (s{focusedSymbolId})
            </Button>
          ) : null}
        </div>

        {filteredRuns.length > 0 ? (
          <PillGroup
            ariaLabel="Select featured trained run"
            value={selectedRunId}
            onChange={setSelectedRunId}
            options={filteredRuns.map((r) => ({
              value: r.run_id,
              label: r.title.replace(/^Tier A • |^Tier B CUB-200 • |^Game 2 Gridworld • /, ''),
              badge: fmtPct(r.summary.test_acc, 1),
            }))}
          />
        ) : null}

        {/* TRAINING / CULTURAL GENERATION SCRUBBER (Rubber-Band Ends) */}
        {checkpoints.length > 1 ? (
          <div className="pt-2" style={{ borderTop: '1px solid var(--border-subtle)' }}>
            <RubberSlider
              label="Training / Cultural Checkpoint Scrubber (drag past ends for elastic rubber-band)"
              min={0}
              max={checkpoints.length - 1}
              step={1}
              value={effectiveIdx}
              valueLabel={`${checkpoints[effectiveIdx]?.step_label ?? ''} (${effectiveIdx + 1}/${checkpoints.length})`}
              onChange={(idx) => setCkptIdx(idx)}
            />
          </div>
        ) : null}
      </Card>

      {/* TAP PILL -> SKELETON -> BLUR HANDOFF (< 400ms Doherty Threshold) */}
      <HandoffContainer
        stateKey={`${selectedRunId}-${activeCkptId ?? 'latest'}`}
        isLoading={langQuery.isLoading || !lang}
        skeleton={
          <div className="space-y-4">
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-6">
              {Array.from({ length: 6 }).map((_, i) => (
                <Skeleton key={i} className="h-20" />
              ))}
            </div>
            <div className="grid gap-6 lg:grid-cols-12">
              <Skeleton className="h-[520px] lg:col-span-7" />
              <Skeleton className="h-[520px] lg:col-span-5" />
            </div>
          </div>
        }
      >
        {lang ? (
          <div className="space-y-6">
            {/* LIVE CHECKPOINT METRIC STRIP */}
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
              {[
                { label: 'Checkpoint Acc', val: fmtPct(lang.metrics.val_acc, 1) },
                { label: 'TopSim (ρ)', val: fmtDec(lang.metrics.topsim, 3) },
                { label: 'PosDis', val: fmtDec(lang.metrics.posdis, 3) },
                { label: 'BosDis', val: fmtDec(lang.metrics.bosdis, 3) },
                { label: 'Distinct Msgs', val: String(lang.metrics.distinct_messages) },
                { label: 'Homonymy', val: `${fmtDec(lang.metrics.homonymy, 2)}×` },
              ].map((m) => (
                <Card key={m.label} className="p-3.5">
                  <div className="text-[11px] font-medium" style={{ color: 'var(--text-muted)' }}>
                    {m.label}
                  </div>
                  <div className="font-mono-tabular mt-1 text-xl font-bold">
                    <DecodeText text={m.val} triggerKey={`${lang.checkpoint_id}-${m.label}`} durationMs={480} />
                  </div>
                </Card>
              ))}
            </div>

            {/* STAGE THE FOCUS BANNER (Active when any symbol is clicked) */}
            {focusedMeta ? (
              <MaskReveal>
                <Card hero className="space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-3">
                    <div className="flex items-center gap-3">
                      <SymbolChip
                        symbolId={focusedMeta.symbol_id}
                        useEos={useEos}
                        size="lg"
                        active
                        customLabel={
                          symbolNotes[`${selectedRunId}:${focusedMeta.symbol_id}`]?.customName
                        }
                      />
                      <div>
                        <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider">
                          <SwapIcon stateKey={`focus-${focusedMeta.symbol_id}`} icon={Eye} size={16} />
                          <span style={{ color: 'var(--accent-primary)' }}>
                            Stage the Focus Active • {matchingCount}/{lang.objects.length} sampled
                            meanings illuminated
                          </span>
                        </div>
                        <div className="mt-0.5 text-sm font-semibold">{focusedMeta.summary}</div>
                      </div>
                    </div>

                    <form
                      onSubmit={(e) => {
                        e.preventDefault();
                        if (!noteDraft.trim()) return;
                        upsertSymbolNote({
                          runId: selectedRunId,
                          symbolId: focusedMeta.symbol_id,
                          glyph: focusedMeta.glyph,
                          customName: noteDraft.trim(),
                          notes: focusedMeta.summary,
                        });
                        pushToast({
                          title: `Named symbol s${focusedMeta.symbol_id} "${noteDraft.trim()}"`,
                          detail: 'Saved locally to your Notebook.',
                          tone: 'success',
                        });
                      }}
                      className="flex flex-wrap items-center gap-2"
                    >
                      <Input
                        value={noteDraft}
                        onChange={(e) => setNoteDraft(e.target.value)}
                        placeholder={`Name s${focusedMeta.symbol_id} (e.g. "curved-bill")...`}
                        aria-label="Custom morpheme hypothesis name"
                        className="w-56"
                      />
                      <Button type="submit" variant="primary" icon={BookmarkPlus} pulseOnClick>
                        Save to Notebook
                      </Button>
                    </form>
                  </div>
                </Card>
              </MaskReveal>
            ) : null}

            {/* MAIN LAB SPLIT: CANVAS MESSAGE-MEANING MATRIX + SYMBOL LEGEND & OBJECT CARDS */}
            <div className="grid gap-6 lg:grid-cols-12">
              <div className="min-w-0 space-y-6 lg:col-span-7">
                <Card className="space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <h2 className="text-base font-semibold">
                        Message-Meaning Matrix ({lang.step_label})
                      </h2>
                      <p className="text-xs" style={{ color: 'var(--text-secondary)' }}>
                        Each cell shows the dominant symbol emitted at Position j when an object has
                        the given attribute value; opacity scales with P(symbol | attribute=value).
                      </p>
                    </div>
                  </div>
                  <MessageMeaningCanvas
                    data={lang}
                    useEos={useEos}
                    isDark={isDark}
                    focusedSymbolId={focusedSymbolId}
                    onSelectSymbol={setFocusedSymbolId}
                  />
                </Card>

                {/* POSITION x ATTRIBUTE NORMALIZED MUTUAL INFORMATION MATRIX */}
                <Card className="space-y-3">
                  <div>
                    <h3 className="text-sm font-semibold">
                      Slot × Attribute Normalized Mutual Information I(Pos_j; Attr_k) / H(Attr_k)
                    </h3>
                    <p className="text-xs" style={{ color: 'var(--text-secondary)' }}>
                      Reveals autoregressive prefix-tree specialization: Position 0 consistently
                      captures 50%–90% of a primary anchor attribute.
                    </p>
                  </div>
                  <div className="masked-scroller-x overflow-x-auto">
                    <table className="w-full border-collapse text-xs">
                      <thead>
                        <tr>
                          <th className="py-1.5 pr-3 text-left font-medium" style={{ color: 'var(--text-muted)' }}>
                            Slot
                          </th>
                          {lang.attribute_names.map((attr) => (
                            <th
                              key={attr}
                              className="px-2 py-1.5 text-center font-medium"
                              style={{ color: 'var(--text-muted)' }}
                            >
                              {attr.replace(/^has_/, '')}
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {lang.mi_matrix.map((row, posIdx) => (
                          <tr key={posIdx}>
                            <td className="font-mono-tabular py-1.5 pr-3 font-semibold">
                              Pos {posIdx}
                            </td>
                            {row.map((val, aIdx) => {
                              const alpha = Math.max(0.06, Math.min(0.85, val * 1.15));
                              return (
                                <td key={aIdx} className="p-1">
                                  <div
                                    className="font-mono-tabular rounded-lg px-2 py-1.5 text-center font-semibold"
                                    style={{
                                      backgroundColor: isDark
                                        ? `oklch(0.70 0.16 254 / ${alpha.toFixed(3)})`
                                        : `oklch(0.52 0.17 258 / ${alpha.toFixed(3)})`,
                                      border: '1px solid var(--border-subtle)',
                                    }}
                                  >
                                    {val.toFixed(3)}
                                  </div>
                                </td>
                              );
                            })}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </Card>
              </div>

              {/* RIGHT COLUMN: INTERACTIVE SYMBOL LEGEND + STAGE-THE-FOCUS OBJECT STREAM */}
              <div className="min-w-0 space-y-6 lg:col-span-5">
                <Card className="space-y-3">
                  <div className="flex items-center justify-between">
                    <h2 className="text-base font-semibold">
                      Vocabulary Symbol Legend (V={lang.vocab_size})
                    </h2>
                    <span className="text-xs" style={{ color: 'var(--text-muted)' }}>
                      Click symbol to Stage Focus
                    </span>
                  </div>
                  <div className="flex flex-wrap gap-1.5">
                    {lang.symbol_legend.map((sym) => {
                      const note = symbolNotes[`${selectedRunId}:${sym.symbol_id}`];
                      const active = focusedSymbolId === sym.symbol_id;
                      const dimmed = focusedSymbolId !== null && !active;
                      return (
                        <SymbolChip
                          key={sym.symbol_id}
                          symbolId={sym.symbol_id}
                          useEos={useEos}
                          size="md"
                          active={active}
                          dimmed={dimmed}
                          customLabel={note?.customName}
                          subtitle={`${sym.summary} (${Math.round(sym.utterance_frequency * 100)}% utterances)`}
                          onClick={() => setFocusedSymbolId(sym.symbol_id)}
                        />
                      );
                    })}
                  </div>

                  {/* Top High-MI Symbols Quick Table */}
                  <div
                    className="mt-3 space-y-1.5 pt-3"
                    style={{ borderTop: '1px solid var(--border-subtle)' }}
                  >
                    <div className="flex items-center gap-1.5 text-xs font-medium" style={{ color: 'var(--text-muted)' }}>
                      <Icon icon={Sparkles} size={16} />
                      <span>Highest-MI Inferred Morphemes</span>
                    </div>
                    {lang.symbol_legend
                      .filter((s) => !s.is_eos && s.total_count > 0)
                      .sort((a, b) => b.mi_bits - a.mi_bits)
                      .slice(0, 4)
                      .map((s) => (
                        <button
                          key={s.symbol_id}
                          type="button"
                          onClick={() => setFocusedSymbolId(s.symbol_id)}
                          style={{
                            backgroundColor:
                              focusedSymbolId === s.symbol_id
                                ? 'var(--accent-soft)'
                                : 'var(--bg-elevated)',
                            border: '1px solid var(--border-subtle)',
                          }}
                          className="flex w-full cursor-pointer items-center justify-between gap-2 rounded-xl px-3 py-2 text-left text-xs transition-transform hover:-translate-y-0.5"
                        >
                          <div className="flex items-center gap-2">
                            <SymbolChip symbolId={s.symbol_id} useEos={useEos} size="sm" />
                            <span className="line-clamp-1" style={{ color: 'var(--text-secondary)' }}>
                              {s.top_attribute}={s.top_value}
                            </span>
                          </div>
                          <span className="font-mono-tabular shrink-0 font-semibold">
                            {s.mi_bits.toFixed(3)} bits
                          </span>
                        </button>
                      ))}
                  </div>
                </Card>

                {/* STAGE-THE-FOCUS MEANING STREAM (Masked Edges) */}
                <Card className="space-y-3">
                  <div className="flex items-center justify-between">
                    <h2 className="text-base font-semibold">Object → Message Lexicon</h2>
                    <span className="font-mono-tabular text-xs" style={{ color: 'var(--text-muted)' }}>
                      {focusedSymbolId !== null
                        ? `${matchingCount} illuminated`
                        : `${lang.objects.length} sampled`}
                    </span>
                  </div>
                  <MaskedScroller maxHeightClass="max-h-[420px]">
                    <div className="space-y-2.5">
                      {[...lang.objects]
                        .sort((a, b) => {
                          if (focusedSymbolId === null) return 0;
                          const aHas = a.message.includes(focusedSymbolId) ? 1 : 0;
                          const bHas = b.message.includes(focusedSymbolId) ? 1 : 0;
                          return bHas - aHas;
                        })
                        .slice(0, 60)
                        .map((obj) => {
                          const hasSym =
                            focusedSymbolId === null || obj.message.includes(focusedSymbolId);
                          return (
                            <SemanticObjectCard
                              key={obj.item_id}
                              label={obj.label}
                              attributes={obj.attributes}
                              tier={runDetail.data?.tier}
                              highlighted={focusedSymbolId !== null && hasSym}
                              dimmed={focusedSymbolId !== null && !hasSym}
                              footer={
                                <MessageString
                                  tokens={obj.message}
                                  useEos={useEos}
                                  size="sm"
                                  runId={selectedRunId}
                                  focusedSymbolId={focusedSymbolId}
                                  onSelectSymbol={setFocusedSymbolId}
                                />
                              }
                            />
                          );
                        })}
                    </div>
                  </MaskedScroller>
                </Card>
              </div>
            </div>
          </div>
        ) : null}
      </HandoffContainer>
    </div>
  );
}
