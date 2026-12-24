import {
  ArrowRight,
  Compass,
  FlaskConical,
  Gamepad2,
  Layers,
  MessageSquare,
  Sparkles,
  Trophy,
  Users,
} from 'lucide-react';
import { DataStateCard } from '../components/ui/DataState';
import { DecodeText } from '../components/ui/DecodeText';
import { Icon } from '../components/ui/Icon';
import { Button, Card, MaskReveal, Skeleton } from '../components/ui/Primitives';
import { SymbolChip } from '../components/ui/SymbolChip';
import { fmtDec, fmtPct, formatMethodName, useHealth, useOverview } from '../lib/api';
import { useAppStore } from '../store/useAppStore';

export function OverviewPage() {
  const { data, isLoading, isError, refetch } = useOverview();
  const health = useHealth();
  const setActiveSection = useAppStore((s) => s.setActiveSection);
  const setSelectedRunId = useAppStore((s) => s.setSelectedRunId);
  const setFocusedSymbolId = useAppStore((s) => s.setFocusedSymbolId);

  if (isError) {
    return (
      <div className="mx-auto max-w-5xl px-4 py-12">
        <DataStateCard
          tone="error"
          title="Could not reach the LEXICON FastAPI service"
          description="Start the API on port 8000 (or run scripts/dev.ps1) so the explorer can read precomputed language artefacts from /artifacts."
          actionLabel="Retry connection"
          onAction={() => void refetch()}
        />
      </div>
    );
  }

  if (isLoading || !data) {
    return (
      <div className="mx-auto max-w-7xl space-y-6 px-4 py-8">
        <Skeleton className="h-56 w-full" />
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
          <Skeleton className="h-28" />
          <Skeleton className="h-28" />
          <Skeleton className="h-28" />
        </div>
        <Skeleton className="h-64 w-full" />
      </div>
    );
  }

  const s = data.stats;

  const statItems = [
    {
      label: 'Environments & MARL Methods',
      value: `${s.num_games} Games • ${s.num_methods} Methods`,
      sub: `${s.total_trained_runs} trained runs + ${s.optuna_trials_run} Optuna trials`,
    },
    {
      label: 'Best Tier A Held-Out Accuracy',
      value: fmtPct(s.best_tier_a_heldout_acc, 2),
      sub: `${fmtPct(s.winner_tier_a_heldout_acc, 2)} on M6 pre-registered winner (${s.primary_seeds_tier_a} seeds)`,
    },
    {
      label: 'Compositional Structure (TopSim)',
      value: `${fmtDec(s.best_tier_a_topsim, 3)} / ${fmtDec(s.best_game2_topsim, 3)}`,
      sub: `Tier A cultural bottleneck (BosDis ${fmtDec(s.best_tier_a_bosdis, 3)}) • Game 2 MARL`,
    },
    {
      label: 'Real CUB-200 Unseen Bird Species',
      value: fmtPct(s.best_tier_b_unseen_species_acc, 2),
      sub: `91.7% of ${fmtPct(s.tier_b_continuous_upper_bound, 1)} ResNet-50 ceiling (${s.primary_seeds_tier_b} seeds)`,
    },
    {
      label: 'Community Stranger Cross-Play',
      value: fmtPct(s.best_community_crossplay, 2),
      sub: 'vs 12.2% private-dialect chance in isolated 2-agent pairs',
    },
    {
      label: 'Guide-and-Navigate MARL Success',
      value: fmtPct(s.best_game2_success, 1),
      sub: 'Drops to 14.1%–26.4% when discrete channel is shuffled',
    },
  ];

  return (
    <div className="mx-auto max-w-7xl space-y-8 px-4 py-8">
      {/* HERO BANNER: One italic serif word ("invent") + Glyph Text Decode + Max 3 Primary Hick's-Law CTAs */}
      <MaskReveal>
        <Card hero className="relative overflow-hidden p-6 sm:p-10">
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <span
              className="font-mono-tabular inline-flex items-center gap-1.5 rounded-full px-3 py-1 font-medium"
              style={{
                backgroundColor: 'var(--bg-surface)',
                border: '1px solid var(--border-strong)',
                color: 'var(--accent-primary)',
              }}
            >
              <Icon icon={Sparkles} size={16} />
              <span>EMERGENT COMMUNICATION LABORATORY</span>
            </span>
            {health.data ? (
              <span
                className="font-mono-tabular rounded-full px-3 py-1"
                style={{
                  backgroundColor: 'var(--bg-surface)',
                  border: '1px solid var(--border-subtle)',
                  color: 'var(--text-secondary)',
                }}
              >
                Demo Pack {health.data.artifacts_size_mb.toFixed(1)} MB •{' '}
                {health.data.live_inference_runs.length} Live PyTorch Models
              </span>
            ) : null}
          </div>

          <h1
            aria-label="Do agents invent a language?"
            className="mt-5 max-w-3xl text-4xl font-bold tracking-tight sm:text-5xl lg:text-6xl"
          >
            <DecodeText text="Do agents " durationMs={720} />
            <span
              className="font-serif-italic inline-block px-1 text-[1.12em] font-normal"
              style={{ color: 'var(--accent-primary)' }}
            >
              <DecodeText text="invent" durationMs={860} />
            </span>
            <DecodeText text=" a language?" durationMs={780} />
          </h1>

          <p
            className="mt-4 max-w-2xl text-base leading-relaxed sm:text-lg"
            style={{ color: 'var(--text-secondary)' }}
          >
            {data.subheadline} Every discrete vocabulary symbol pairs an equal-weight OKLCH colour
            with a geometric glyph so you can read emergent syntax, compositional morphemes, and
            regional dialects directly.
          </p>

          {/* HICK'S LAW: Maximum 3 primary entry actions */}
          <div className="mt-7 flex flex-wrap items-center gap-3">
            <Button
              variant="primary"
              icon={FlaskConical}
              onClick={() => {
                setSelectedRunId(data.default_featured_run_id);
                setActiveSection('language-lab');
              }}
            >
              Explore Language Lab
              <Icon icon={ArrowRight} size={16} />
            </Button>
            <Button variant="secondary" icon={Trophy} onClick={() => setActiveSection('arena')}>
              Compare Methods
            </Button>
            <Button
              variant="secondary"
              icon={Gamepad2}
              onClick={() => setActiveSection('playground')}
            >
              Be the Listener
            </Button>
          </div>
        </Card>
      </MaskReveal>

      {/* EMPIRICAL STAT STRIP */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
        {statItems.map((item, idx) => (
          <MaskReveal key={item.label} delay={0.04 * (idx + 1)}>
            <Card className="h-full">
              <div className="text-xs font-medium" style={{ color: 'var(--text-muted)' }}>
                {item.label}
              </div>
              <div className="font-mono-tabular mt-1.5 text-2xl font-bold tracking-tight">
                <DecodeText text={item.value} durationMs={640 + idx * 50} />
              </div>
              <div className="mt-1 text-xs leading-snug" style={{ color: 'var(--text-secondary)' }}>
                {item.sub}
              </div>
            </Card>
          </MaskReveal>
        ))}
      </div>

      {/* HEADLINE EMPIRICAL FINDING + LIVE SYMBOL PALETTE */}
      <div className="grid gap-6 lg:grid-cols-12">
        <MaskReveal delay={0.14} className="lg:col-span-7">
          <Card className="h-full space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span
                className="font-mono-tabular text-xs font-semibold uppercase tracking-wider"
                style={{ color: 'var(--accent-primary)' }}
              >
                Headline Empirical Finding
              </span>
              <span
                className="font-mono-tabular rounded-lg px-2.5 py-1 text-xs font-medium"
                style={{
                  backgroundColor: 'var(--accent-soft)',
                  border: '1px solid var(--border-accent)',
                  color: 'var(--accent-primary)',
                }}
              >
                Pre-Registered Winner: {formatMethodName(data.headline_finding.winner_method)}
              </span>
            </div>

            <h2 className="text-lg font-semibold leading-snug sm:text-xl">
              {data.headline_finding.verdict}
            </h2>

            <ul className="space-y-2.5 text-sm leading-relaxed" style={{ color: 'var(--text-secondary)' }}>
              {data.headline_finding.bullets.map((b) => (
                <li key={b.slice(0, 32)} className="flex items-start gap-2.5">
                  <span
                    aria-hidden="true"
                    className="mt-1.5 h-2 w-2 shrink-0 rounded-full"
                    style={{ backgroundColor: 'var(--accent-primary)' }}
                  />
                  <span>{b}</span>
                </li>
              ))}
            </ul>
          </Card>
        </MaskReveal>

        <MaskReveal delay={0.18} className="lg:col-span-5">
          <Card className="flex h-full flex-col justify-between space-y-5">
            <div>
              <div className="flex items-center justify-between">
                <span
                  className="font-mono-tabular text-xs font-semibold uppercase tracking-wider"
                  style={{ color: 'var(--text-muted)' }}
                >
                  OKLCH + Glyph Vocabulary Instrument
                </span>
                <span className="font-mono-tabular text-xs" style={{ color: 'var(--text-muted)' }}>
                  Click to focus in Lab
                </span>
              </div>
              <p className="mt-1.5 text-xs leading-relaxed" style={{ color: 'var(--text-secondary)' }}>
                Golden-angle OKLCH hues keep fixed lightness and chroma so no symbol dominates by
                brightness. Select any token below to inspect the exact objects it encodes in{' '}
                <span className="font-medium" style={{ color: 'var(--text-primary)' }}>
                  M6 Iterated Learning
                </span>
                .
              </p>

              <div className="mt-4 flex flex-wrap gap-1.5">
                {data.symbol_palette.slice(0, 16).map((sym) => (
                  <SymbolChip
                    key={sym.symbol_id}
                    symbolId={sym.symbol_id}
                    size="md"
                    onClick={() => {
                      setSelectedRunId(data.default_featured_run_id);
                      useAppStore.setState({ focusedSymbolId: sym.symbol_id });
                      setActiveSection('language-lab');
                    }}
                  />
                ))}
              </div>
            </div>

            {/* Secondary Progressive-Disclosure Instrument Links */}
            <div
              className="grid grid-cols-3 gap-2 pt-3"
              style={{ borderTop: '1px solid var(--border-subtle)' }}
            >
              <button
                type="button"
                onClick={() => {
                  setFocusedSymbolId(null);
                  setActiveSection('replay');
                }}
                style={{
                  backgroundColor: 'var(--bg-elevated)',
                  border: '1px solid var(--border-subtle)',
                }}
                className="flex min-h-11 cursor-pointer flex-col items-start justify-center rounded-xl px-3 py-2 text-left text-xs transition-transform hover:-translate-y-0.5"
              >
                <Icon icon={MessageSquare} size={16} />
                <span className="mt-1 font-medium">Episodes</span>
              </button>
              <button
                type="button"
                onClick={() => setActiveSection('populations')}
                style={{
                  backgroundColor: 'var(--bg-elevated)',
                  border: '1px solid var(--border-subtle)',
                }}
                className="flex min-h-11 cursor-pointer flex-col items-start justify-center rounded-xl px-3 py-2 text-left text-xs transition-transform hover:-translate-y-0.5"
              >
                <Icon icon={Users} size={16} />
                <span className="mt-1 font-medium">Dialects</span>
              </button>
              <button
                type="button"
                onClick={() => setActiveSection('rewards')}
                style={{
                  backgroundColor: 'var(--bg-elevated)',
                  border: '1px solid var(--border-subtle)',
                }}
                className="flex min-h-11 cursor-pointer flex-col items-start justify-center rounded-xl px-3 py-2 text-left text-xs transition-transform hover:-translate-y-0.5"
              >
                <Icon icon={Layers} size={16} />
                <span className="mt-1 font-medium">Rewards</span>
              </button>
            </div>
          </Card>
        </MaskReveal>
      </div>

      {/* TWO GAME FAMILIES SNAPSHOT */}
      <MaskReveal delay={0.22}>
        <div className="grid gap-4 md:grid-cols-2">
          <Card className="flex items-start gap-4">
            <div
              className="flex h-11 w-11 shrink-0 items-center justify-center rounded-xl"
              style={{
                backgroundColor: 'var(--accent-soft)',
                border: '1px solid var(--border-accent)',
                color: 'var(--accent-primary)',
              }}
            >
              <Icon icon={FlaskConical} size={20} />
            </div>
            <div className="space-y-1 text-sm">
              <div className="font-semibold">Game 1 — Referential Signalling (Tier A & CUB-200)</div>
              <p className="text-xs leading-relaxed" style={{ color: 'var(--text-secondary)' }}>
                A GRU Speaker observes either a 4-factor symbolic object (4,096 meanings) or a
                2048-d frozen ResNet-50 bird photograph from 200 Caltech-UCSD Bird species and emits
                up to L=4 discrete symbols; the Listener scores C=8 candidates on unseen test
                combinations and unseen biological species.
              </p>
            </div>
          </Card>

          <Card className="flex items-start gap-4">
            <div
              className="flex h-11 w-11 shrink-0 items-center justify-center rounded-xl"
              style={{
                backgroundColor: 'var(--accent-soft)',
                border: '1px solid var(--border-accent)',
                color: 'var(--accent-primary)',
              }}
            >
              <Icon icon={Compass} size={20} />
            </div>
            <div className="space-y-1 text-sm">
              <div className="font-semibold">
                Game 2 — Guide-and-Navigate Gridworld (MAPPO & TarMAC)
              </div>
              <p className="text-xs leading-relaxed" style={{ color: 'var(--text-secondary)' }}>
                In a 7×7 multi-alcove gridworld, a stationary Guide sees which coloured landmark is
                each Walker&apos;s goal and broadcasts discrete instructions; 1–3 goal-blind Walkers
                act via FiLM-conditioned policies and TarMAC signature-key attention.
              </p>
            </div>
          </Card>
        </div>
      </MaskReveal>
    </div>
  );
}
