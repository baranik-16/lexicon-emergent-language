import { RefreshCw } from 'lucide-react';
import type React from 'react';
import { DecodeText } from './DecodeText';
import { Button, Card } from './Primitives';

interface StateCardProps {
  title: string;
  description: string;
  actionLabel: string;
  onAction: () => void;
  tone?: 'empty' | 'error';
}

/**
 * Warm Empty & Error state card with custom inline OKLCH geometric SVG illustration
 * and exactly one clear primary action (Hick's Law).
 */
export function DataStateCard({
  title,
  description,
  actionLabel,
  onAction,
  tone = 'empty',
}: StateCardProps) {
  const accent = tone === 'error' ? 'var(--status-danger)' : 'var(--accent-primary)';
  return (
    <Card className="mx-auto flex max-w-lg flex-col items-center py-10 text-center">
      <svg
        width="84"
        height="68"
        viewBox="0 0 84 68"
        fill="none"
        aria-hidden="true"
        className="mb-4"
      >
        <rect
          x="6"
          y="10"
          width="72"
          height="48"
          rx="14"
          fill="var(--bg-elevated)"
          stroke="var(--border-strong)"
          strokeWidth="1.5"
        />
        <circle cx="26" cy="34" r="8" fill="var(--accent-soft)" stroke={accent} strokeWidth="1.75" />
        <polygon
          points="42,25 50,41 34,41"
          fill="var(--accent-soft)"
          stroke={accent}
          strokeWidth="1.75"
        />
        <rect
          x="55"
          y="27"
          width="14"
          height="14"
          rx="3"
          fill="var(--accent-soft)"
          stroke={accent}
          strokeWidth="1.75"
        />
      </svg>
      <h3 className="text-base font-semibold">{title}</h3>
      <p className="mt-1.5 max-w-md text-sm leading-relaxed" style={{ color: 'var(--text-secondary)' }}>
        {description}
      </p>
      <div className="mt-5">
        <Button variant="primary" icon={RefreshCw} onClick={onAction}>
          {actionLabel}
        </Button>
      </div>
    </Card>
  );
}

interface SectionHeaderProps {
  eyebrow: string;
  title: string;
  description: string;
  actions?: React.ReactNode;
}

export function SectionHeader({ eyebrow, title, description, actions }: SectionHeaderProps) {
  return (
    <div className="mb-6 flex flex-col justify-between gap-4 lg:flex-row lg:items-end">
      <div className="space-y-1.5">
        <div
          className="font-mono-tabular inline-flex items-center gap-2 rounded-full px-3 py-1 text-xs font-medium"
          style={{
            backgroundColor: 'var(--accent-soft)',
            border: '1px solid var(--border-accent)',
            color: 'var(--accent-primary)',
          }}
        >
          {eyebrow}
        </div>
        <h1 className="text-2xl font-bold tracking-tight sm:text-3xl">
          <DecodeText text={title} durationMs={640} />
        </h1>
        <p className="max-w-2xl text-sm leading-relaxed" style={{ color: 'var(--text-secondary)' }}>
          {description}
        </p>
      </div>
      {actions ? <div className="flex flex-wrap items-center gap-2.5">{actions}</div> : null}
    </div>
  );
}

interface SemanticObjectCardProps {
  label: string;
  attributes: Record<string, string>;
  tier?: string;
  badge?: React.ReactNode;
  footer?: React.ReactNode;
  highlighted?: boolean;
  dimmed?: boolean;
  onClick?: () => void;
}

/**
 * Licence-safe Semantic Attribute Card for Tier A objects & Tier B CUB-200-2011 bird species.
 * Displays crisp morphological/symbolic factor chips without embedding raw dataset photographs.
 */
export function SemanticObjectCard({
  label,
  attributes,
  tier,
  badge,
  footer,
  highlighted = false,
  dimmed = false,
  onClick,
}: SemanticObjectCardProps) {
  const entries = Object.entries(attributes);
  const Wrapper = onClick ? 'button' : 'div';

  return (
    <Wrapper
      type={onClick ? 'button' : undefined}
      onClick={onClick}
      style={{
        backgroundColor: highlighted ? 'var(--accent-soft)' : 'var(--bg-elevated)',
        border: highlighted
          ? '1.5px solid var(--accent-primary)'
          : '1px solid var(--border-subtle)',
        opacity: dimmed ? 0.22 : 1,
        filter: dimmed ? 'blur(1.2px)' : 'none',
      }}
      className={`flex w-full flex-col justify-between rounded-xl p-3.5 text-left transition-all duration-200 ${
        onClick ? 'cursor-pointer hover:-translate-y-0.5 active:scale-[0.98]' : ''
      }`}
    >
      <div>
        <div className="flex items-start justify-between gap-2">
          <div>
            {tier ? (
              <span
                className="font-mono-tabular text-[10px] uppercase tracking-wider"
                style={{ color: 'var(--text-muted)' }}
              >
                {tier === 'tier_b' ? 'CUB-200 Species' : tier === 'gridworld' ? 'Landmark Goal' : 'Symbolic Object'}
              </span>
            ) : null}
            <div className="text-sm font-semibold leading-snug">{label.replace(/_/g, ' ')}</div>
          </div>
          {badge}
        </div>
        <div className="mt-2.5 flex flex-wrap gap-1">
          {entries.slice(0, 7).map(([k, v]) => (
            <span
              key={k}
              style={{
                backgroundColor: 'var(--bg-surface)',
                border: '1px solid var(--border-subtle)',
                color: 'var(--text-secondary)',
              }}
              className="rounded-md px-1.5 py-0.5 text-[11px]"
            >
              <span style={{ color: 'var(--text-muted)' }}>{k.replace(/^has_/, '')}:</span>{' '}
              <span className="font-medium" style={{ color: 'var(--text-primary)' }}>
                {String(v).replace(/_/g, ' ')}
              </span>
            </span>
          ))}
        </div>
      </div>
      {footer ? <div className="mt-3 pt-2" style={{ borderTop: '1px solid var(--border-subtle)' }}>{footer}</div> : null}
    </Wrapper>
  );
}
