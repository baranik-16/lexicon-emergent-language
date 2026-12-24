import { getSymbolVisual } from '../../lib/symbols';
import { useAppStore } from '../../store/useAppStore';
import { DecodeText } from './DecodeText';

interface SymbolChipProps {
  symbolId: number;
  useEos?: boolean;
  size?: 'sm' | 'md' | 'lg';
  active?: boolean;
  dimmed?: boolean;
  decode?: boolean;
  customLabel?: string;
  subtitle?: string;
  onClick?: () => void;
}

/**
 * Accessible OKLCH Symbol Chip pairing BOTH geometric glyph and fixed-L/C hue
 * (never relying on colour alone), supporting Stage-the-Focus dimming & selection.
 */
export function SymbolChip({
  symbolId,
  useEos = true,
  size = 'md',
  active = false,
  dimmed = false,
  decode = false,
  customLabel,
  subtitle,
  onClick,
}: SymbolChipProps) {
  const isDark = useAppStore((s) => s.theme === 'dark');
  const vis = getSymbolVisual(symbolId, isDark, useEos);

  const sizeClasses = {
    sm: 'min-h-7 px-2 py-0.5 text-xs gap-1 rounded-lg',
    md: 'min-h-9 px-2.5 py-1 text-sm gap-1.5 rounded-xl',
    lg: 'min-h-11 px-3.5 py-1.5 text-base gap-2 rounded-xl',
  }[size];

  const Tag = onClick ? 'button' : 'span';

  return (
    <Tag
      type={onClick ? 'button' : undefined}
      onClick={onClick}
      aria-label={`Symbol ${symbolId} (${vis.glyph})${customLabel ? `: ${customLabel}` : ''}`}
      title={subtitle ?? (vis.isEos ? 'EOS boundary marker' : `Symbol #${symbolId}`)}
      style={{
        color: vis.fg,
        backgroundColor: vis.bg,
        border: active ? `2px solid ${vis.fg}` : `1px solid ${vis.border}`,
        opacity: dimmed ? 0.24 : 1,
        filter: dimmed ? 'blur(1px)' : 'none',
      }}
      className={`font-mono-tabular inline-flex items-center justify-center font-semibold transition-all duration-200 ${sizeClasses} ${
        onClick ? 'cursor-pointer hover:-translate-y-0.5 active:scale-95' : ''
      }`}
    >
      <span className="text-[1.08em] leading-none">
        {decode ? <DecodeText text={vis.glyph} durationMs={520} /> : vis.glyph}
      </span>
      <span className="text-[0.82em] opacity-85">
        {vis.isEos ? 'EOS' : customLabel ?? `s${symbolId}`}
      </span>
    </Tag>
  );
}

interface MessageStringProps {
  tokens: readonly number[];
  useEos?: boolean;
  decode?: boolean;
  size?: 'sm' | 'md' | 'lg';
  focusedSymbolId?: number | null;
  onSelectSymbol?: (symbolId: number) => void;
  runId?: string;
}

/**
 * Renders an invented discrete message string as an ordered sequence of coloured OKLCH symbol chips.
 */
export function MessageString({
  tokens,
  useEos = true,
  decode = false,
  size = 'md',
  focusedSymbolId = null,
  onSelectSymbol,
  runId,
}: MessageStringProps) {
  const symbolNotes = useAppStore((s) => s.symbolNotes);

  const visibleTokens: number[] = [];
  for (const tok of tokens) {
    visibleTokens.push(tok);
    if (useEos && tok === 0) break;
  }

  return (
    <div className="inline-flex flex-wrap items-center gap-1.5" aria-label={`Message ${visibleTokens.join('-')}`}>
      {visibleTokens.map((sym, idx) => {
        const note = runId ? symbolNotes[`${runId}:${sym}`] : undefined;
        const dimmed = focusedSymbolId !== null && focusedSymbolId !== sym;
        const active = focusedSymbolId === sym;
        return (
          <SymbolChip
            key={`${idx}-${sym}`}
            symbolId={sym}
            useEos={useEos}
            size={size}
            decode={decode}
            active={active}
            dimmed={dimmed}
            customLabel={note?.customName}
            onClick={onSelectSymbol ? () => onSelectSymbol(sym) : undefined}
          />
        );
      })}
    </div>
  );
}
