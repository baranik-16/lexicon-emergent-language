/**
 * Deterministic OKLCH symbol wheel & geometric glyph mapping.
 * Fixed lightness & chroma ensure every vocabulary symbol carries equal visual weight
 * while meeting WCAG AA contrast in both Light and Dark themes, paired with a distinct glyph.
 */

export const SYMBOL_GLYPHS: readonly string[] = [
  '⊘', // 0: EOS boundary marker when use_eos=true
  '◆',
  '●',
  '▲',
  '■',
  '★',
  '◈',
  '▼',
  '⬡',
  '✦',
  '◉',
  '⬟',
  '⬢',
  '✧',
  '⊕',
  '⊗',
  '⟐',
  '⏣',
  '◒',
  '◓',
  '⬠',
  '❖',
  '✶',
  '⊞',
] as const;

export interface SymbolVisualToken {
  symbolId: number;
  glyph: string;
  hue: number;
  isEos: boolean;
  fg: string;
  bg: string;
  border: string;
  solidCell: string;
}

export function getSymbolVisual(
  symbolId: number,
  isDark: boolean,
  useEos = true,
  eosTokenId = 0,
): SymbolVisualToken {
  const safeId = Math.max(0, Math.floor(symbolId));
  const isEos = useEos && safeId === eosTokenId;
  const glyph = isEos ? '⊘' : SYMBOL_GLYPHS[safeId % SYMBOL_GLYPHS.length];

  if (isEos) {
    return {
      symbolId: safeId,
      glyph,
      hue: 255,
      isEos: true,
      fg: isDark ? 'oklch(0.74 0.02 255)' : 'oklch(0.42 0.02 255)',
      bg: isDark ? 'oklch(0.95 0.01 255 / 0.08)' : 'oklch(0.22 0.02 255 / 0.07)',
      border: isDark ? 'oklch(0.95 0.01 255 / 0.18)' : 'oklch(0.22 0.02 255 / 0.16)',
      solidCell: isDark ? 'oklch(0.32 0.02 255)' : 'oklch(0.84 0.02 255)',
    };
  }

  // Matches Python `symbol_visual_identity`: golden-angle progression (id * 137.508 + 18) % 360
  const hue = Number(((safeId * 137.508 + 18.0) % 360.0).toFixed(2));

  if (isDark) {
    return {
      symbolId: safeId,
      glyph,
      hue,
      isEos: false,
      fg: `oklch(0.84 0.145 ${hue})`,
      bg: `oklch(0.68 0.165 ${hue} / 0.17)`,
      border: `oklch(0.76 0.155 ${hue} / 0.38)`,
      solidCell: `oklch(0.64 0.165 ${hue})`,
    };
  }

  return {
    symbolId: safeId,
    glyph,
    hue,
    isEos: false,
    fg: `oklch(0.37 0.155 ${hue})`,
    bg: `oklch(0.58 0.175 ${hue} / 0.13)`,
    border: `oklch(0.48 0.165 ${hue} / 0.32)`,
    solidCell: `oklch(0.56 0.170 ${hue})`,
  };
}
