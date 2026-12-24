import { useEffect, useRef, useState } from 'react';
import { SYMBOL_GLYPHS } from '../../lib/symbols';

const SCRAMBLE_POOL = SYMBOL_GLYPHS.slice(1, 15);

interface DecodeTextProps {
  text: string;
  durationMs?: number;
  className?: string;
  as?: 'span' | 'h1' | 'h2' | 'h3' | 'div';
  triggerKey?: string | number;
}

/**
 * rAF-based glyph scramble -> left-to-right text decode (~780ms).
 * Preserves fixed intrinsic width via invisible layout twin, exposes `aria-label`,
 * and disables scrambling automatically under `prefers-reduced-motion`.
 */
export function DecodeText({
  text,
  durationMs = 780,
  className = '',
  as: Tag = 'span',
  triggerKey,
}: DecodeTextProps) {
  const [rendered, setRendered] = useState<string>(text);
  const rafRef = useRef<number | null>(null);

  useEffect(() => {
    const prefersReduced =
      typeof window !== 'undefined' &&
      window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;

    if (prefersReduced || !text) {
      setRendered(text);
      return;
    }

    const chars = Array.from(text);
    let startTime: number | null = null;

    const tick = (now: number) => {
      if (startTime === null) startTime = now;
      const elapsed = now - startTime;
      const progress = Math.min(1, elapsed / durationMs);
      const resolvedCount = Math.floor(progress * chars.length);

      const nextChars = chars.map((ch, idx) => {
        if (ch === ' ' || idx < resolvedCount) return ch;
        const glyphIdx = (idx * 7 + Math.floor(elapsed / 42)) % SCRAMBLE_POOL.length;
        return SCRAMBLE_POOL[glyphIdx];
      });

      setRendered(nextChars.join(''));

      if (progress < 1) {
        rafRef.current = window.requestAnimationFrame(tick);
      } else {
        setRendered(text);
      }
    };

    rafRef.current = window.requestAnimationFrame(tick);
    return () => {
      if (rafRef.current !== null) {
        window.cancelAnimationFrame(rafRef.current);
      }
    };
  }, [text, durationMs, triggerKey]);

  return (
    <Tag aria-label={text} className={`relative inline-grid align-baseline ${className}`}>
      <span className="invisible col-start-1 row-start-1 select-none" aria-hidden="true">
        {text}
      </span>
      <span className="col-start-1 row-start-1" aria-hidden="true">
        {rendered}
      </span>
    </Tag>
  );
}
