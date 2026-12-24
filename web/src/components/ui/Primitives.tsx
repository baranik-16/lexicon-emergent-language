import type { LucideIcon } from 'lucide-react';
import { Check, Loader2, X } from 'lucide-react';
import { AnimatePresence, motion, useReducedMotion } from 'motion/react';
import type React from 'react';
import { useEffect, useId, useRef, useState } from 'react';
import { useAppStore } from '../../store/useAppStore';
import { Icon, SwapIcon } from './Icon';

/* ============================================================================
 * 1. BUTTON & ICON BUTTON (Fitts's Law >= 44px, spring press 0.97, Pulse to Confirm)
 * ========================================================================== */

interface ButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: 'primary' | 'secondary' | 'ghost' | 'danger';
  icon?: LucideIcon;
  pulseOnClick?: boolean;
  children: React.ReactNode;
}

export function Button({
  variant = 'secondary',
  icon,
  pulseOnClick = false,
  className = '',
  onClick,
  children,
  ...rest
}: ButtonProps) {
  const [pulsing, setPulsing] = useState(false);

  const handleClick = (e: React.MouseEvent<HTMLButtonElement>) => {
    if (pulseOnClick) {
      setPulsing(false);
      window.requestAnimationFrame(() => setPulsing(true));
      window.setTimeout(() => setPulsing(false), 450);
    }
    onClick?.(e);
  };

  const stylesByVariant: Record<NonNullable<ButtonProps['variant']>, React.CSSProperties> = {
    primary: {
      backgroundColor: 'var(--accent-primary)',
      color: 'var(--accent-primary-fg)',
      border: '1px solid var(--border-accent)',
    },
    secondary: {
      backgroundColor: 'var(--bg-elevated)',
      color: 'var(--text-primary)',
      border: '1px solid var(--border-subtle)',
    },
    ghost: {
      backgroundColor: 'transparent',
      color: 'var(--text-secondary)',
      border: '1px solid transparent',
    },
    danger: {
      backgroundColor: 'oklch(0.55 0.19 24 / 0.14)',
      color: 'var(--status-danger)',
      border: '1px solid oklch(0.58 0.19 24 / 0.32)',
    },
  };

  return (
    <button
      type="button"
      onClick={handleClick}
      style={stylesByVariant[variant]}
      className={`inline-flex min-h-11 cursor-pointer items-center justify-center gap-2 rounded-xl px-4 py-2 text-sm font-medium transition-transform duration-150 hover:-translate-y-0.5 active:scale-[0.97] disabled:pointer-events-none disabled:opacity-45 ${
        pulsing ? 'animate-pulse-confirm' : ''
      } ${className}`}
      {...rest}
    >
      {icon ? <Icon icon={icon} size={16} /> : null}
      {children}
    </button>
  );
}

interface IconButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  icon: LucideIcon;
  ariaLabel: string;
  pulseOnClick?: boolean;
}

export function IconButton({
  icon,
  ariaLabel,
  pulseOnClick = false,
  className = '',
  onClick,
  ...rest
}: IconButtonProps) {
  const [pulsing, setPulsing] = useState(false);

  const handleClick = (e: React.MouseEvent<HTMLButtonElement>) => {
    if (pulseOnClick) {
      setPulsing(false);
      window.requestAnimationFrame(() => setPulsing(true));
      window.setTimeout(() => setPulsing(false), 450);
    }
    onClick?.(e);
  };

  return (
    <button
      type="button"
      aria-label={ariaLabel}
      title={ariaLabel}
      onClick={handleClick}
      style={{
        backgroundColor: 'var(--bg-elevated)',
        border: '1px solid var(--border-subtle)',
        color: 'var(--text-primary)',
      }}
      className={`inline-flex min-h-11 min-w-11 cursor-pointer items-center justify-center rounded-xl transition-transform duration-150 hover:-translate-y-0.5 active:scale-[0.96] ${
        pulsing ? 'animate-pulse-confirm' : ''
      } ${className}`}
      {...rest}
    >
      <Icon icon={icon} size={20} />
    </button>
  );
}

/* ============================================================================
 * 2. PILL GROUP (Tap Pill -> Sliding Indicator -> Skeleton -> Blur Handoff)
 * ========================================================================== */

export interface PillOption<T extends string> {
  value: T;
  label: string;
  badge?: string;
}

interface PillGroupProps<T extends string> {
  options: readonly PillOption<T>[];
  value: T;
  onChange: (next: T) => void;
  ariaLabel: string;
  className?: string;
}

export function PillGroup<T extends string>({
  options,
  value,
  onChange,
  ariaLabel,
  className = '',
}: PillGroupProps<T>) {
  const groupId = useId();
  const reduced = useReducedMotion();

  return (
    <div
      role="tablist"
      aria-label={ariaLabel}
      style={{
        backgroundColor: 'var(--bg-sunken)',
        border: '1px solid var(--border-subtle)',
      }}
      className={`inline-flex flex-wrap items-center gap-1 rounded-2xl p-1 ${className}`}
    >
      {options.map((opt) => {
        const active = opt.value === value;
        return (
          <button
            key={opt.value}
            role="tab"
            type="button"
            aria-selected={active}
            onClick={() => onChange(opt.value)}
            className="relative inline-flex min-h-11 cursor-pointer items-center gap-1.5 rounded-xl px-3.5 py-1.5 text-xs font-medium transition-transform active:scale-[0.97] sm:min-h-10 sm:text-sm"
            style={{
              color: active ? 'var(--text-primary)' : 'var(--text-secondary)',
            }}
          >
            {active ? (
              <motion.span
                layoutId={`pill-indicator-${groupId}`}
                transition={
                  reduced
                    ? { duration: 0.01 }
                    : { type: 'spring', stiffness: 460, damping: 34 }
                }
                className="absolute inset-0 rounded-xl"
                style={{
                  backgroundColor: 'var(--bg-surface)',
                  border: '1px solid var(--border-strong)',
                  boxShadow: 'var(--shadow-card)',
                }}
              />
            ) : null}
            <span className="relative z-10">{opt.label}</span>
            {opt.badge ? (
              <span
                className="font-mono-tabular relative z-10 rounded-md px-1.5 py-0.5 text-[11px]"
                style={{
                  backgroundColor: 'var(--accent-soft)',
                  color: 'var(--accent-primary)',
                }}
              >
                {opt.badge}
              </span>
            ) : null}
          </button>
        );
      })}
    </div>
  );
}

/* ============================================================================
 * 3. CARD, INPUT, SKELETON & TAP-PILL HANDOFF CONTAINER (< 400ms Doherty)
 * ========================================================================== */

interface CardProps {
  children: React.ReactNode;
  className?: string;
  hero?: boolean;
}

export function Card({ children, className = '', hero = false }: CardProps) {
  return (
    <div
      style={{
        background: hero ? 'var(--hero-gradient)' : 'var(--bg-surface)',
        border: '1px solid var(--border-subtle)',
        boxShadow: 'var(--shadow-card)',
      }}
      className={`min-w-0 rounded-2xl p-5 ${className}`}
    >
      {children}
    </div>
  );
}

export function Input(props: React.InputHTMLAttributes<HTMLInputElement>) {
  const { className = '', ...rest } = props;
  return (
    <input
      style={{
        backgroundColor: 'var(--bg-sunken)',
        border: '1px solid var(--border-subtle)',
        color: 'var(--text-primary)',
      }}
      className={`min-h-11 w-full rounded-xl px-3.5 py-2 text-sm placeholder:opacity-60 ${className}`}
      {...rest}
    />
  );
}

export function Skeleton({ className = 'h-24 w-full' }: { className?: string }) {
  return (
    <div
      aria-hidden="true"
      style={{
        backgroundColor: 'var(--bg-elevated)',
        border: '1px solid var(--border-subtle)',
      }}
      className={`animate-pulse rounded-xl ${className}`}
    />
  );
}

interface HandoffContainerProps {
  stateKey: string;
  isLoading: boolean;
  skeleton: React.ReactNode;
  children: React.ReactNode;
}

export function HandoffContainer({
  stateKey,
  isLoading,
  skeleton,
  children,
}: HandoffContainerProps) {
  const reduced = useReducedMotion();
  return (
    <AnimatePresence mode="wait" initial={false}>
      {isLoading ? (
        <motion.div
          key={`skeleton-${stateKey}`}
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          transition={{ duration: reduced ? 0.01 : 0.12 }}
        >
          {skeleton}
        </motion.div>
      ) : (
        <motion.div
          key={`content-${stateKey}`}
          initial={reduced ? { opacity: 1 } : { opacity: 0, filter: 'blur(5px)', y: 4 }}
          animate={{ opacity: 1, filter: 'blur(0px)', y: 0 }}
          exit={reduced ? { opacity: 0 } : { opacity: 0, filter: 'blur(4px)' }}
          transition={{ duration: reduced ? 0.01 : 0.24, ease: [0.22, 1, 0.36, 1] }}
        >
          {children}
        </motion.div>
      )}
    </AnimatePresence>
  );
}

/* ============================================================================
 * 4. MASK REVEAL & MASKED SCROLLER
 * ========================================================================== */

interface MaskRevealProps {
  children: React.ReactNode;
  delay?: number;
  className?: string;
}

export function MaskReveal({ children, delay = 0, className = '' }: MaskRevealProps) {
  const reduced = useReducedMotion();
  return (
    <motion.div
      initial={
        reduced
          ? { opacity: 1 }
          : { clipPath: 'inset(0% 0% 100% 0%)', opacity: 0, y: 10 }
      }
      animate={{ clipPath: 'inset(0% 0% 0% 0%)', opacity: 1, y: 0 }}
      transition={{
        duration: reduced ? 0.01 : 0.36,
        delay: reduced ? 0 : delay,
        ease: [0.22, 1, 0.36, 1],
      }}
      className={className}
    >
      {children}
    </motion.div>
  );
}

interface MaskedScrollerProps {
  children: React.ReactNode;
  maxHeightClass?: string;
  className?: string;
}

export function MaskedScroller({
  children,
  maxHeightClass = 'max-h-[460px]',
  className = '',
}: MaskedScrollerProps) {
  return (
    <div
      className={`masked-scroller-y overflow-y-auto overscroll-y-contain py-3 pr-1 ${maxHeightClass} ${className}`}
    >
      {children}
    </div>
  );
}

/* ============================================================================
 * 5. RUBBER-BAND SLIDER / SCRUBBER (Elastic overscroll past ends + spring return)
 * ========================================================================== */

interface RubberSliderProps {
  label: string;
  min: number;
  max: number;
  step?: number;
  value: number;
  valueLabel?: string;
  onChange: (next: number) => void;
}

export function RubberSlider({
  label,
  min,
  max,
  step = 1,
  value,
  valueLabel,
  onChange,
}: RubberSliderProps) {
  const trackRef = useRef<HTMLDivElement>(null);
  const [overscrollPx, setOverscrollPx] = useState(0);
  const draggingRef = useRef(false);

  const updateFromClientX = (clientX: number) => {
    const track = trackRef.current;
    if (!track) return;
    const rect = track.getBoundingClientRect();
    const rawRatio = (clientX - rect.left) / Math.max(rect.width, 1);

    if (rawRatio < 0) {
      const excess = Math.abs(rawRatio) * rect.width;
      setOverscrollPx(-Math.min(22, Math.sqrt(excess) * 2.4));
      onChange(min);
    } else if (rawRatio > 1) {
      const excess = (rawRatio - 1) * rect.width;
      setOverscrollPx(Math.min(22, Math.sqrt(excess) * 2.4));
      onChange(max);
    } else {
      setOverscrollPx(0);
      const span = max - min;
      const snapped =
        Math.round((min + rawRatio * span - min) / step) * step + min;
      onChange(Math.max(min, Math.min(max, snapped)));
    }
  };

  const pct = max > min ? ((value - min) / (max - min)) * 100 : 0;

  return (
    <div className="select-none">
      <div className="mb-1.5 flex items-center justify-between text-xs">
        <span className="font-medium" style={{ color: 'var(--text-secondary)' }}>
          {label}
        </span>
        <span className="font-mono-tabular font-semibold" style={{ color: 'var(--text-primary)' }}>
          {valueLabel ?? value}
        </span>
      </div>
      <motion.div
        animate={{ x: overscrollPx }}
        transition={{ type: 'spring', stiffness: 480, damping: 24 }}
        className="relative flex min-h-11 items-center"
      >
        <div
          ref={trackRef}
          onPointerDown={(e) => {
            draggingRef.current = true;
            e.currentTarget.setPointerCapture(e.pointerId);
            updateFromClientX(e.clientX);
          }}
          onPointerMove={(e) => {
            if (draggingRef.current) updateFromClientX(e.clientX);
          }}
          onPointerUp={() => {
            draggingRef.current = false;
            setOverscrollPx(0);
          }}
          onPointerCancel={() => {
            draggingRef.current = false;
            setOverscrollPx(0);
          }}
          className="relative h-2.5 w-full cursor-ew-resize rounded-full"
          style={{
            backgroundColor: 'var(--bg-sunken)',
            border: '1px solid var(--border-subtle)',
          }}
        >
          <div
            className="h-full rounded-full"
            style={{
              width: `${pct}%`,
              backgroundColor: 'var(--accent-primary)',
            }}
          />
          <div
            className="pointer-events-none absolute top-1/2 h-5 w-5 -translate-x-1/2 -translate-y-1/2 rounded-full shadow"
            style={{
              left: `${pct}%`,
              backgroundColor: 'var(--bg-surface)',
              border: '2px solid var(--accent-primary)',
            }}
          />
        </div>
        <input
          type="range"
          aria-label={label}
          min={min}
          max={max}
          step={step}
          value={value}
          onChange={(e) => onChange(Number(e.target.value))}
          className="sr-only"
        />
      </motion.div>
    </div>
  );
}

/* ============================================================================
 * 6. BUTTON TO PROGRESS (Morphs into live progress bar + pulse finish)
 * ========================================================================== */

interface ProgressButtonProps {
  label: string;
  runningLabel?: string;
  doneLabel?: string;
  icon: LucideIcon;
  progress: number | null; // null = idle, 0..1 = running
  onStart: () => void;
}

export function ProgressButton({
  label,
  runningLabel = 'Replaying...',
  doneLabel = 'Completed',
  icon,
  progress,
  onStart,
}: ProgressButtonProps) {
  const [justFinished, setJustFinished] = useState(false);
  const prevProgress = useRef<number | null>(null);

  useEffect(() => {
    if (prevProgress.current !== null && progress === null) {
      setJustFinished(true);
      const t = window.setTimeout(() => setJustFinished(false), 1200);
      return () => window.clearTimeout(t);
    }
    prevProgress.current = progress;
  }, [progress]);

  const isRunning = progress !== null;
  const pct = isRunning ? Math.round(Math.max(0, Math.min(1, progress)) * 100) : 0;

  return (
    <button
      type="button"
      disabled={isRunning}
      onClick={onStart}
      style={{
        backgroundColor: 'var(--bg-elevated)',
        border: '1px solid var(--border-strong)',
        color: 'var(--text-primary)',
      }}
      className={`relative inline-flex min-h-11 min-w-[205px] cursor-pointer items-center justify-center gap-2 overflow-hidden rounded-xl px-4 py-2 text-sm font-medium transition-transform active:scale-[0.97] ${
        justFinished ? 'animate-pulse-confirm' : ''
      }`}
    >
      {isRunning ? (
        <span
          aria-hidden="true"
          className="absolute inset-y-0 left-0 transition-[width] duration-150"
          style={{
            width: `${pct}%`,
            backgroundColor: 'var(--accent-soft)',
          }}
        />
      ) : null}
      <SwapIcon
        stateKey={isRunning ? 'run' : justFinished ? 'done' : 'idle'}
        icon={isRunning ? Loader2 : justFinished ? Check : icon}
        size={16}
        className={isRunning ? 'animate-spin' : ''}
      />
      <span className="relative z-10">
        {isRunning
          ? `${runningLabel} ${pct}%`
          : justFinished
            ? doneLabel
            : label}
      </span>
    </button>
  );
}

/* ============================================================================
 * 7. HOLD TO CONFIRM (Sustained press fills OKLCH bar before firing destructive action)
 * ========================================================================== */

interface HoldButtonProps {
  label: string;
  holdDurationMs?: number;
  icon: LucideIcon;
  onConfirm: () => void;
  disabled?: boolean;
}

export function HoldButton({
  label,
  holdDurationMs = 1100,
  icon,
  onConfirm,
  disabled = false,
}: HoldButtonProps) {
  const [fill, setFill] = useState(0);
  const rafRef = useRef<number | null>(null);
  const startRef = useRef<number | null>(null);

  const stopHold = () => {
    if (rafRef.current !== null) {
      window.cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    startRef.current = null;
    setFill(0);
  };

  const beginHold = () => {
    if (disabled) return;
    stopHold();
    const step = (now: number) => {
      if (startRef.current === null) startRef.current = now;
      const ratio = Math.min(1, (now - startRef.current) / holdDurationMs);
      setFill(ratio);
      if (ratio >= 1) {
        stopHold();
        onConfirm();
      } else {
        rafRef.current = window.requestAnimationFrame(step);
      }
    };
    rafRef.current = window.requestAnimationFrame(step);
  };

  useEffect(() => stopHold, []);

  return (
    <button
      type="button"
      disabled={disabled}
      onPointerDown={beginHold}
      onPointerUp={stopHold}
      onPointerLeave={stopHold}
      onPointerCancel={stopHold}
      onKeyDown={(e) => {
        if ((e.key === ' ' || e.key === 'Enter') && !e.repeat) beginHold();
      }}
      onKeyUp={stopHold}
      style={{
        backgroundColor: 'oklch(0.55 0.19 24 / 0.10)',
        border: '1px solid oklch(0.58 0.19 24 / 0.34)',
        color: 'var(--status-danger)',
      }}
      className="relative inline-flex min-h-11 select-none cursor-pointer items-center justify-center gap-2 overflow-hidden rounded-xl px-4 py-2 text-sm font-medium disabled:pointer-events-none disabled:opacity-40"
    >
      <span
        aria-hidden="true"
        className="pointer-events-none absolute inset-y-0 left-0"
        style={{
          width: `${fill * 100}%`,
          backgroundColor: 'oklch(0.56 0.20 24 / 0.26)',
        }}
      />
      <Icon icon={icon} size={16} />
      <span className="relative z-10">
        {fill > 0 ? `Keep holding (${Math.round(fill * 100)}%)...` : label}
      </span>
    </button>
  );
}

/* ============================================================================
 * 8. ORIGIN-AWARE POPOVER MENU (Scales from exact computed trigger origin)
 * ========================================================================== */

interface OriginPopoverProps {
  trigger: (props: {
    open: boolean;
    toggle: (e: React.MouseEvent<HTMLElement>) => void;
  }) => React.ReactNode;
  children: (close: () => void) => React.ReactNode;
  align?: 'left' | 'right';
}

export function OriginPopover({
  trigger,
  children,
  align = 'right',
}: OriginPopoverProps) {
  const [open, setOpen] = useState(false);
  const [origin, setOrigin] = useState('top right');
  const wrapRef = useRef<HTMLDivElement>(null);
  const reduced = useReducedMotion();

  useEffect(() => {
    if (!open) return;
    const onDocDown = (e: MouseEvent) => {
      if (wrapRef.current && !wrapRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpen(false);
    };
    document.addEventListener('mousedown', onDocDown);
    document.addEventListener('keydown', onKey);
    return () => {
      document.removeEventListener('mousedown', onDocDown);
      document.removeEventListener('keydown', onKey);
    };
  }, [open]);

  const toggle = (e: React.MouseEvent<HTMLElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const relX = e.clientX ? Math.round(e.clientX - rect.left) : Math.round(rect.width / 2);
    setOrigin(`${align === 'right' ? `calc(100% - ${Math.max(12, rect.width - relX)}px)` : `${relX}px`} 0px`);
    setOpen((o) => !o);
  };

  return (
    <div ref={wrapRef} className="relative inline-block">
      {trigger({ open, toggle })}
      <AnimatePresence>
        {open ? (
          <motion.div
            role="dialog"
            initial={
              reduced
                ? { opacity: 0 }
                : { opacity: 0, scale: 0.88, filter: 'blur(4px)' }
            }
            animate={{ opacity: 1, scale: 1, filter: 'blur(0px)' }}
            exit={
              reduced
                ? { opacity: 0 }
                : { opacity: 0, scale: 0.92, filter: 'blur(4px)' }
            }
            transition={{ duration: reduced ? 0.01 : 0.19, ease: [0.22, 1, 0.36, 1] }}
            style={{
              transformOrigin: origin,
              backgroundColor: 'var(--bg-surface)',
              border: '1px solid var(--border-strong)',
              boxShadow: 'var(--shadow-popover)',
            }}
            className={`absolute z-50 mt-2 min-w-[260px] rounded-2xl p-3 ${
              align === 'right' ? 'right-0' : 'left-0'
            }`}
          >
            {children(() => setOpen(false))}
          </motion.div>
        ) : null}
      </AnimatePresence>
    </div>
  );
}

/* ============================================================================
 * 9. TOAST VIEWPORT
 * ========================================================================== */

export function ToastViewport() {
  const toasts = useAppStore((s) => s.toasts);
  const dismiss = useAppStore((s) => s.dismissToast);

  return (
    <div
      aria-live="polite"
      className="pointer-events-none fixed right-4 bottom-20 z-50 flex flex-col gap-2 md:bottom-5"
    >
      <AnimatePresence>
        {toasts.map((t) => (
          <motion.div
            key={t.id}
            initial={{ opacity: 0, y: 14, scale: 0.95 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: 8, scale: 0.95 }}
            transition={{ duration: 0.18 }}
            style={{
              backgroundColor: 'var(--bg-surface)',
              border: '1px solid var(--border-strong)',
              boxShadow: 'var(--shadow-popover)',
            }}
            className="pointer-events-auto flex max-w-sm items-start gap-3 rounded-xl px-4 py-3 text-sm"
          >
            <div className="flex-1">
              <div className="font-medium" style={{ color: 'var(--text-primary)' }}>
                {t.title}
              </div>
              {t.detail ? (
                <div className="mt-0.5 text-xs" style={{ color: 'var(--text-secondary)' }}>
                  {t.detail}
                </div>
              ) : null}
            </div>
            <button
              type="button"
              aria-label="Dismiss notification"
              onClick={() => dismiss(t.id)}
              className="cursor-pointer rounded-lg p-1 opacity-70 hover:opacity-100"
            >
              <Icon icon={X} size={16} />
            </button>
          </motion.div>
        ))}
      </AnimatePresence>
    </div>
  );
}
