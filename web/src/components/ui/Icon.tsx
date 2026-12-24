import type { LucideIcon } from 'lucide-react';
import { AnimatePresence, motion, useReducedMotion } from 'motion/react';

export type IconSize = 16 | 20 | 24;

interface IconProps {
  icon: LucideIcon;
  size?: IconSize;
  className?: string;
  ariaLabel?: string;
}

/**
 * Unified Icon wrapper enforcing matched stroke weight (1.75) and strict 16 / 20 / 24 sizes.
 */
export function Icon({ icon: LucideComp, size = 20, className = '', ariaLabel }: IconProps) {
  return (
    <LucideComp
      size={size}
      strokeWidth={1.75}
      className={`shrink-0 ${className}`}
      aria-hidden={ariaLabel ? undefined : true}
      aria-label={ariaLabel}
    />
  );
}

interface SwapIconProps {
  stateKey: string;
  icon: LucideIcon;
  size?: IconSize;
  className?: string;
}

/**
 * Crossfade icons with blur (<SwapIcon />):
 * opacity 0 -> 1, scale 0.85 -> 1, filter blur(6px) -> blur(0px) in ~220ms.
 */
export function SwapIcon({ stateKey, icon, size = 20, className = '' }: SwapIconProps) {
  const reduced = useReducedMotion();

  return (
    <span
      className="relative inline-flex items-center justify-center"
      style={{ width: size, height: size }}
    >
      <AnimatePresence mode="popLayout" initial={false}>
        <motion.span
          key={stateKey}
          initial={
            reduced
              ? { opacity: 1 }
              : { opacity: 0, scale: 0.85, filter: 'blur(6px)' }
          }
          animate={{ opacity: 1, scale: 1, filter: 'blur(0px)' }}
          exit={
            reduced
              ? { opacity: 0 }
              : { opacity: 0, scale: 0.85, filter: 'blur(6px)' }
          }
          transition={{ duration: reduced ? 0.01 : 0.22, ease: [0.22, 1, 0.36, 1] }}
          className="inline-flex items-center justify-center"
        >
          <Icon icon={icon} size={size} className={className} />
        </motion.span>
      </AnimatePresence>
    </span>
  );
}
