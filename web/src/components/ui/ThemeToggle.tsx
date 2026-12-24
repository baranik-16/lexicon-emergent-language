import { Moon, Sun } from 'lucide-react';
import { useRef } from 'react';
import { flushSync } from 'react-dom';
import { useAppStore } from '../../store/useAppStore';
import { SwapIcon } from './Icon';

type ViewTransitionDoc = Document & {
  startViewTransition?: (callback: () => void) => { ready: Promise<void> };
};

/**
 * MANDATORY DARK MODE WIPE:
 * Uses document.startViewTransition with a circular clip-path expanding from the
 * exact centre of this toggle button to the farthest viewport corner (~650ms, ease-in-out).
 * Falls back to a 150ms fade when unsupported or under prefers-reduced-motion.
 */
export function ThemeToggle() {
  const theme = useAppStore((s) => s.theme);
  const setTheme = useAppStore((s) => s.setTheme);
  const btnRef = useRef<HTMLButtonElement>(null);

  const handleToggle = () => {
    const nextTheme = theme === 'dark' ? 'light' : 'dark';
    const doc = document as ViewTransitionDoc;
    const prefersReduced =
      typeof window !== 'undefined' &&
      window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;

    const btn = btnRef.current;
    if (!btn || prefersReduced || typeof doc.startViewTransition !== 'function') {
      document.documentElement.classList.add('theme-fade-fallback');
      setTheme(nextTheme);
      window.setTimeout(() => {
        document.documentElement.classList.remove('theme-fade-fallback');
      }, 180);
      return;
    }

    const rect = btn.getBoundingClientRect();
    const cx = rect.left + rect.width / 2;
    const cy = rect.top + rect.height / 2;
    const maxDx = Math.max(cx, window.innerWidth - cx);
    const maxDy = Math.max(cy, window.innerHeight - cy);
    const endRadius = Math.hypot(maxDx, maxDy);

    const transition = doc.startViewTransition(() => {
      flushSync(() => {
        setTheme(nextTheme);
      });
    });

    transition.ready
      .then(() => {
        document.documentElement.animate(
          {
            clipPath: [
              `circle(0px at ${cx}px ${cy}px)`,
              `circle(${endRadius}px at ${cx}px ${cy}px)`,
            ],
          },
          {
            duration: 650,
            easing: 'cubic-bezier(0.4, 0, 0.2, 1)',
            pseudoElement: '::view-transition-new(root)',
          },
        );
      })
      .catch(() => {
        // Ignore aborted view transitions if toggled rapidly
      });
  };

  const isDark = theme === 'dark';

  return (
    <button
      ref={btnRef}
      type="button"
      onClick={handleToggle}
      data-testid="theme-toggle"
      aria-label={isDark ? 'Switch to light theme' : 'Switch to dark theme'}
      title={isDark ? 'Switch to light theme' : 'Switch to dark theme'}
      className="inline-flex min-h-11 min-w-11 cursor-pointer items-center justify-center rounded-xl transition-transform duration-150 active:scale-95"
      style={{
        backgroundColor: 'var(--bg-elevated)',
        border: '1px solid var(--border-subtle)',
        color: 'var(--text-primary)',
      }}
    >
      <SwapIcon stateKey={theme} icon={isDark ? Sun : Moon} size={20} />
    </button>
  );
}
