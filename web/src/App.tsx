import type { LucideIcon } from 'lucide-react';
import {
  Activity,
  BookOpen,
  FlaskConical,
  Gamepad2,
  HelpCircle,
  Home,
  Info,
  MessageSquare,
  MoreHorizontal,
  Trophy,
  Users,
  X,
} from 'lucide-react';
import { AnimatePresence, motion } from 'motion/react';
import { useEffect, useState } from 'react';
import { Icon, SwapIcon } from './components/ui/Icon';
import { Button, IconButton, OriginPopover, ToastViewport } from './components/ui/Primitives';
import { ThemeToggle } from './components/ui/ThemeToggle';
import { AboutPage } from './pages/AboutPage';
import { ArenaPage } from './pages/ArenaPage';
import { DesignSystemPage } from './pages/DesignSystemPage';
import { LanguageLabPage } from './pages/LanguageLabPage';
import { NotebookPage } from './pages/NotebookPage';
import { OverviewPage } from './pages/OverviewPage';
import { PlaygroundPage } from './pages/PlaygroundPage';
import { PopulationsPage } from './pages/PopulationsPage';
import { ReplayPage } from './pages/ReplayPage';
import { RewardLensPage } from './pages/RewardLensPage';
import { type AppSection, useAppStore } from './store/useAppStore';

interface NavItem {
  id: AppSection;
  label: string;
  short: string;
  icon: LucideIcon;
  primary: boolean;
}

const NAV: NavItem[] = [
  { id: 'overview', label: 'Overview', short: 'Home', icon: Home, primary: true },
  { id: 'language-lab', label: 'Language Lab', short: 'Lab', icon: FlaskConical, primary: true },
  { id: 'replay', label: 'Replay', short: 'Replay', icon: MessageSquare, primary: false },
  { id: 'arena', label: 'Method Arena', short: 'Arena', icon: Trophy, primary: true },
  { id: 'populations', label: 'Populations', short: 'Pops', icon: Users, primary: false },
  { id: 'playground', label: 'Playground', short: 'Play', icon: Gamepad2, primary: true },
  { id: 'rewards', label: 'Reward Lens', short: 'Reward', icon: Activity, primary: false },
  { id: 'notebook', label: 'Notebook', short: 'Notes', icon: BookOpen, primary: false },
  { id: 'about', label: 'About', short: 'About', icon: Info, primary: false },
];

function renderSection(section: AppSection) {
  switch (section) {
    case 'overview':
      return <OverviewPage />;
    case 'language-lab':
      return <LanguageLabPage />;
    case 'replay':
      return <ReplayPage />;
    case 'arena':
      return <ArenaPage />;
    case 'populations':
      return <PopulationsPage />;
    case 'playground':
      return <PlaygroundPage />;
    case 'rewards':
      return <RewardLensPage />;
    case 'notebook':
      return <NotebookPage />;
    case 'about':
      return <AboutPage />;
    case 'design':
      return <DesignSystemPage />;
    default:
      return <OverviewPage />;
  }
}

export default function App() {
  const activeSection = useAppStore((s) => s.activeSection);
  const setActiveSection = useAppStore((s) => s.setActiveSection);

  useEffect(() => {
    window.scrollTo({ top: 0 });
  }, [activeSection]);

  useEffect(() => {
    const onPop = () => {
      const hash = window.location.hash.replace(/^#/, '');
      const match = NAV.find((n) => n.id === hash);
      if (window.location.pathname === '/design') useAppStore.setState({ activeSection: 'design' });
      else if (match) useAppStore.setState({ activeSection: match.id });
    };
    window.addEventListener('popstate', onPop);
    return () => window.removeEventListener('popstate', onPop);
  }, []);

  const [moreOpen, setMoreOpen] = useState(false);
  const mobileNav = NAV.filter((n) => n.primary);
  const mobileMore = NAV.filter((n) => !n.primary);
  const moreActive = mobileMore.some((n) => n.id === activeSection);

  return (
    <div className="min-h-screen pb-20 md:pb-0" style={{ backgroundColor: 'var(--bg-canvas)', color: 'var(--text-primary)' }}>
      <a
        href="#main-content"
        className="sr-only focus:not-sr-only focus:fixed focus:top-2 focus:left-2 focus:z-50 focus:rounded-lg focus:px-3 focus:py-2"
        style={{ backgroundColor: 'var(--bg-surface)' }}
      >
        Skip to content
      </a>
      <header
        style={{ backgroundColor: 'var(--bg-surface)', borderBottom: '1px solid var(--border-subtle)' }}
        className="sticky top-0 z-40 backdrop-blur-md"
      >
        <div className="mx-auto flex max-w-7xl items-center justify-between gap-3 px-4 py-2.5">
          <button
            type="button"
            onClick={() => setActiveSection('overview')}
            className="inline-flex min-h-11 cursor-pointer items-center gap-2.5 text-left"
            aria-label="LEXICON home"
          >
            <span
              style={{
                backgroundColor: 'var(--accent-soft)',
                border: '1px solid var(--border-accent)',
                color: 'var(--accent-primary)',
              }}
              className="inline-flex h-9 w-9 items-center justify-center rounded-xl font-semibold"
              aria-hidden="true"
            >
              ◆
            </span>
            <span>
              <span className="block text-sm font-bold tracking-tight">LEXICON</span>
              <span className="hidden text-[11px] sm:block" style={{ color: 'var(--text-muted)' }}>
                Emergent Language Lab
              </span>
            </span>
          </button>

          <nav aria-label="Sections" className="masked-scroller-x hidden flex-1 overflow-x-auto md:block">
            <ul className="flex items-center justify-center gap-0.5 px-2">
              {NAV.map((n) => {
                const active = activeSection === n.id;
                return (
                  <li key={n.id}>
                    <button
                      type="button"
                      aria-current={active ? 'page' : undefined}
                      onClick={() => setActiveSection(n.id)}
                      className="inline-flex min-h-10 cursor-pointer items-center gap-1.5 whitespace-nowrap rounded-xl px-2.5 py-1.5 text-xs font-medium transition-colors lg:text-sm"
                      style={{
                        backgroundColor: active ? 'var(--accent-soft)' : 'transparent',
                        color: active ? 'var(--accent-primary)' : 'var(--text-secondary)',
                        border: active ? '1px solid var(--border-accent)' : '1px solid transparent',
                      }}
                    >
                      <Icon icon={n.icon} size={16} />
                      <span className="hidden lg:inline">{n.label}</span>
                      <span className="lg:hidden">{n.short}</span>
                    </button>
                  </li>
                );
              })}
            </ul>
          </nav>

          <div className="flex items-center gap-2">
            <OriginPopover
              trigger={({ toggle }) => (
                <IconButton icon={HelpCircle} ariaLabel="Help" onClick={toggle} />
              )}
            >
              {(close) => (
                <div className="space-y-2 text-xs">
                  <div className="flex items-center gap-1.5 font-semibold">
                    <Icon icon={HelpCircle} size={16} />
                    <span>Reading emergent languages</span>
                  </div>
                  <p style={{ color: 'var(--text-secondary)' }}>
                    Every symbol has a glyph and an OKLCH hue of equal lightness. Click a symbol in
                    the Language Lab to dim everything that does not use it.
                  </p>
                  <p style={{ color: 'var(--text-secondary)' }}>
                    Keyboard: Tab through controls, arrow keys move inside the matrix, Enter focuses
                    a symbol, Esc closes menus.
                  </p>
                  <div className="grid grid-cols-2 gap-2">
                    <Button
                      variant="secondary"
                      onClick={() => {
                        close();
                        setActiveSection('about');
                      }}
                    >
                      Methods
                    </Button>
                    <Button
                      variant="ghost"
                      onClick={() => {
                        close();
                        setActiveSection('design');
                      }}
                    >
                      /design
                    </Button>
                  </div>
                </div>
              )}
            </OriginPopover>
            <ThemeToggle />
          </div>
        </div>
      </header>

      <main id="main-content">{renderSection(activeSection)}</main>

      {/* Mobile bottom tab bar in thumb reach (Fitts) */}
      <nav
        aria-label="Primary sections"
        className="fixed inset-x-0 bottom-0 z-40 md:hidden"
        onKeyDown={(e) => {
          if (e.key === 'Escape') setMoreOpen(false);
        }}
        style={{
          backgroundColor: 'var(--bg-surface)',
          borderTop: '1px solid var(--border-subtle)',
          paddingBottom: 'env(safe-area-inset-bottom)',
        }}
      >
        <AnimatePresence>
          {moreOpen ? (
            <motion.ul
              initial={{ opacity: 0, y: 12, scale: 0.96 }}
              animate={{ opacity: 1, y: 0, scale: 1 }}
              exit={{ opacity: 0, y: 8, scale: 0.96 }}
              transition={{ duration: 0.18 }}
              style={{
                transformOrigin: 'calc(100% - 36px) 100%',
                backgroundColor: 'var(--bg-surface)',
                border: '1px solid var(--border-strong)',
                boxShadow: 'var(--shadow-popover)',
              }}
              className="absolute right-2 bottom-full mb-2 w-52 space-y-1 rounded-2xl p-2"
            >
              {mobileMore.map((n) => (
                <li key={n.id}>
                  <button
                    type="button"
                    aria-current={activeSection === n.id ? 'page' : undefined}
                    onClick={() => {
                      setMoreOpen(false);
                      setActiveSection(n.id);
                    }}
                    className="flex min-h-11 w-full cursor-pointer items-center gap-2 rounded-xl px-3 text-sm"
                    style={{
                      backgroundColor: activeSection === n.id ? 'var(--accent-soft)' : 'transparent',
                      color: activeSection === n.id ? 'var(--accent-primary)' : 'var(--text-primary)',
                    }}
                  >
                    <Icon icon={n.icon} size={20} />
                    <span>{n.label}</span>
                  </button>
                </li>
              ))}
            </motion.ul>
          ) : null}
        </AnimatePresence>
        <ul className="grid grid-cols-5">
          {mobileNav.map((n) => {
            const active = activeSection === n.id;
            return (
              <li key={n.id}>
                <button
                  type="button"
                  aria-current={active ? 'page' : undefined}
                  onClick={() => {
                    setMoreOpen(false);
                    setActiveSection(n.id);
                  }}
                  className="flex min-h-14 w-full cursor-pointer flex-col items-center justify-center gap-0.5 text-[11px] font-medium"
                  style={{ color: active ? 'var(--accent-primary)' : 'var(--text-secondary)' }}
                >
                  <Icon icon={n.icon} size={20} />
                  <span>{n.short}</span>
                </button>
              </li>
            );
          })}
          <li>
            <button
              type="button"
              aria-expanded={moreOpen}
              aria-label="More sections"
              onClick={() => setMoreOpen((o) => !o)}
              className="flex min-h-14 w-full cursor-pointer flex-col items-center justify-center gap-0.5 text-[11px] font-medium"
              style={{ color: moreActive || moreOpen ? 'var(--accent-primary)' : 'var(--text-secondary)' }}
            >
              <SwapIcon
                stateKey={moreOpen ? 'close-more' : 'open-more'}
                icon={moreOpen ? X : MoreHorizontal}
                size={20}
              />
              <span>{moreOpen ? 'Close' : 'More'}</span>
            </button>
          </li>
        </ul>
      </nav>

      <ToastViewport />
    </div>
  );
}
