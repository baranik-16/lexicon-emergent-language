import { HelpCircle, Sparkles } from 'lucide-react';
import { Icon } from './components/ui/Icon';
import { Button, IconButton, OriginPopover, ToastViewport } from './components/ui/Primitives';
import { ThemeToggle } from './components/ui/ThemeToggle';
import { DesignSystemPage } from './pages/DesignSystemPage';
import { useAppStore } from './store/useAppStore';

export default function App() {
  const activeSection = useAppStore((s) => s.activeSection);
  const setActiveSection = useAppStore((s) => s.setActiveSection);

  return (
    <div className="min-h-screen" style={{ backgroundColor: 'var(--bg-canvas)', color: 'var(--text-primary)' }}>
      <header
        style={{
          backgroundColor: 'var(--bg-surface)',
          borderBottom: '1px solid var(--border-subtle)',
        }}
        className="sticky top-0 z-40 backdrop-blur-md"
      >
        <div className="mx-auto flex max-w-7xl items-center justify-between gap-4 px-4 py-3">
          <button
            type="button"
            onClick={() => setActiveSection('overview')}
            className="inline-flex cursor-pointer items-center gap-2.5 text-left"
          >
            <span
              style={{
                backgroundColor: 'var(--accent-soft)',
                border: '1px solid var(--border-accent)',
                color: 'var(--accent-primary)',
              }}
              className="inline-flex h-9 w-9 items-center justify-center rounded-xl font-semibold"
            >
              ◆
            </span>
            <div>
              <div className="text-sm font-bold tracking-tight">LEXICON</div>
              <div className="text-[11px]" style={{ color: 'var(--text-muted)' }}>
                Emergent Language Lab
              </div>
            </div>
          </button>

          <div className="flex items-center gap-2">
            <Button
              variant={activeSection === 'design' ? 'primary' : 'ghost'}
              icon={Sparkles}
              onClick={() => setActiveSection(activeSection === 'design' ? 'overview' : 'design')}
            >
              {activeSection === 'design' ? 'Viewing /design' : 'Design System'}
            </Button>
            <OriginPopover
              trigger={({ toggle }) => (
                <IconButton icon={HelpCircle} ariaLabel="Help and keyboard shortcuts" onClick={toggle} />
              )}
            >
              {(close) => (
                <div className="space-y-2 text-xs">
                  <div className="flex items-center gap-1.5 font-semibold">
                    <Icon icon={HelpCircle} size={16} />
                    <span>Reading Emergent Languages</span>
                  </div>
                  <p style={{ color: 'var(--text-secondary)' }}>
                    Every symbol pairs a geometric glyph with an equal-weight OKLCH hue. Click any
                    symbol to isolate objects sharing that morpheme.
                  </p>
                  <Button variant="secondary" onClick={close} className="w-full">
                    Got it
                  </Button>
                </div>
              )}
            </OriginPopover>
            <ThemeToggle />
          </div>
        </div>
      </header>

      <main>
        <DesignSystemPage />
      </main>

      <ToastViewport />
    </div>
  );
}
