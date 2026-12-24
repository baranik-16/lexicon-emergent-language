import { Bookmark, HelpCircle, Play, Sparkles, Trash2 } from 'lucide-react';
import { useState } from 'react';
import { DecodeText } from '../components/ui/DecodeText';
import { Icon, SwapIcon } from '../components/ui/Icon';
import {
  Button,
  Card,
  HandoffContainer,
  HoldButton,
  IconButton,
  Input,
  MaskedScroller,
  MaskReveal,
  OriginPopover,
  PillGroup,
  ProgressButton,
  RubberSlider,
  Skeleton,
} from '../components/ui/Primitives';
import { MessageString, SymbolChip } from '../components/ui/SymbolChip';
import { ThemeToggle } from '../components/ui/ThemeToggle';
import { useAppStore } from '../store/useAppStore';

export function DesignSystemPage() {
  const pushToast = useAppStore((s) => s.pushToast);
  const [pill, setPill] = useState<'tokens' | 'motion' | 'symbols'>('tokens');
  const [loadingSim, setLoadingSim] = useState(false);
  const [sliderVal, setSliderVal] = useState(16);
  const [progress, setProgress] = useState<number | null>(null);
  const [bookmarked, setBookmarked] = useState(false);
  const [focusSym, setFocusSym] = useState<number | null>(null);

  const handlePillChange = (next: 'tokens' | 'motion' | 'symbols') => {
    setPill(next);
    setLoadingSim(true);
    window.setTimeout(() => setLoadingSim(false), 180);
  };

  const runProgressDemo = () => {
    setProgress(0.05);
    let step = 1;
    const timer = window.setInterval(() => {
      step += 1;
      if (step >= 10) {
        window.clearInterval(timer);
        setProgress(null);
        pushToast({ title: 'Evolution replay completed', tone: 'success' });
      } else {
        setProgress(step / 10);
      }
    }, 120);
  };

  return (
    <div className="mx-auto max-w-6xl space-y-8 px-4 py-8">
      <MaskReveal>
        <Card hero className="flex flex-col justify-between gap-4 sm:flex-row sm:items-center">
          <div>
            <div className="text-xs font-semibold tracking-wider uppercase" style={{ color: 'var(--accent-primary)' }}>
              LEXICON Design System • /design
            </div>
            <h1 className="mt-1 text-3xl font-semibold tracking-tight sm:text-4xl">
              Do agents <span className="font-serif-italic text-[1.12em]">invent</span> a{' '}
              <DecodeText text="language?" />
            </h1>
            <p className="mt-2 max-w-2xl text-sm" style={{ color: 'var(--text-secondary)' }}>
              Native OKLCH neutral ramp, golden-angle symbol hue + glyph wheel, alpha-only borders,
              1.75px matched icon stroke weights, and circular View Transition dark-mode wipe.
            </p>
          </div>
          <div className="flex items-center gap-3">
            <ThemeToggle />
            <OriginPopover
              trigger={({ toggle }) => (
                <IconButton icon={HelpCircle} ariaLabel="Origin-aware menu demo" onClick={toggle} />
              )}
            >
              {(close) => (
                <div className="space-y-2 text-xs">
                  <div className="font-semibold">Origin-Aware Popover</div>
                  <p style={{ color: 'var(--text-secondary)' }}>
                    Scales smoothly from the exact pointer trigger coordinates.
                  </p>
                  <Button variant="secondary" onClick={close} className="w-full">
                    Close popover
                  </Button>
                </div>
              )}
            </OriginPopover>
          </div>
        </Card>
      </MaskReveal>

      <div className="space-y-4">
        <PillGroup
          ariaLabel="Design showcase filter"
          value={pill}
          onChange={handlePillChange}
          options={[
            { value: 'tokens', label: 'OKLCH Palette & Symbols', badge: '20' },
            { value: 'motion', label: 'Interactive Primitives' },
            { value: 'symbols', label: 'Stage-the-Focus Matrix' },
          ]}
        />

        <HandoffContainer
          stateKey={pill}
          isLoading={loadingSim}
          skeleton={
            <div className="grid gap-4 sm:grid-cols-3">
              <Skeleton className="h-36" />
              <Skeleton className="h-36" />
              <Skeleton className="h-36" />
            </div>
          }
        >
          <div className="grid gap-6 md:grid-cols-2">
            <Card className="space-y-4">
              <h2 className="text-base font-semibold">20-Symbol OKLCH + Glyph Wheel</h2>
              <p className="text-xs" style={{ color: 'var(--text-secondary)' }}>
                Click any symbol below to trigger <strong>Stage the Focus</strong> (dimming non-matching tokens).
              </p>
              <div className="flex flex-wrap gap-2">
                {Array.from({ length: 16 }, (_, i) => (
                  <SymbolChip
                    key={i}
                    symbolId={i}
                    active={focusSym === i}
                    dimmed={focusSym !== null && focusSym !== i}
                    onClick={() => setFocusSym((cur) => (cur === i ? null : i))}
                  />
                ))}
              </div>
              <div className="pt-2">
                <div className="mb-1.5 text-xs font-medium" style={{ color: 'var(--text-muted)' }}>
                  Decoded Sample Utterance:
                </div>
                <MessageString
                  tokens={[3, 9, 13, 0]}
                  decode
                  focusedSymbolId={focusSym}
                  onSelectSymbol={(s) => setFocusSym((c) => (c === s ? null : s))}
                />
              </div>
            </Card>

            <Card className="space-y-5">
              <h2 className="text-base font-semibold">Micro-Interaction Controls</h2>
              <div className="flex flex-wrap items-center gap-3">
                <Button
                  variant="primary"
                  icon={Sparkles}
                  pulseOnClick
                  onClick={() =>
                    pushToast({ title: 'Pulse confirmed', detail: 'Feedback delivered under 100ms.' })
                  }
                >
                  Pulse to Confirm
                </Button>

                <button
                  type="button"
                  onClick={() => setBookmarked((b) => !b)}
                  style={{
                    backgroundColor: 'var(--bg-elevated)',
                    border: '1px solid var(--border-subtle)',
                  }}
                  className="inline-flex min-h-11 cursor-pointer items-center gap-2 rounded-xl px-3.5 text-sm font-medium"
                >
                  <SwapIcon
                    stateKey={bookmarked ? 'saved' : 'unsaved'}
                    icon={Bookmark}
                    size={16}
                    className={bookmarked ? 'text-amber-500' : ''}
                  />
                  <span>{bookmarked ? 'Bookmarked' : 'Blurred Icon Swap'}</span>
                </button>
              </div>

              <div className="flex flex-wrap items-center gap-3">
                <ProgressButton
                  label="Replay language evolution"
                  icon={Play}
                  progress={progress}
                  onStart={runProgressDemo}
                />
                <HoldButton
                  label="Hold to Confirm Reset"
                  icon={Trash2}
                  onConfirm={() =>
                    pushToast({ title: 'Hold-to-confirm triggered', tone: 'warning' })
                  }
                />
              </div>

              <RubberSlider
                label="Vocabulary Size V (Drag past ends for rubber-band)"
                min={4}
                max={64}
                step={4}
                value={sliderVal}
                valueLabel={`V = ${sliderVal}`}
                onChange={setSliderVal}
              />

              <Input placeholder="Alpha-border input with OKLCH focus ring..." />
            </Card>
          </div>
        </HandoffContainer>
      </div>

      <Card className="space-y-3">
        <div className="flex items-center justify-between">
          <h2 className="text-base font-semibold">Masked-Edge Scroller & Matched Icon Weights (16 / 20 / 24)</h2>
          <div className="flex items-center gap-3" style={{ color: 'var(--text-secondary)' }}>
            <Icon icon={Sparkles} size={16} />
            <Icon icon={Sparkles} size={20} />
            <Icon icon={Sparkles} size={24} />
          </div>
        </div>
        <MaskedScroller maxHeightClass="max-h-40">
          <div className="space-y-2 text-sm">
            {Array.from({ length: 8 }, (_, idx) => (
              <div
                key={idx}
                style={{
                  backgroundColor: 'var(--bg-elevated)',
                  border: '1px solid var(--border-subtle)',
                }}
                className="flex items-center justify-between rounded-xl px-3.5 py-2.5"
              >
                <span>Episode #{idx + 1} • Crimson Circle</span>
                <MessageString tokens={[(idx % 7) + 1, ((idx + 3) % 7) + 1, 0]} size="sm" />
              </div>
            ))}
          </div>
        </MaskedScroller>
      </Card>
    </div>
  );
}
