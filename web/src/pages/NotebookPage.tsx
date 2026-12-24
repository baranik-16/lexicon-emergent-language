import { BookOpen, Download, Trash2 } from 'lucide-react';
import { DataStateCard, SectionHeader } from '../components/ui/DataState';
import { Icon } from '../components/ui/Icon';
import { Button, Card, HoldButton, MaskedScroller, MaskReveal } from '../components/ui/Primitives';
import { MessageString, SymbolChip } from '../components/ui/SymbolChip';
import { useAppStore } from '../store/useAppStore';

export function NotebookPage() {
  const symbolNotes = useAppStore((s) => s.symbolNotes);
  const bookmarks = useAppStore((s) => s.bookmarks);
  const clearNotebook = useAppStore((s) => s.clearNotebook);
  const pushToast = useAppStore((s) => s.pushToast);
  const setActiveSection = useAppStore((s) => s.setActiveSection);
  const setSelectedRunId = useAppStore((s) => s.setSelectedRunId);

  const notes = Object.values(symbolNotes).sort((a, b) => b.updatedAt.localeCompare(a.updatedAt));
  const isEmpty = notes.length === 0 && bookmarks.length === 0;

  const exportJson = () => {
    const blob = new Blob(
      [JSON.stringify({ exported_at: new Date().toISOString(), symbol_notes: notes, bookmarks }, null, 2)],
      { type: 'application/json' },
    );
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'lexicon_notebook.json';
    a.click();
    URL.revokeObjectURL(url);
    pushToast({ title: 'Notebook exported as JSON' });
  };

  return (
    <div className="mx-auto max-w-7xl space-y-6 px-4 py-8">
      <SectionHeader
        eyebrow="YOUR ANNOTATIONS • NOTEBOOK"
        title="Symbol Hypotheses & Bookmarks"
        description="Names you give to symbols in the Language Lab and episodes you bookmark in Conversation Replay are stored only in this browser (localStorage)."
        actions={
          <>
            <Button variant="secondary" icon={Download} onClick={exportJson} disabled={isEmpty}>
              Export JSON
            </Button>
            <HoldButton
              label="Hold to clear all"
              icon={Trash2}
              disabled={isEmpty}
              onConfirm={() => {
                clearNotebook();
                pushToast({ title: 'Notebook cleared', tone: 'warning' });
              }}
            />
          </>
        }
      />

      {isEmpty ? (
        <DataStateCard
          title="Your notebook is empty"
          description="Open the Language Lab, click a symbol to focus it, and give it a name — or bookmark an episode in Conversation Replay."
          actionLabel="Open Language Lab"
          onAction={() => setActiveSection('language-lab')}
        />
      ) : (
        <div className="grid gap-6 lg:grid-cols-2">
          <MaskReveal>
            <Card className="space-y-3">
              <div className="flex items-center gap-2">
                <Icon icon={BookOpen} size={20} />
                <h2 className="text-base font-semibold">Named symbols ({notes.length})</h2>
              </div>
              <MaskedScroller maxHeightClass="max-h-[560px]">
                <ul className="space-y-2">
                  {notes.map((n) => (
                    <li
                      key={n.key}
                      className="rounded-xl p-3 text-sm"
                      style={{ backgroundColor: 'var(--bg-elevated)', border: '1px solid var(--border-subtle)' }}
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <SymbolChip symbolId={n.symbolId} customLabel={n.customName} size="md" />
                        <button
                          type="button"
                          className="min-h-11 cursor-pointer text-xs underline-offset-2 hover:underline"
                          style={{ color: 'var(--accent-primary)' }}
                          onClick={() => {
                            setSelectedRunId(n.runId);
                            useAppStore.setState({ focusedSymbolId: n.symbolId });
                            setActiveSection('language-lab');
                          }}
                        >
                          {n.runId}
                        </button>
                      </div>
                      <p className="mt-1.5 text-xs" style={{ color: 'var(--text-secondary)' }}>
                        {n.notes}
                      </p>
                    </li>
                  ))}
                </ul>
              </MaskedScroller>
            </Card>
          </MaskReveal>

          <MaskReveal delay={0.06}>
            <Card className="space-y-3">
              <h2 className="text-base font-semibold">Bookmarked episodes ({bookmarks.length})</h2>
              <MaskedScroller maxHeightClass="max-h-[560px]">
                <ul className="space-y-2">
                  {bookmarks.map((b) => (
                    <li
                      key={b.key}
                      className="space-y-1.5 rounded-xl p-3 text-sm"
                      style={{ backgroundColor: 'var(--bg-elevated)', border: '1px solid var(--border-subtle)' }}
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="font-semibold">
                          Ep #{b.episodeId} • {b.targetLabel.replace(/_/g, ' ')}
                        </span>
                        <span
                          className="font-mono-tabular text-xs"
                          style={{ color: b.correct ? 'var(--status-success)' : 'var(--status-danger)' }}
                        >
                          {b.correct ? 'correct' : 'wrong'}
                        </span>
                      </div>
                      <div className="text-xs" style={{ color: 'var(--text-muted)' }}>
                        {b.runTitle}
                      </div>
                      <MessageString tokens={b.message} useEos={b.game === 'referential'} size="sm" runId={b.runId} />
                    </li>
                  ))}
                </ul>
              </MaskedScroller>
            </Card>
          </MaskReveal>
        </div>
      )}
    </div>
  );
}
