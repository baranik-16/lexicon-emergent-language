import { create } from 'zustand';

export type ThemeMode = 'light' | 'dark';

export type AppSection =
  | 'overview'
  | 'language-lab'
  | 'replay'
  | 'arena'
  | 'populations'
  | 'playground'
  | 'rewards'
  | 'notebook'
  | 'about'
  | 'design';

export interface SymbolAnnotation {
  key: string; // `${runId}:${symbolId}`
  runId: string;
  symbolId: number;
  glyph: string;
  customName: string;
  notes: string;
  updatedAt: string;
}

export interface BookmarkedEpisode {
  key: string; // `${runId}:${episodeId}`
  runId: string;
  runTitle: string;
  episodeId: number;
  game: string;
  message: number[];
  targetLabel: string;
  correct: boolean;
  savedAt: string;
}

export interface ToastItem {
  id: string;
  title: string;
  detail?: string;
  tone?: 'neutral' | 'success' | 'warning';
}

interface NotebookPersistedState {
  version: 1;
  symbolNotes: Record<string, SymbolAnnotation>;
  bookmarks: BookmarkedEpisode[];
}

const THEME_KEY = 'lexicon-theme-v1';
const NOTEBOOK_KEY = 'lexicon-notebook-v1';

function readInitialTheme(): ThemeMode {
  if (typeof document !== 'undefined') {
    const attr = document.documentElement.dataset.theme;
    if (attr === 'dark' || attr === 'light') return attr;
  }
  try {
    const stored = window.localStorage.getItem(THEME_KEY);
    if (stored === 'dark' || stored === 'light') return stored;
  } catch {
    // Ignore storage block
  }
  if (typeof window !== 'undefined' && window.matchMedia?.('(prefers-color-scheme: dark)').matches) {
    return 'dark';
  }
  return 'light';
}

function readInitialSection(): AppSection {
  if (typeof window === 'undefined') return 'overview';
  const path = window.location.pathname.replace(/^\/+|\/+$/g, '');
  if (path === 'design') return 'design';
  const valid: AppSection[] = [
    'overview',
    'language-lab',
    'replay',
    'arena',
    'populations',
    'playground',
    'rewards',
    'notebook',
    'about',
    'design',
  ];
  const hash = window.location.hash.replace(/^#/, '') as AppSection;
  if (valid.includes(hash)) return hash;
  if (valid.includes(path as AppSection)) return path as AppSection;
  return 'overview';
}

function loadNotebook(): NotebookPersistedState {
  try {
    const raw = window.localStorage.getItem(NOTEBOOK_KEY);
    if (!raw) return { version: 1, symbolNotes: {}, bookmarks: [] };
    const parsed = JSON.parse(raw) as NotebookPersistedState;
    if (parsed && parsed.version === 1) {
      return {
        version: 1,
        symbolNotes: parsed.symbolNotes ?? {},
        bookmarks: Array.isArray(parsed.bookmarks) ? parsed.bookmarks : [],
      };
    }
  } catch {
    // Ignore malformed or blocked localStorage
  }
  return { version: 1, symbolNotes: {}, bookmarks: [] };
}

function saveNotebook(data: NotebookPersistedState): void {
  try {
    window.localStorage.setItem(NOTEBOOK_KEY, JSON.stringify(data));
  } catch {
    // Ignore quota / privacy errors safely
  }
}

interface AppState {
  theme: ThemeMode;
  activeSection: AppSection;
  selectedRunId: string;
  focusedSymbolId: number | null;
  symbolNotes: Record<string, SymbolAnnotation>;
  bookmarks: BookmarkedEpisode[];
  dismissedEpisodes: Record<string, boolean>;
  playgroundStats: { attempts: number; userCorrect: number; agentCorrect: number };
  toasts: ToastItem[];

  setTheme: (next: ThemeMode) => void;
  setActiveSection: (section: AppSection) => void;
  setSelectedRunId: (runId: string) => void;
  setFocusedSymbolId: (symbolId: number | null) => void;
  upsertSymbolNote: (note: Omit<SymbolAnnotation, 'key' | 'updatedAt'>) => void;
  toggleBookmark: (ep: Omit<BookmarkedEpisode, 'key' | 'savedAt'>) => boolean;
  dismissEpisode: (runId: string, episodeId: number) => void;
  clearNotebook: () => void;
  recordPlaygroundRound: (userOk: boolean, agentOk: boolean) => void;
  pushToast: (toast: Omit<ToastItem, 'id'>) => void;
  dismissToast: (id: string) => void;
}

const initialNotebook = typeof window !== 'undefined' ? loadNotebook() : { version: 1 as const, symbolNotes: {}, bookmarks: [] };

export const useAppStore = create<AppState>((set, get) => ({
  theme: readInitialTheme(),
  activeSection: readInitialSection(),
  selectedRunId: 'tierA_M6_iterated',
  focusedSymbolId: null,
  symbolNotes: initialNotebook.symbolNotes,
  bookmarks: initialNotebook.bookmarks,
  dismissedEpisodes: {},
  playgroundStats: { attempts: 0, userCorrect: 0, agentCorrect: 0 },
  toasts: [],

  setTheme: (next) => {
    if (typeof document !== 'undefined') {
      document.documentElement.dataset.theme = next;
      document.documentElement.classList.toggle('dark', next === 'dark');
    }
    try {
      window.localStorage.setItem(THEME_KEY, next);
    } catch {
      // Ignore storage block
    }
    set({ theme: next });
  },

  setActiveSection: (section) => {
    if (typeof window !== 'undefined') {
      if (window.location.pathname === '/design' && section !== 'design') {
        window.history.pushState({}, '', `/#${section}`);
      } else if (section === 'design') {
        window.history.pushState({}, '', '/design');
      } else {
        window.history.replaceState({}, '', `#${section}`);
      }
    }
    set({ activeSection: section });
  },

  setSelectedRunId: (runId) => set({ selectedRunId: runId, focusedSymbolId: null }),

  setFocusedSymbolId: (symbolId) =>
    set((s) => ({ focusedSymbolId: s.focusedSymbolId === symbolId ? null : symbolId })),

  upsertSymbolNote: (input) => {
    const key = `${input.runId}:${input.symbolId}`;
    const entry: SymbolAnnotation = {
      ...input,
      key,
      updatedAt: new Date().toISOString(),
    };
    const nextNotes = { ...get().symbolNotes, [key]: entry };
    saveNotebook({ version: 1, symbolNotes: nextNotes, bookmarks: get().bookmarks });
    set({ symbolNotes: nextNotes });
  },

  toggleBookmark: (input) => {
    const key = `${input.runId}:${input.episodeId}`;
    const existing = get().bookmarks;
    const exists = existing.some((b) => b.key === key);
    const nextBookmarks = exists
      ? existing.filter((b) => b.key !== key)
      : [{ ...input, key, savedAt: new Date().toISOString() }, ...existing];
    saveNotebook({ version: 1, symbolNotes: get().symbolNotes, bookmarks: nextBookmarks });
    set({ bookmarks: nextBookmarks });
    return !exists;
  },

  dismissEpisode: (runId, episodeId) =>
    set((s) => ({
      dismissedEpisodes: { ...s.dismissedEpisodes, [`${runId}:${episodeId}`]: true },
    })),

  clearNotebook: () => {
    saveNotebook({ version: 1, symbolNotes: {}, bookmarks: [] });
    set({ symbolNotes: {}, bookmarks: [] });
  },

  recordPlaygroundRound: (userOk, agentOk) =>
    set((s) => ({
      playgroundStats: {
        attempts: s.playgroundStats.attempts + 1,
        userCorrect: s.playgroundStats.userCorrect + (userOk ? 1 : 0),
        agentCorrect: s.playgroundStats.agentCorrect + (agentOk ? 1 : 0),
      },
    })),

  pushToast: (toast) => {
    const id = `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
    set((s) => ({ toasts: [...s.toasts.slice(-3), { ...toast, id }] }));
    window.setTimeout(() => {
      get().dismissToast(id);
    }, 3200);
  },

  dismissToast: (id) =>
    set((s) => ({ toasts: s.toasts.filter((t) => t.id !== id) })),
}));
