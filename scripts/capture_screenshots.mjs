// Automated Playwright screenshot & frame-sequence capture for LEXICON Phase 14.
// Run via: powershell -ExecutionPolicy Bypass -File scripts\qa_smoke.ps1 -Script scripts\capture_screenshots.mjs
import { mkdirSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = dirname(fileURLToPath(import.meta.url));
const ROOT = resolve(__dirname, '..');
const require = createRequire(resolve(ROOT, 'web', 'package.json'));
const { chromium } = require('@playwright/test');
const OUT_DIR = resolve(ROOT, 'docs', 'screenshots');
const FRAMES_DIR = resolve(OUT_DIR, '_frames');
mkdirSync(OUT_DIR, { recursive: true });
mkdirSync(FRAMES_DIR, { recursive: true });

const BASE = process.env.LEXICON_WEB_URL ?? 'http://127.0.0.1:4173';

async function attachOfflineRoute(page) {
  await page.route('**/*', (route) => {
    const u = route.request().url();
    if (u.startsWith(BASE) || u.startsWith('about:') || u.startsWith('data:')) return route.continue();
    return route.abort();
  });
}

async function openSection(page, section, waitMs = 450) {
  await page.goto('about:blank');
  await page.goto(`${BASE}/#${section}`, { waitUntil: 'load', timeout: 15000 });
  await page.waitForLoadState('networkidle', { timeout: 6000 }).catch(() => {});
  await page.waitForTimeout(waitMs);
}

const browser = await chromium.launch();

// 1. Desktop 1440x900 Light & Dark captures for every screen + key interactive states
for (const theme of ['light', 'dark']) {
  const ctx = await browser.newContext({
    viewport: { width: 1440, height: 900 },
    colorScheme: theme,
    reducedMotion: 'reduce',
  });
  const page = await ctx.newPage();
  await attachOfflineRoute(page);

  // Pre-seed a realistic Notebook entry + bookmark in localStorage for Notebook screenshot
  await page.addInitScript((t) => {
    window.localStorage.setItem('lexicon-theme-v1', t);
    window.localStorage.setItem(
      'lexicon-notebook-v1',
      JSON.stringify({
        version: 1,
        symbolNotes: {
          'tierA_M6_iterated:3': {
            key: 'tierA_M6_iterated:3',
            runId: 'tierA_M6_iterated',
            symbolId: 3,
            glyph: '▲',
            customName: 'primary-anchor',
            notes: 'High-MI Position 0 prefix morpheme emerging under cultural bottleneck B=320.',
            updatedAt: '2026-12-24T12:00:00.000Z',
          },
          'tierB_M6_iterated_cub:5': {
            key: 'tierB_M6_iterated_cub:5',
            runId: 'tierB_M6_iterated_cub',
            symbolId: 5,
            glyph: '★',
            customName: 'bill-shape-cone',
            notes: 'Tracks CUB-200 bill_shape morphology across unseen test species (NMI = 0.532).',
            updatedAt: '2026-12-24T12:05:00.000Z',
          },
        },
        bookmarks: [
          {
            key: 'tierA_M6_iterated:0',
            runId: 'tierA_M6_iterated',
            runTitle: 'Tier A • M6 Iterated Learning (Overall Winner)',
            episodeId: 0,
            game: 'referential',
            message: [1, 4, 7, 0],
            targetLabel: 'Held-out Compositional Object #0',
            correct: true,
            savedAt: '2026-12-24T12:10:00.000Z',
          },
          {
            key: 'game2_M4_tarmac_2w:0',
            runId: 'game2_M4_tarmac_2w',
            runTitle: 'Game 2 Gridworld • M4 TarMAC Attention (1 Guide + 2 Walkers)',
            episodeId: 0,
            game: 'navigation',
            message: [3, 8, 2, 11],
            targetLabel: '2-Walker TarMAC Targeted Trajectory',
            correct: true,
            savedAt: '2026-12-24T12:12:00.000Z',
          },
        ],
      }),
    );
  }, theme);

  // Overview
  await openSection(page, 'overview', 500);
  await page.screenshot({ path: resolve(OUT_DIR, `overview_${theme}.png`) });
  // Record theme toggle centre once (light) for exact dark-mode wipe GIF compositing
  if (theme === 'light') {
    const toggleBox = await page.getByTestId('theme-toggle').boundingBox();
    if (toggleBox) {
      console.log(
        `TOGGLE_CENTER=${Math.round(toggleBox.x + toggleBox.width / 2)},${Math.round(toggleBox.y + toggleBox.height / 2)}`,
      );
    }
  }

  // Language Lab (default scrolled slightly to frame metrics + matrix + legend)
  await openSection(page, 'language-lab', 600);
  await page.evaluate(() => window.scrollTo(0, 260));
  await page.waitForTimeout(200);
  await page.screenshot({ path: resolve(OUT_DIR, `language_lab_${theme}.png`) });

  // Capture Language Evolution frames (Gen 0 .. Gen 7) in Dark mode for animated GIF
  if (theme === 'dark') {
    await page.evaluate(() => window.scrollTo(0, 210));
    const slider = page.getByLabel(/Training \/ Cultural Checkpoint Scrubber/i);
    const maxAttr = Number((await slider.getAttribute('max')) ?? '7');
    for (let gen = 0; gen <= maxAttr; gen++) {
      await slider.evaluate((el, v) => {
        const setter = Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, 'value').set;
        setter.call(el, String(v));
        el.dispatchEvent(new Event('input', { bubbles: true }));
        el.dispatchEvent(new Event('change', { bubbles: true }));
      }, gen);
      await page.waitForLoadState('networkidle', { timeout: 5000 }).catch(() => {});
      await page.waitForTimeout(350);
      await page.screenshot({ path: resolve(FRAMES_DIR, `evo_gen_${String(gen).padStart(2, '0')}.png`) });
    }
  }

  // Activate Stage the Focus by clicking Symbol 3 in the Vocabulary Legend
  await page.getByRole('button', { name: /Symbol 3/i }).first().click();
  await page.waitForTimeout(450);
  await page.evaluate(() => window.scrollTo(0, 390));
  await page.waitForTimeout(250);
  await page.screenshot({ path: resolve(OUT_DIR, `language_lab_focus_${theme}.png`) });

  // Conversation Replay (expanded referential + Game 2 7x7 Gridworld)
  await openSection(page, 'replay', 500);
  await page.screenshot({ path: resolve(OUT_DIR, `replay_${theme}.png`) });

  await page.getByRole('tab', { name: /M4 TarMAC/i }).click();
  await page.waitForLoadState('networkidle', { timeout: 5000 }).catch(() => {});
  await page.waitForTimeout(500);
  await page.screenshot({ path: resolve(OUT_DIR, `replay_gridworld_${theme}.png`) });

  // Method Arena (Leaderboard + Side-by-side comparison + Ablations)
  await openSection(page, 'arena', 500);
  await page.screenshot({ path: resolve(OUT_DIR, `arena_${theme}.png`) });

  // Population Lab (Cross-Play Matrix + UMAP Dialect Map)
  await openSection(page, 'populations', 500);
  await page.screenshot({ path: resolve(OUT_DIR, `populations_${theme}.png`) });

  // Playground (Mid-game after choosing a candidate so comparison & probabilities show)
  await openSection(page, 'playground', 550);
  const pickHint = page.getByText(/Click or swipe/i).first();
  if (await pickHint.isVisible()) {
    await pickHint.click();
    await page.waitForTimeout(500);
  }
  await page.screenshot({ path: resolve(OUT_DIR, `playground_${theme}.png`) });

  // Reward Lens
  await openSection(page, 'rewards', 500);
  await page.screenshot({ path: resolve(OUT_DIR, `rewards_${theme}.png`) });

  // Notebook
  await openSection(page, 'notebook', 400);
  await page.screenshot({ path: resolve(OUT_DIR, `notebook_${theme}.png`) });

  // About / Method
  await openSection(page, 'about', 450);
  await page.screenshot({ path: resolve(OUT_DIR, `about_${theme}.png`) });

  await ctx.close();
}

// 2. Mobile 390x844 captures (Light & Dark across key screens)
for (const [sec, theme, fname] of [
  ['overview', 'light', 'mobile_overview_light.png'],
  ['overview', 'dark', 'mobile_overview_dark.png'],
  ['language-lab', 'dark', 'mobile_language_lab_dark.png'],
  ['playground', 'light', 'mobile_playground_light.png'],
]) {
  const ctx = await browser.newContext({
    viewport: { width: 390, height: 844 },
    colorScheme: theme,
    reducedMotion: 'reduce',
  });
  const page = await ctx.newPage();
  await attachOfflineRoute(page);
  await page.addInitScript((t) => window.localStorage.setItem('lexicon-theme-v1', t), theme);
  await openSection(page, sec, 500);
  await page.screenshot({ path: resolve(OUT_DIR, fname) });
  await ctx.close();
}

await browser.close();
console.log('SCREENSHOT CAPTURE COMPLETE.');
