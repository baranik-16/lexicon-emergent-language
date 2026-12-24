// Smoke QA: visits every screen in light + dark at 3 viewports against the live API.
// Assumes the API is on 127.0.0.1:8000 and `vite preview` on 127.0.0.1:4173 (see scripts/qa_smoke.ps1).
import { chromium } from '@playwright/test';

const BASE = process.env.LEXICON_WEB_URL ?? 'http://127.0.0.1:4173';
const SECTIONS = [
  'overview',
  'language-lab',
  'replay',
  'arena',
  'populations',
  'playground',
  'rewards',
  'notebook',
  'about',
];
const VIEWPORTS = [
  { name: 'mobile', width: 360, height: 780 },
  { name: 'tablet', width: 768, height: 1024 },
  { name: 'desktop', width: 1280, height: 860 },
];

const failures = [];
const browser = await chromium.launch();
for (const vp of VIEWPORTS) {
  for (const theme of ['light', 'dark']) {
    const ctx = await browser.newContext({
      viewport: { width: vp.width, height: vp.height },
      colorScheme: theme,
      reducedMotion: 'reduce',
    });
    const page = await ctx.newPage();
    // Abort external hosts (e.g. Google Fonts) during offline sandbox QA so loads finish in <100ms
    await page.route('**/*', (route) => {
      const u = route.request().url();
      if (u.startsWith(BASE) || u.startsWith('about:') || u.startsWith('data:')) {
        return route.continue();
      }
      return route.abort();
    });
    const errors = [];
    page.on('console', (m) => {
      if (m.type() === 'error' && !m.text().includes('ERR_FAILED')) errors.push(m.text());
    });
    page.on('pageerror', (e) => errors.push(String(e)));

    for (const sec of [...SECTIONS, 'design']) {
      const url = sec === 'design' ? `${BASE}/design` : `${BASE}/#${sec}`;
      const tag = `${vp.name}/${theme}/${sec}`;
      try {
        // Fresh document per route so hash-only navigations cannot short-circuit.
        await page.goto('about:blank');
        await page.goto(url, { waitUntil: 'load', timeout: 15000 });
        await page.waitForLoadState('networkidle', { timeout: 8000 }).catch(() => {});
        await page.waitForTimeout(300);
      } catch (err) {
        failures.push(`${tag}: navigation failed (${String(err).slice(0, 120)})`);
        continue;
      }
      console.log(`  ok ${tag}`);
      const docTheme = await page.evaluate(() => document.documentElement.dataset.theme);
      const overflow = await page.evaluate(
        () => document.documentElement.scrollWidth - document.documentElement.clientWidth,
      );
      const bodyText = (await page.locator('main').innerText({ timeout: 5000 })).trim();
      if (docTheme !== theme) failures.push(`${tag}: theme attr ${docTheme}`);
      if (overflow > 2) failures.push(`${tag}: horizontal overflow ${overflow}px`);
      if (bodyText.length < 40) failures.push(`${tag}: main nearly empty`);
      if (/Could not|Unable to load/.test(bodyText)) failures.push(`${tag}: error state shown`);
    }
    if (errors.length) failures.push(`${vp.name}/${theme}: console errors -> ${errors.slice(0, 4).join(' | ')}`);
    await ctx.close();
  }
}
await browser.close();

if (failures.length) {
  console.log(`QA FAILED (${failures.length})`);
  for (const f of failures) console.log(' - ' + f);
  process.exit(1);
}
console.log(`QA PASSED: ${SECTIONS.length + 1} routes x 2 themes x ${VIEWPORTS.length} viewports`);
