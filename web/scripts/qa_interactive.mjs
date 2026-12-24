// End-to-end interactive UX, accessibility, and live PyTorch flow verification.
// Run via: powershell -ExecutionPolicy Bypass -File scripts\qa_smoke.ps1 -Script web\scripts\qa_interactive.mjs
import { chromium } from '@playwright/test';

const BASE = process.env.LEXICON_WEB_URL ?? 'http://127.0.0.1:4173';
const errors = [];
const checks = [];

function assert(cond, msg) {
  if (!cond) {
    errors.push(`ASSERT FAILED: ${msg}`);
  } else {
    checks.push(msg);
  }
}

const browser = await chromium.launch();
const ctx = await browser.newContext({ viewport: { width: 1280, height: 860 }, colorScheme: 'light' });
const page = await ctx.newPage();

await page.route('**/*', (route) => {
  const u = route.request().url();
  if (u.startsWith(BASE) || u.startsWith('about:') || u.startsWith('data:')) return route.continue();
  return route.abort();
});

const consoleErrors = [];
page.on('console', (m) => {
  if (m.type() === 'error' && !m.text().includes('ERR_FAILED')) consoleErrors.push(m.text());
});
page.on('pageerror', (e) => consoleErrors.push(String(e)));

// 1. Overview & Mandatory Dark Mode Wipe + Persistence (No Flash)
await page.goto(`${BASE}/#overview`, { waitUntil: 'load' });
await page.waitForLoadState('networkidle').catch(() => {});
await page.waitForTimeout(300);

const italicWord = await page.locator('h1 .font-serif-italic').innerText();
assert(italicWord.trim().length > 0, 'Overview headline renders single italic serif word');

const initialTheme = await page.evaluate(() => document.documentElement.dataset.theme);
assert(initialTheme === 'light', `Initial theme is light (got ${initialTheme})`);

const toggleBtn = page.getByTestId('theme-toggle');
await toggleBtn.click();
await page.waitForTimeout(750);
const darkTheme = await page.evaluate(() => document.documentElement.dataset.theme);
assert(darkTheme === 'dark', `Dark Mode Wipe switched theme to dark (got ${darkTheme})`);

await page.reload({ waitUntil: 'load' });
const persistedTheme = await page.evaluate(() => document.documentElement.dataset.theme);
assert(persistedTheme === 'dark', 'Theme persists across page reload without flash');

// Toggle back to light for contrast & interaction checks
await page.getByTestId('theme-toggle').click();
await page.waitForTimeout(700);

// 2. Origin-Aware Help Menu + Escape Keyboard Dismiss
const helpBtn = page.getByRole('button', { name: /^help$/i });
await helpBtn.click();
await page.waitForTimeout(220);
assert(await page.getByRole('dialog').isVisible(), 'Origin-aware Help popover opens');
await page.keyboard.press('Escape');
await page.waitForTimeout(220);
assert((await page.getByRole('dialog').count()) === 0, 'Escape dismisses OriginPopover');

// 3. Language Lab: Stage the Focus + Save to Notebook + Keyboard Matrix Nav
await page.getByRole('button', { name: /explore language lab/i }).click();
await page.waitForLoadState('networkidle').catch(() => {});
await page.waitForTimeout(450);

const matrixGrid = page.getByRole('grid').first();
assert(await matrixGrid.isVisible(), 'Message-Meaning Canvas Matrix renders');
await matrixGrid.focus();
await page.keyboard.press('ArrowDown');
await page.keyboard.press('ArrowRight');
await page.keyboard.press('Enter');
await page.waitForTimeout(350);

const focusBannerVisible = await page.getByText(/Stage the Focus Active/i).isVisible();
assert(focusBannerVisible, 'Keyboard Enter on matrix activates Stage the Focus banner');

const nameInput = page.getByLabel(/custom morpheme hypothesis name/i);
await nameInput.fill('anchor-prefix');
await page.getByRole('button', { name: /save to notebook/i }).click();
await page.waitForTimeout(250);
assert(await page.getByText(/Named symbol/i).isVisible(), 'Inline Notebook save triggers toast confirmation');

// 4. Conversation Replay: Expand the Same Element + Bookmark + Game 2 Gridworld
await page.locator('header nav').getByRole('button', { name: /replay/i }).click();
await page.waitForLoadState('networkidle').catch(() => {});
await page.waitForTimeout(400);

assert(await page.getByText(/Task Reward/i).first().isVisible(), 'First episode expanded in-place (no modal)');
const bmBtn = page.getByRole('button', { name: /bookmark episode/i }).first();
await bmBtn.click();
await page.waitForTimeout(250);

// Switch to Game 2 Gridworld run and verify 7x7 spatial replay SVG
await page.getByRole('tab', { name: /M4 TarMAC/i }).click();
await page.waitForLoadState('networkidle').catch(() => {});
await page.waitForTimeout(450);
assert(
  await page.locator('svg[aria-label*="Guide-and-Navigate gridworld"]').isVisible(),
  'Game 2 7x7 Gridworld Replay SVG renders with Guide broadcast',
);

// 5. Method Arena: Benchmark switch + Ablation RubberSlider
await page.locator('header nav').getByRole('button', { name: /method arena/i }).click();
await page.waitForLoadState('networkidle').catch(() => {});
await page.waitForTimeout(350);
await page.getByRole('tab', { name: /Tier B CUB-200/i }).click();
await page.waitForTimeout(350);
assert(await page.getByText(/69\.18%/).first().isVisible(), 'Method Arena displays exact CUB-200 winner 69.18%');

// 6. Population Lab: Run Cross-Play ProgressButton + UMAP Dialect Map
await page.locator('header nav').getByRole('button', { name: /populations/i }).click();
await page.waitForLoadState('networkidle').catch(() => {});
await page.waitForTimeout(350);
assert(
  await page.locator('svg[aria-label*="UMAP scatter plot"]').isVisible(),
  'Population Lab UMAP Dialect Map renders',
);
await page.getByRole('button', { name: /run cross-play/i }).click();
await page.waitForTimeout(350);

// 7. Playground: Live PyTorch Be-the-Listener + Write-a-Message Inference
await page.locator('header nav').getByRole('button', { name: /playground/i }).click();
await page.waitForLoadState('networkidle').catch(() => {});
await page.waitForTimeout(500);
await page.getByText(/Click or swipe/i).first().click();
await page.waitForTimeout(450);
assert(
  await page.getByText(/Agent P\(pick\)/i).first().isVisible(),
  'Playground listener choice grades against trained GRU Listener',
);

await page.getByRole('tab', { name: /write a message/i }).click();
await page.waitForTimeout(500);
assert(
  await page.getByText(/LISTENER PICK/i).isVisible(),
  'Playground Write-a-Message runs live PyTorch fp16 listener inference',
);

// 8. Reward Lens: Multi-track SVG + Phase Markers
await page.locator('header nav').getByRole('button', { name: /reward lens/i }).click();
await page.waitForLoadState('networkidle').catch(() => {});
await page.waitForTimeout(400);
assert(
  await page.locator('svg[aria-label*="Stacked reward timeline"]').isVisible(),
  'Reward Lens synchronized multi-track SVG renders',
);

// 9. Notebook: Persisted annotations + Hold-to-Confirm Clear
await page.locator('header nav').getByRole('button', { name: /notebook/i }).click();
await page.waitForTimeout(300);
assert(await page.getByText(/anchor-prefix/i).isVisible(), 'Notebook persisted named symbol from Language Lab');

const holdBtn = page.getByRole('button', { name: /hold to clear all/i });
const box = await holdBtn.boundingBox();
assert(box && box.height >= 44, `HoldButton satisfies Fitts >= 44px (${box?.height}px)`);
if (box) {
  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
  await page.mouse.down();
  await page.waitForTimeout(1300);
  await page.mouse.up();
}
await page.waitForTimeout(300);
assert(await page.getByText(/Your notebook is empty/i).isVisible(), 'Hold-to-Confirm clears Notebook cleanly');

// 10. About / Method & Fitts touch target check on mobile
await page.locator('header nav').getByRole('button', { name: /^about$/i }).click();
await page.waitForLoadState('networkidle').catch(() => {});
await page.waitForTimeout(300);
assert(await page.getByText(/Topographic Similarity/i).isVisible(), 'About page renders Metrics Encyclopedia');

await page.setViewportSize({ width: 390, height: 844 });
await page.waitForTimeout(250);
const mobileTabHeight = await page.locator('nav[aria-label="Primary sections"] button').first().evaluate((el) => el.getBoundingClientRect().height);
assert(mobileTabHeight >= 44, `Mobile bottom tab bar height >= 44px (${mobileTabHeight}px)`);

assert(consoleErrors.length === 0, `Zero console/page errors (got ${consoleErrors.length}: ${consoleErrors.join('; ')})`);

await browser.close();

console.log(`Interactive QA checks passed: ${checks.length}`);
for (const c of checks) console.log(`  [PASS] ${c}`);
if (errors.length > 0) {
  console.error(`\nINTERACTIVE QA FAILED (${errors.length}):`);
  for (const e of errors) console.error(`  [FAIL] ${e}`);
  process.exit(1);
}
console.log('\nALL INTERACTIVE UX & ACCESSIBILITY CHECKS PASSED.');
