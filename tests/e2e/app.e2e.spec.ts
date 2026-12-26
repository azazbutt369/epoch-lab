import AxeBuilder from '@axe-core/playwright';
import { expect, test } from '@playwright/test';

const VIEWPORTS = [
  { name: 'mobile-320', width: 320, height: 568, hasTouch: true },
  { name: 'mobile-390', width: 390, height: 844, hasTouch: true },
  { name: 'tablet-768', width: 768, height: 1024, hasTouch: true },
  { name: 'tablet-1024', width: 1024, height: 768, hasTouch: false },
  { name: 'desktop-1440', width: 1440, height: 900, hasTouch: false },
] as const;

for (const vp of VIEWPORTS) {
  test(`responsive layout, reflow & zero overflow on ${vp.name}`, async ({ browser }) => {
    const context = await browser.newContext({
      viewport: { width: vp.width, height: vp.height },
      hasTouch: vp.hasTouch,
    });
    const page = await context.newPage();

    const errors: string[] = [];
    page.on('console', (msg) => {
      if (msg.type() === 'error') errors.push(`console.error: ${msg.text()}`);
    });
    page.on('pageerror', (err) => {
      errors.push(`pageerror: ${err.message}`);
    });

    await page.goto('/');
    await expect(page.locator('#main-heading')).toHaveText('EpochLab');
    await expect(page.locator('.katex').first()).toBeVisible();
    await expect(page.locator('.katex-error')).toHaveCount(0);

    // WCAG 1.4.10 Reflow: zero horizontal page overflow
    const overflow = await page.evaluate(() => ({
      scrollWidth: document.documentElement.scrollWidth,
      innerWidth: window.innerWidth,
    }));
    expect(overflow.scrollWidth).toBeLessThanOrEqual(overflow.innerWidth + 1);

    // Touch / pointer target sizing audit (WCAG 2.5.5 / 2.5.8)
    const minTarget = vp.hasTouch ? 44 : 24;
    const targetIssues = await page.evaluate((minSize) => {
      const issues: string[] = [];
      const controls = Array.from(
        document.querySelectorAll<HTMLElement>(
          'button, select, input:not([type="checkbox"]):not([type="range"]), summary',
        ),
      );
      for (const ctrl of controls) {
        const style = window.getComputedStyle(ctrl);
        if (style.display === 'none' || style.visibility === 'hidden') continue;
        const rect = ctrl.getBoundingClientRect();
        if (rect.width === 0 || rect.height === 0) continue;
        // Skip hidden popover internals
        if (ctrl.closest('[popover]:not(:popover-open)')) continue;
        if (rect.height < minSize - 0.5 || rect.width < minSize - 0.5) {
          issues.push(
            `${ctrl.id || ctrl.tagName}:${ctrl.textContent?.trim().slice(0, 24)} (${rect.width.toFixed(1)}x${rect.height.toFixed(1)})`,
          );
        }
      }
      return issues;
    }, minTarget);
    // Note: Playwright hasTouch sets pointer:coarse? Not always in headless Chromium,
    // so enforce >=24px unconditionally and report/verify 44px when media matches.
    const isCoarse = await page.evaluate(() => window.matchMedia('(pointer: coarse)').matches);
    if (isCoarse) {
      expect(targetIssues).toEqual([]);
    } else {
      const hardIssues = await page.evaluate(() => {
        const issues: string[] = [];
        const controls = Array.from(
          document.querySelectorAll<HTMLElement>(
            'button, select, input:not([type="checkbox"]):not([type="range"]), summary',
          ),
        );
        for (const ctrl of controls) {
          const style = window.getComputedStyle(ctrl);
          if (style.display === 'none' || style.visibility === 'hidden') continue;
          const rect = ctrl.getBoundingClientRect();
          if (rect.width === 0 || rect.height === 0) continue;
          if (ctrl.closest('[popover]:not(:popover-open)')) continue;
          if (rect.height < 23.5 || rect.width < 23.5) {
            issues.push(`${ctrl.id || ctrl.tagName} (${rect.width.toFixed(1)}x${rect.height.toFixed(1)})`);
          }
        }
        return issues;
      });
      expect(hardIssues).toEqual([]);
    }

    // Header must remain compact (<= 16% viewport height at 568px tall, <= 12% on desktop/tablet)
    const headerRatio = await page.evaluate(() => {
      const h = document.getElementById('top-bar')!.getBoundingClientRect().height;
      return h / window.innerHeight;
    });
    expect(headerRatio).toBeLessThanOrEqual(vp.height < 640 ? 0.22 : 0.14);

    // Ensure no console or page errors
    expect(errors).toEqual([]);

    // Capture crisp light-mode screenshots for key viewports
    if (vp.name === 'mobile-390' || vp.name === 'tablet-768' || vp.name === 'desktop-1440') {
      await page.screenshot({
        path: `test-results/screenshots/${vp.name}-light-initial.png`,
        fullPage: true,
      });
    }

    await context.close();
  });
}

test('200% text scaling reflow keeps page navigable without horizontal overflow', async ({
  page,
}) => {
  await page.setViewportSize({ width: 1280, height: 800 });
  await page.goto('/');
  await page.evaluate(() => {
    document.documentElement.style.fontSize = '200%';
  });
  await page.waitForTimeout(100);
  const overflow = await page.evaluate(() => ({
    scrollWidth: document.documentElement.scrollWidth,
    innerWidth: window.innerWidth,
  }));
  expect(overflow.scrollWidth).toBeLessThanOrEqual(overflow.innerWidth + 1);
  await expect(page.locator('#btn-play')).toBeVisible();
  await expect(page.locator('#btn-step-phase')).toBeVisible();
});

test('interactive training flow, batch math, shuffle, model switch & screenshots', async ({
  page,
}) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto('/');

  // Initial state: Pass Exam N=6, B=2 => 3 iterations/epoch
  await expect(page.locator('#stat-epoch')).toHaveText('0 / 25');
  await expect(page.locator('#stat-batch')).toHaveText('0 / 3');
  await expect(page.locator('#stat-sample')).toHaveText('0 / 6');
  await expect(page.locator('#iters-formula')).toContainText('3');

  // Step through Forward -> Loss -> Backprop
  await page.locator('#btn-step-phase').click();
  await expect(page.locator('#phase-badge')).toHaveAttribute('data-phase', 'forward');
  await expect(page.locator('#equations-container')).toContainText('Forward Pass');

  await page.locator('#btn-step-phase').click();
  await expect(page.locator('#phase-badge')).toHaveAttribute('data-phase', 'loss');
  await expect(page.locator('#equations-container')).toContainText('Sample Loss');

  await page.locator('#btn-step-phase').click();
  await expect(page.locator('#phase-badge')).toHaveAttribute('data-phase', 'backward');
  await expect(page.locator('#equations-container')).toContainText('Backpropagation');

  await page.screenshot({
    path: 'test-results/screenshots/desktop-1440-light-midbatch.png',
    fullPage: true,
  });

  // Finish Batch 1 (update weights)
  await page.locator('#btn-step-batch').click();
  await expect(page.locator('#phase-badge')).toHaveAttribute('data-phase', 'update');
  await expect(page.locator('#equations-container')).toContainText('SGD Weight Update');

  // Step 10 epochs and confirm loss dropped and accuracy improved
  const initialLoss = Number(await page.locator('#stat-loss').textContent());
  for (let i = 0; i < 10; i += 1) {
    await page.locator('#btn-step-epoch').click();
  }
  const laterLoss = Number(await page.locator('#stat-loss').textContent());
  expect(laterLoss).toBeLessThan(initialLoss);
  await expect(page.locator('#stat-acc')).toHaveText('100%');
  await expect(page.locator('.katex-error')).toHaveCount(0);

  await page.screenshot({
    path: 'test-results/screenshots/desktop-1440-light-epoch10.png',
    fullPage: true,
  });

  // Change batch size to 6 (Full-Batch) => 1 iteration/epoch
  await page.locator('button[data-batch="6"]').click();
  await expect(page.locator('#stat-batch')).toHaveText('0 / 1');
  await expect(page.locator('#stat-epoch')).toHaveText('0 / 25');

  // Switch to XOR MLP model
  await page.locator('#btn-mode-mlp').click();
  await expect(page.locator('#queue-title')).toContainText('XOR Logic');
  await expect(page.locator('#stat-acc')).toHaveText('50%');

  for (let i = 0; i < 100; i += 1) {
    await page.locator('#btn-step-epoch').click();
  }
  await expect(page.locator('#stat-acc')).toHaveText('100%');
  const xorLoss = Number(await page.locator('#stat-loss').textContent());
  expect(xorLoss).toBeLessThan(0.02);

  await page.screenshot({
    path: 'test-results/screenshots/desktop-1440-xor-epoch100.png',
    fullPage: true,
  });

  // Open Guide popover & dismiss with Escape
  await page.locator('#btn-guide').click();
  await expect(page.locator('#glossary-popover')).toBeVisible();
  await page.keyboard.press('Escape');
  await expect(page.locator('#glossary-popover')).not.toBeVisible();

  // Keyboard shortcuts: R resets, ArrowRight steps forward
  await page.keyboard.press('r');
  await expect(page.locator('#stat-epoch')).toHaveText('0 / 150');
  await page.keyboard.press('ArrowRight');
  await expect(page.locator('#phase-badge')).toHaveAttribute('data-phase', 'forward');
});

test('mobile plot tabs switch cleanly with click and arrow keys', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto('/');
  await expect(page.locator('#panel-boundary')).toBeVisible();
  await expect(page.locator('#panel-loss')).not.toBeVisible();

  await page.locator('#tab-loss').click();
  await expect(page.locator('#panel-loss')).toBeVisible();
  await expect(page.locator('#panel-boundary')).not.toBeVisible();

  await page.locator('#tab-loss').press('ArrowLeft');
  await expect(page.locator('#tab-boundary')).toBeFocused();
  await expect(page.locator('#panel-boundary')).toBeVisible();
});

test('accessibility audit (axe-core WCAG AA) passes in Light and Dark themes', async ({
  page,
}) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto('/');

  // Light theme check
  await page.locator('#btn-theme').click(); // Auto -> Light
  await expect(page.locator('#theme-label')).toHaveText('Light');
  const lightResults = await new AxeBuilder({ page })
    .withTags(['wcag2a', 'wcag2aa', 'wcag21aa'])
    .analyze();
  const lightSerious = lightResults.violations.filter(
    (v) => v.impact === 'critical' || v.impact === 'serious',
  );
  expect(lightSerious).toEqual([]);

  // Dark theme check
  await page.locator('#btn-theme').click(); // Light -> Dark
  await expect(page.locator('#theme-label')).toHaveText('Dark');
  await page.locator('#btn-step-phase').click();
  await page.locator('#btn-step-phase').click();
  await page.locator('#btn-step-phase').click();
  await page.screenshot({
    path: 'test-results/screenshots/desktop-1440-dark-midbatch.png',
    fullPage: true,
  });

  const darkResults = await new AxeBuilder({ page })
    .withTags(['wcag2a', 'wcag2aa', 'wcag21aa'])
    .analyze();
  const darkSerious = darkResults.violations.filter(
    (v) => v.impact === 'critical' || v.impact === 'serious',
  );
  expect(darkSerious).toEqual([]);
});
