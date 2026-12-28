import AxeBuilder from '@axe-core/playwright';
import { expect, test, type Page } from '@playwright/test';

/** Core user journeys against a running stack, with automated accessibility checks. */

const PASSWORD = 'PlaywrightPassword!2026';
const unique = () => `${Date.now()}_${Math.floor(Math.random() * 1e5)}`;

async function register(page: Page, email: string): Promise<void> {
  await page.goto('/login');
  await page.getByRole('button', { name: 'Register Org' }).click();
  await page.getByLabel('Full Name').fill('E2E Owner');
  await page.getByLabel('Organization Name').fill(`E2E Org ${unique()}`);
  await page.getByLabel('Work Email').fill(email);
  await page.getByLabel('Password').fill(PASSWORD);
  await page.getByRole('button', { name: 'Create Workspace' }).click();
  await expect(page.getByRole('heading', { name: 'Executive Overview' })).toBeVisible({ timeout: 15_000 });
}

/** Automated rules find only part of WCAG issues; passing is necessary, not proof of conformance. */
async function expectAccessible(page: Page, name: string): Promise<void> {
  const { violations } = await new AxeBuilder({ page })
    .withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa', 'wcag22aa'])
    .analyze();
  expect(
    violations.map((v) => `${v.id}: ${v.nodes.map((n) => n.target.join(' ')).join(' | ')}`),
    `Accessibility violations on ${name}`
  ).toEqual([]);
}

async function addCandidate(page: Page, name: string, skills: string): Promise<void> {
  await page.goto('/candidates');
  await page.getByRole('button', { name: 'Add Candidate' }).click();
  const dialog = page.getByRole('dialog', { name: 'New Candidate Profile' });
  await dialog.getByLabel('Full name').fill(name);
  await dialog.getByLabel('Skills').fill(skills);
  await dialog.getByRole('button', { name: 'Create Candidate' }).click();
  await expect(page.getByRole('link', { name })).toBeVisible();
}

test('recruiting workflow: create, upload, score, rank, recommend, anonymize', async ({ page }) => {
  test.setTimeout(120_000);
  const failures: string[] = [];
  page.on('response', (r) => {
    if (r.status() >= 500) failures.push(`${r.status()} ${r.url()}`);
  });
  page.on('pageerror', (e) => failures.push(e.message));
  await register(page, `flow_${unique()}@e2e.example`);
  await addCandidate(page, 'Ada Strong', 'Python, PyTorch, Docker');
  await addCandidate(page, 'Bob Other', 'Photoshop');

  await page.getByRole('link', { name: 'Ada Strong' }).click();
  await page.setInputFiles('input[type="file"]', {
    name: 'resume.txt',
    mimeType: 'text/plain',
    buffer: Buffer.from('Python and Kubernetes engineer. Master of Science. 6 years of experience.'),
  });
  await expect(page.getByText(/Resume parsed/)).toBeVisible();
  await expectAccessible(page, 'candidate profile');

  await page.goto('/jobs');
  await page.getByRole('button', { name: 'Create Job' }).click();
  const jobDialog = page.getByRole('dialog', { name: 'New Job' });
  await expectAccessible(page, 'new job dialog');
  await jobDialog.getByLabel('Job title').fill('ML Platform Engineer');
  await jobDialog.getByLabel('Required skills').fill('Python, PyTorch');
  await jobDialog.getByRole('button', { name: 'Create Job' }).click();
  await page.getByRole('link', { name: /ML Platform Engineer/ }).click();
  await page.getByRole('link', { name: 'Rank Candidates for This Job' }).click();
  await page.getByRole('button', { name: 'Rank Candidates' }).click();
  await expect(page.getByRole('heading', { name: 'Ada Strong' })).toBeVisible();
  await expect(page.getByRole('heading', { name: 'Bob Other' })).toBeVisible();
  await expectAccessible(page, 'ranking results');

  await page.goto('/matching');
  await page.getByRole('combobox', { name: 'Candidate' }).selectOption({ index: 1 });
  await page.getByRole('combobox', { name: 'Job' }).selectOption({ index: 1 });
  await page.getByRole('button', { name: 'Score Match' }).click();
  await expect(page.getByRole('heading', { name: 'Latest Match' })).toBeVisible();

  await page.goto('/skill-gaps');
  await page.getByRole('combobox', { name: 'Candidate' }).selectOption({ index: 1 });
  await page.getByRole('combobox', { name: 'Job' }).selectOption({ index: 1 });
  await page.getByRole('button', { name: 'Analyze Skill Gaps' }).click();
  await expect(page.getByText('Required skill coverage')).toBeVisible();

  await page.goto('/career-paths');
  await expect(page.getByText(/not a probability of being hired/)).toBeVisible();
  await page.getByRole('combobox', { name: 'Candidate' }).selectOption({ index: 1 });
  await page.getByRole('button', { name: 'Recommend Career Paths' }).click();
  await expect(page.getByText('Current skill alignment').first()).toBeVisible();

  await page.goto('/candidates');
  await page.getByRole('link', { name: 'Ada Strong' }).click();
  await page.getByRole('button', { name: 'Anonymize' }).click();
  await page.keyboard.press('Escape');
  await expect(page.getByRole('dialog')).toBeHidden();
  await expect(page.getByRole('button', { name: 'Anonymize' })).toBeFocused();
  await page.getByRole('button', { name: 'Anonymize' }).click();
  await page.getByRole('dialog').getByRole('button', { name: 'Anonymize' }).click();
  await expect(page.getByText('PII anonymized')).toBeVisible();
  await expect(page.getByText('Ada Strong')).toHaveCount(0);
  expect(failures).toEqual([]);
});

test('every page passes automated accessibility checks in English and Arabic, light and dark', async ({ page }) => {
  test.setTimeout(180_000);
  await page.goto('/login');
  await expectAccessible(page, 'login');
  await register(page, `a11y_${unique()}@e2e.example`);
  await addCandidate(page, 'Ada Strong', 'Python, PyTorch');
  const paths = [
    '/', '/candidates', '/jobs', '/matching', '/ranking', '/skill-gaps', '/career-paths',
    '/ml/monitoring', '/ml/models', '/ml/experiments', '/settings',
  ];
  for (const [locale, theme] of [['en', 'light'], ['ar', 'dark']]) {
    await page.evaluate(
      ([l, th]) => {
        localStorage.setItem('tip_locale', l);
        localStorage.setItem('tip_theme', th);
      },
      [locale, theme]
    );
    for (const path of paths) {
      await page.goto(path);
      await page.waitForLoadState('networkidle');
      await expect(page.locator('h1')).toHaveCount(1);
      await expect(page.locator('html')).toHaveAttribute('dir', locale === 'ar' ? 'rtl' : 'ltr');
      await expectAccessible(page, `${path} (${locale}, ${theme})`);
    }
  }
});

test('invitation: owner invites, colleague joins from the link, viewer access is limited', async ({ browser }) => {
  const owner = await (await browser.newContext()).newPage();
  await register(owner, `inviter_${unique()}@e2e.example`);
  await owner.goto('/settings');
  await owner.getByLabel('Email to invite').fill(`viewer_${unique()}@e2e.example`);
  await owner.getByRole('combobox', { name: 'Role', exact: true }).selectOption('viewer');
  await owner.getByRole('button', { name: 'Send Invitation' }).click();
  const link = (await owner.locator('code').innerText()).trim();

  const viewer = await (await browser.newContext()).newPage();
  await viewer.goto(link);
  await viewer.getByLabel('Full Name').fill('Vera Viewer');
  await viewer.getByLabel('Password').fill(PASSWORD);
  expect(viewer.url()).not.toContain('token');
  await viewer.getByRole('button', { name: 'Create account and join' }).click();
  await expect(viewer.getByRole('heading', { name: 'Executive Overview' })).toBeVisible();
  await viewer.goto('/candidates');
  await expect(viewer.getByRole('heading', { name: 'Candidates' })).toBeVisible();
  await expect(viewer.getByRole('button', { name: 'Add Candidate' })).toHaveCount(0);

  await owner.reload();
  await owner.getByRole('button', { name: 'Remove Vera Viewer' }).click();
  await owner.getByRole('dialog').getByRole('button', { name: 'Remove' }).click();
  await expect(owner.getByText('Vera Viewer')).toHaveCount(0);
  await viewer.goto('/candidates');
  await expect(viewer.getByLabel('Work Email')).toBeVisible();
});

test('mobile: the menu is keyboard operable and nothing overflows', async ({ page }) => {
  await register(page, `mobile_${unique()}@e2e.example`);
  await page.setViewportSize({ width: 320, height: 640 });
  for (const path of ['/', '/candidates', '/settings', '/ml/models']) {
    await page.goto(path);
    await page.waitForLoadState('networkidle');
    const overflow = await page.evaluate(
      () => document.documentElement.scrollWidth - document.documentElement.clientWidth
    );
    expect(overflow, `horizontal overflow on ${path}`).toBeLessThanOrEqual(0);
  }
  await page.getByRole('button', { name: 'Open menu' }).click();
  await expect(page.getByRole('button', { name: 'Close menu' })).toBeFocused();
  await page.keyboard.press('Escape');
  await expect(page.getByRole('button', { name: 'Open menu' })).toBeFocused();
});
