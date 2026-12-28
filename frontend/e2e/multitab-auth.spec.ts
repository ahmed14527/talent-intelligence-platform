import { test, expect } from '@playwright/test';

/**
 * Real Chromium Multi-Tab Authentication E2E Verification (F-07 / Playwright).
 *
 * Tests against the live Nginx + 2 Backend Replicas + PostgreSQL 16 + Redis 7 staging stack:
 *  1. Two browser tabs sharing the same authenticated session
 *  2. Simultaneous expired-token 401 requests across both tabs -> single-flight Web Locks refresh (exactly 1 /auth/refresh)
 *  3. Real PostgreSQL refresh token rotation (no token-family revocation triggered!)
 *  4. Logout propagation across tabs via BroadcastChannel
 *  5. Live cross-tab account/session switching via BroadcastChannel
 *  6. Refresh failure & recovery with zero infinite refresh loops
 */

test.describe('Multi-Tab Real Chromium Authentication Coordination', () => {
  test('single-flight Web Locks refresh, token rotation, logout propagation, account switch, and failure recovery across 2 tabs', async ({
    browser,
    baseURL,
  }) => {
    const context = await browser.newContext();
    const apiBase = `${baseURL}/api/v1`;
    const suffix = `${Date.now()}_${Math.floor(Math.random() * 10000)}`;
    const emailA = `pw_user_a_${suffix}@staging.example`;
    const emailB = `pw_user_b_${suffix}@staging.example`;
    const password = 'PlaywrightPassword!2026';

    // Register Account A and Account B via staging API
    const regA = await context.request.post(`${apiBase}/auth/register`, {
      data: { email: emailA, password, full_name: 'Playwright User A', organization_name: `PW Org A ${suffix}` },
    });
    expect(regA.status()).toBe(201);
    const pairA = await regA.json();

    const regB = await context.request.post(`${apiBase}/auth/register`, {
      data: { email: emailB, password, full_name: 'Playwright User B', organization_name: `PW Org B ${suffix}` },
    });
    expect(regB.status()).toBe(201);

    // Open Tab 1 and authenticate as Account A (Layout header renders user.email + organization_name)
    const tab1 = await context.newPage();
    await tab1.goto('/login');
    await tab1.evaluate(
      ({ access, refresh }) => {
        localStorage.setItem('tip_access_token', access);
        localStorage.setItem('tip_refresh_token', refresh);
      },
      { access: pairA.access_token, refresh: pairA.refresh_token }
    );
    await tab1.goto('/');
    await expect(tab1.getByText(emailA)).toBeVisible({ timeout: 15_000 });

    // Open Tab 2 sharing the same browser context & session
    const tab2 = await context.newPage();
    await tab2.goto('/');
    await expect(tab2.getByText(emailA)).toBeVisible({ timeout: 15_000 });

    // --- TEST 1, 2 & 3: Simultaneous expired-token 401 across Tab 1 + Tab 2 ---
    let refreshCallCount = 0;
    const refreshStatuses: number[] = [];
    const authTrace: string[] = [];
    context.on('response', (resp) => {
      if (resp.url().includes('/api/v1/auth/')) {
        authTrace.push(`${resp.status()} ${resp.url()}`);
      }
      if (resp.url().endsWith('/api/v1/auth/refresh')) {
        refreshCallCount += 1;
        refreshStatuses.push(resp.status());
      }
    });

    const initialRefresh = await tab1.evaluate(() => localStorage.getItem('tip_refresh_token'));
    // Corrupt ONLY the access token in shared localStorage to simulate simultaneous expiry across both tabs
    await tab1.evaluate(() => localStorage.setItem('tip_access_token', 'expired.invalid.jwt'));

    // Trigger simultaneous protected API calls on both tabs at the same instant
    await Promise.all([tab1.goto('/candidates'), tab2.goto('/candidates')]);

    // Both tabs must recover cleanly and stay authenticated as Account A
    await expect(tab1.getByText(emailA), `authTrace=${JSON.stringify(authTrace)} url=${tab1.url()}`).toBeVisible({ timeout: 15_000 });
    await expect(tab2.getByText(emailA), `authTrace=${JSON.stringify(authTrace)} url=${tab2.url()}`).toBeVisible({ timeout: 15_000 });

    const rotatedRefresh = await tab1.evaluate(() => localStorage.getItem('tip_refresh_token'));
    const tab2Refresh = await tab2.evaluate(() => localStorage.getItem('tip_refresh_token'));

    // Web Locks single-flight must issue EXACTLY ONE /auth/refresh request across both tabs
    expect(refreshCallCount).toBe(1);
    expect(refreshStatuses).toEqual([200]);
    expect(rotatedRefresh).toBeTruthy();
    expect(rotatedRefresh).not.toBe(initialRefresh);
    expect(tab2Refresh).toBe(rotatedRefresh);

    // Verify rotated access token works against PostgreSQL-backed /auth/me (no token-family revocation!)
    const verifyMe = await context.request.get(`${apiBase}/auth/me`, {
      headers: { Authorization: `Bearer ${await tab1.evaluate(() => localStorage.getItem('tip_access_token'))}` },
    });
    expect(verifyMe.status()).toBe(200);

    // --- TEST 4: Live Cross-Tab Account Switch (Account A -> Account B) via BroadcastChannel ---
    // Tab 2 stays open on /candidates as Account A while Tab 1 logs in as Account B
    await tab1.goto('/login');
    await tab1.locator('input[type="email"]').fill(emailB);
    await tab1.locator('input[type="password"]').fill(password);
    await tab1.locator('button[type="submit"]').click();
    await expect(tab1.getByText(emailB)).toBeVisible({ timeout: 15_000 });

    // Tab 2 must automatically update to Account B via BroadcastChannel('switched') without reload!
    await expect(tab2.getByText(emailB)).toBeVisible({ timeout: 15_000 });

    // --- TEST 5: Logout Propagation Across Tabs via BroadcastChannel ---
    await tab1.getByRole('button', { name: /sign out/i }).click();
    await expect(tab1.locator('button[type="submit"]')).toBeVisible({ timeout: 10_000 });
    await expect(tab2.locator('button[type="submit"]')).toBeVisible({ timeout: 10_000 });
    expect(await tab2.evaluate(() => localStorage.getItem('tip_access_token'))).toBeNull();
    expect(await tab2.evaluate(() => localStorage.getItem('tip_refresh_token'))).toBeNull();

    // --- TEST 6: Refresh Failure & Recovery With Zero Infinite Refresh Loops ---
    // Sign back in first, then corrupt both tokens and trigger protected route
    await tab1.locator('input[type="email"]').fill(emailB);
    await tab1.locator('input[type="password"]').fill(password);
    await tab1.locator('button[type="submit"]').click();
    await expect(tab1.getByText(emailB)).toBeVisible({ timeout: 15_000 });

    const beforeFailRefreshCount = refreshCallCount;
    await tab1.evaluate(() => {
      localStorage.setItem('tip_access_token', 'expired.invalid.jwt');
      localStorage.setItem('tip_refresh_token', 'revoked-invalid-refresh-token-1234567890');
    });
    await tab1.goto('/jobs');

    // Must land cleanly on Sign In screen with AT MOST 1-2 failed refresh attempts (zero infinite loop!)
    await expect(tab1.locator('button[type="submit"]')).toBeVisible({ timeout: 10_000 });
    await tab1.waitForTimeout(1000);
    const failDelta = refreshCallCount - beforeFailRefreshCount;
    expect(failDelta).toBeGreaterThanOrEqual(1);
    expect(failDelta).toBeLessThanOrEqual(2);
    expect(await tab1.evaluate(() => localStorage.getItem('tip_refresh_token'))).toBeNull();

    // Recovery: re-login cleanly as Account B
    await tab1.locator('input[type="email"]').fill(emailB);
    await tab1.locator('input[type="password"]').fill(password);
    await tab1.locator('button[type="submit"]').click();
    await expect(tab1.getByText(emailB)).toBeVisible({ timeout: 15_000 });

    await context.close();
  });
});
