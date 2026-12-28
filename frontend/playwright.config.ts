import { defineConfig } from '@playwright/test';

export default defineConfig({
  testDir: './e2e',
  timeout: 45_000,
  retries: 0,
  workers: 1,
  use: {
    baseURL: process.env.STAGING_BASE_URL || 'http://127.0.0.1:18080',
    channel: 'chrome',
    headless: true,
  },
});
