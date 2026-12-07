import { defineConfig } from "@playwright/test";
import { API_PORT, WEB_PORT } from "./e2e/env";

export default defineConfig({
  testDir: "./e2e",
  outputDir: "./test-results",
  globalTeardown: "./e2e/teardown.ts",
  // one review worker serves every upload and a held review would block unrelated tests
  workers: 1,
  fullyParallel: false,
  retries: 0,
  timeout: 60_000,
  expect: { timeout: 10_000 },
  reporter: [["list"], ["html", { open: "never", outputFolder: "playwright-report" }]],
  use: {
    baseURL: `http://127.0.0.1:${WEB_PORT}`,
    channel: "chrome",
    trace: "retain-on-failure",
  },
  webServer: {
    // a separate dist dir keeps the normal .next build untouched, rewrites are fixed at build time
    command: `pnpm exec next build && pnpm exec next start --hostname 127.0.0.1 --port ${WEB_PORT}`,
    url: `http://127.0.0.1:${WEB_PORT}`,
    reuseExistingServer: false,
    timeout: 300_000,
    env: {
      NEXT_DIST_DIR: ".next-e2e",
      API_ORIGIN: `http://127.0.0.1:${API_PORT}`,
      NEXT_TELEMETRY_DISABLED: "1",
    },
  },
});
