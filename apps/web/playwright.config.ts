import { defineConfig, devices } from "@playwright/test";

// Runs against a running stack: `docker compose up` (web on :8080) or `npm run dev` (:5173).
export default defineConfig({
  testDir: "./e2e",
  // one at a time: the tests share the demo database, and the smoke test changes it
  workers: 1,
  timeout: 60_000,
  expect: { timeout: 10_000 },
  reporter: [["list"], ["html", { open: "never" }]],
  use: {
    baseURL: process.env.WEB_URL ?? "http://localhost:5173",
    viewport: { width: 1440, height: 900 },
    trace: "retain-on-failure",
  },
  projects: [{ name: "chromium", use: { ...devices["Desktop Chrome"], viewport: { width: 1440, height: 900 } } }],
});
