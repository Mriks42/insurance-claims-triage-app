/**
 * Screenshots of the queue and the claim workspace for each role (docs/screenshots).
 * Needs a running, seeded stack. Run: WEB_URL=http://localhost:5173 npx playwright test screenshots
 */
import { type APIRequestContext, expect, type Page, test } from "@playwright/test";

const OUT = "../../docs/screenshots";

async function signIn(page: Page, role: string) {
  await page.goto("/login");
  await page.getByRole("button", { name: "Try the demo" }).click();
  await page.getByTestId(`demo-${role}`).click();
  await expect(page.getByTestId("claims-table")).toBeVisible();
  await expect(page.getByTestId("claim-row").first()).toBeVisible();
}

/** The highest-ranked claim in this role's queue whose brief is already written. */
async function claimWithBrief(request: APIRequestContext, role: string): Promise<number> {
  const token = (await (await request.post("/api/v1/auth/demo", { data: { role } })).json()).access_token;
  const headers = { Authorization: `Bearer ${token}` };
  const queue = await (await request.get("/api/v1/claims?page_size=40", { headers })).json();
  for (const row of queue.rows) {
    const brief = await (await request.get(`/api/v1/claims/${row.id}/brief`, { headers })).json();
    if (brief.status === "ready") return row.id;
  }
  return queue.rows[0].id;
}

test("adjuster: queue, workspace, citation, decision", async ({ page, request }) => {
  await signIn(page, "adjuster");
  await page.screenshot({ path: `${OUT}/01-queue-adjuster.png` });

  const id = await claimWithBrief(request, "adjuster");
  await page.goto(`/claims/${id}`);
  await expect(page.getByTestId("claim-number")).toBeVisible();
  await expect(page.getByTestId("brief-text")).toBeVisible({ timeout: 30_000 });
  await expect(page.getByTestId("similar-claims")).toBeVisible();
  await page.screenshot({ path: `${OUT}/02-workspace-adjuster.png`, fullPage: true });

  await page.getByTestId("citation").first().click();
  await expect(page.getByTestId("passage-sheet")).toBeVisible();
  await page.waitForTimeout(400);
  await page.screenshot({ path: `${OUT}/03-citation-passage.png` });
  await page.keyboard.press("Escape");

  await page.getByRole("button", { name: "Refer to SIU" }).click();
  await page.waitForTimeout(300);
  await page.screenshot({ path: `${OUT}/04-refer-dialog.png` });
  await page.keyboard.press("Escape");
});

test("investigator: SIU queue and workspace", async ({ page, request }) => {
  await signIn(page, "investigator");
  await page.screenshot({ path: `${OUT}/05-queue-investigator.png` });
  const id = await claimWithBrief(request, "investigator");
  await page.goto(`/claims/${id}`);
  await expect(page.getByTestId("claim-number")).toBeVisible();
  await page.getByRole("button", { name: "Deny as fraud" }).click();
  await page.waitForTimeout(300);
  await page.screenshot({ path: `${OUT}/06-deny-dialog-investigator.png` });
});

test("supervisor: open claims and a decided claim", async ({ page }) => {
  await signIn(page, "supervisor");
  await page.screenshot({ path: `${OUT}/07-queue-supervisor.png` });
  await page.getByRole("tab", { name: "Decided" }).click();
  // the table keeps the previous rows while the next view loads; wait for decided claims
  await expect(page.getByTestId("claim-row").first().getByTestId("status-badge")).toHaveText(/Approved|Denied|Closed/);
  await page.getByTestId("claim-row").first().click();
  await expect(page.getByTestId("decision")).toBeVisible();
  await expect(page.getByTestId("similar-claims")).toBeVisible();
  await expect(page.getByTestId("brief-text")).toBeVisible({ timeout: 60_000 });
  await page.screenshot({ path: `${OUT}/08-decided-claim-supervisor.png`, fullPage: true });
});

test("login page", async ({ page }) => {
  await page.goto("/login");
  await page.screenshot({ path: `${OUT}/00-login.png` });
  await page.getByRole("button", { name: "Try the demo" }).click();
  await page.waitForTimeout(300);
  await page.screenshot({ path: `${OUT}/00-login-demo-roles.png` });
});

test("adjuster: file a claim (form filled, not submitted)", async ({ page }) => {
  await signIn(page, "adjuster");
  await page.getByRole("link", { name: "File a claim" }).click();
  await page.getByText("Demo policies:").getByRole("button").first().click();
  await expect(page.getByTestId("policy-summary")).toBeVisible();
  await page.locator('input[type="date"]').fill("2026-12-08");
  await page.getByLabel("City").fill("Denver");
  await page.getByLabel("State").fill("CO");
  await page.getByLabel("At fault").selectOption("other_driver");
  await page.getByLabel("Amount claimed (optional)").fill("8400");
  for (const group of ["Police report filed", "Independent witness", "Injuries reported"]) {
    await page.getByRole("group", { name: group }).getByText("No").click();
  }
  await page.getByLabel("Description").fill("Rear-ended at a red light. The other driver left before I could get their plate.");
  await expect(page.getByRole("button", { name: "File claim" })).toBeEnabled();
  await page.screenshot({ path: `${OUT}/09-file-claim.png`, fullPage: true });
});

test("supervisor: team overview, model page, audit log", async ({ page }) => {
  await signIn(page, "supervisor");
  await page.getByRole("link", { name: "Team overview" }).click();
  await expect(page.getByTestId("recent-decisions")).toBeVisible();
  await page.screenshot({ path: `${OUT}/10-team-overview.png`, fullPage: true });

  await page.getByRole("link", { name: "Model" }).click();
  await expect(page.getByTestId("fairness-table")).toBeVisible();
  await page.screenshot({ path: `${OUT}/11-model-page.png`, fullPage: true });

  await page.getByRole("link", { name: "Audit log" }).click();
  await expect(page.getByTestId("audit-table").locator("tbody tr").first()).toBeVisible();
  await page.screenshot({ path: `${OUT}/12-audit-log.png` });
});
