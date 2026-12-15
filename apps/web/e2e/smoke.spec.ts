/**
 * End-to-end smoke test, the main path through the app with real role permissions:
 * an adjuster refers the top claim to SIU, an investigator denies it as fraud, and the
 * supervisor sees the decision on the team overview.
 *
 * It changes the demo data the way a real user would (one claim is referred and denied).
 * Needs a running, seeded stack: WEB_URL=http://localhost:8080 npx playwright test smoke
 */
import { type Browser, expect, type Page, test } from "@playwright/test";

async function signedIn(browser: Browser, role: string): Promise<Page> {
  const page = await (await browser.newContext()).newPage();
  await page.goto("/login");
  await page.getByRole("button", { name: "Try the demo" }).click();
  await page.getByTestId(`demo-${role}`).click();
  await expect(page.getByTestId("claim-row").first()).toBeVisible();
  return page;
}

test("refer to SIU, deny as fraud, see it on the team overview", async ({ browser }) => {
  // 1. Adjuster: open the riskiest claim in their queue and refer it to SIU.
  const adjuster = await signedIn(browser, "adjuster");
  await adjuster.getByTestId("claim-row").first().click();
  const claimNumber = (await adjuster.getByTestId("claim-number").textContent())!.trim();
  const claimId = /\/claims\/(\d+)/.exec(adjuster.url())![1];
  await adjuster.getByRole("button", { name: "Refer to SIU" }).click();
  const refer = adjuster.getByRole("dialog");
  await refer.getByRole("textbox").fill("At fault with no police report or witness; please check the damage against the account.");
  await refer.getByRole("button", { name: "Refer to SIU" }).click();
  await expect(adjuster.getByTestId("status-badge").first()).toHaveText("Referred to SIU");

  // 2. SIU investigator: take the claim and deny it as fraud (two-step confirmation).
  const investigator = await signedIn(browser, "investigator");
  await investigator.goto(`/claims/${claimId}`);
  await expect(investigator.getByTestId("claim-number")).toHaveText(claimNumber);
  const assign = investigator.getByRole("button", { name: "Assign to me" });
  if (await assign.isVisible()) {
    await assign.click();
    await expect(investigator.getByTestId("assignee")).toHaveText("Sam Okafor");
  }
  await investigator.getByRole("button", { name: "Deny as fraud" }).click();
  const deny = investigator.getByTestId("decision-dialog");
  await deny.getByRole("textbox").fill("Repair invoice predates the reported accident date.");
  await deny.getByRole("button", { name: "Continue" }).click();
  await deny.getByTestId("confirm-decision").click();
  await expect(investigator.getByTestId("decision")).toContainText("Denied as fraud");

  // 3. Supervisor: the decision is on the team overview, as a real (not simulated) decision.
  const supervisor = await signedIn(browser, "supervisor");
  await supervisor.getByRole("link", { name: "Team overview" }).click();
  const row = supervisor.getByTestId("recent-decisions").locator("li", { hasText: claimNumber });
  await expect(row).toContainText("Denied as fraud");
  await expect(row).toContainText("Sam Okafor");
  await expect(row).not.toContainText("Simulated");
});
