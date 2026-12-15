import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen } from "@testing-library/react";
import { vi } from "vitest";
import { ModelPage } from "./ModelPage";

const tier = (t: string, share: number, rate: number, lift: number, ofAll: number) => ({ tier: t, claims: 1, share, fraud: 1, fraud_rate: rate, lift, share_of_all_fraud: ofAll });
const ci = (v: number) => ({ value: v, ci_low: v - 0.05, ci_high: v + 0.05 });

vi.mock("@/lib/api", () => ({
  api: {
    get: vi.fn(async () => ({
      model_version: "v1",
      model: "XGBoost",
      trained_on: "dev",
      created_at: "2026-12-10T00:00:00Z",
      features: ["a", "b"],
      reference_claims: 10,
      test_period: {
        rows: 2304,
        fraud: 138,
        base_rate: 0.0599,
        pr_auc: ci(0.191),
        roc_auc: ci(0.81),
        baseline_pr_auc: ci(0.145),
        top_5pct: { k: 116, frauds_caught: 22, precision: 0.19, recall: 0.16 },
        top_20pct: { k: 461, frauds_caught: 72, precision: 0.156, recall: 0.52 },
        tiers: [tier("high", 0.025, 0.246, 4.1, 0.101), tier("medium", 0.126, 0.159, 2.65, 0.333), tier("low", 0.849, 0.04, 0.67, 0.565)],
      },
      cross_validation: { mean_pr_auc: 0.203 },
      random_split: { pr_auc_mean: 0.236, pr_auc_sd: 0.031 },
      fairness: { siu_referral: { age_band: { min_max_ratio: 0.573, passes_80_rule: false }, sex: { min_max_ratio: 0.874, passes_80_rule: true } } },
      test_evaluations: 4,
    })),
  },
}));

describe("ModelPage", () => {
  it("states results in plain words and shows fairness failures", async () => {
    render(
      <QueryClientProvider client={new QueryClient()}>
        <ModelPage />
      </QueryClientProvider>,
    );
    expect(await screen.findByTestId("stat-high-fraud")).toHaveTextContent("1 in 4");
    expect(screen.getByTestId("stat-high-fraud")).toHaveTextContent("1 in 17 across all claims");
    expect(screen.getByText("About 3 in 4 High-tier claims were not fraud. That is why it only ranks claims.")).toBeInTheDocument();
    const fairness = screen.getByTestId("fairness-table");
    expect(fairness).toHaveTextContent("57%");
    expect(fairness).toHaveTextContent("fails");
    // jargon only inside the collapsed technical section
    expect(screen.getByTestId("technical-details")).toHaveTextContent("PR-AUC");
  });
});
