import { useQuery } from "@tanstack/react-query";
import { CheckCircle2, XCircle } from "lucide-react";
import { TierBadge } from "@/components/badges";
import { ErrorState } from "@/components/states";
import { Stat } from "@/components/stats";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/misc";
import { api } from "@/lib/api";
import { formatDate } from "@/lib/format";
import type { ModelInfo } from "@/lib/types";

const pct = (x: number) => `${(x * 100).toFixed(1)}%`;
const oneIn = (rate: number) => `1 in ${Math.round(1 / rate)}`;
const ATTRIBUTE: Record<string, string> = { age_band: "Age band", sex: "Sex", marital_status: "Marital status" };
const OUTCOME: Record<string, string> = { siu_referral: "Sent to SIU (High)", siu_or_manual_review: "Sent to any review (High or Medium)" };

export function ModelPage() {
  const q = useQuery({ queryKey: ["model"], queryFn: () => api.get<ModelInfo & { scorer?: string }>("/model") });
  if (q.isError) return <ErrorState message={(q.error as Error).message} onRetry={() => q.refetch()} />;
  const m = q.data;
  if (!m) {
    return (
      <div className="mx-auto max-w-5xl space-y-4 px-6 py-6">
        <Skeleton className="h-16" />
        <Skeleton className="h-64" />
      </div>
    );
  }
  const t = m.test_period;
  const byTier = Object.fromEntries(t.tiers.map((r) => [r.tier, r]));
  const reviewed = t.tiers.filter((r) => r.tier !== "low");
  const reviewedShare = reviewed.reduce((a, r) => a + r.share, 0);
  const reviewedFraud = reviewed.reduce((a, r) => a + r.share_of_all_fraud, 0);

  return (
    <div className="mx-auto max-w-5xl space-y-4 px-6 py-6">
      <div>
        <h1 className="text-xl font-semibold">The risk model</h1>
        <p className="text-zinc-500">
          Version {m.model_version} · trained {formatDate(m.created_at)} on claims from 1994 to mid-1996 · {m.model}
        </p>
      </div>

      <Card>
        <CardContent className="space-y-2 py-4 leading-relaxed text-zinc-700">
          <p>
            The model ranks each new claim by how much it resembles past confirmed fraud, so the team looks at the riskiest first. It puts claims in a tier (High goes to the
            special investigations unit, Medium to a manual review, Low to the normal process) and lists the three facts that pushed the claim up the most.
          </p>
          <p className="font-medium text-zinc-900">It never decides a claim. A person reviews and signs every decision, and a High tier is not a finding of fraud.</p>
        </CardContent>
      </Card>

      <h2 className="pt-2 text-base font-semibold">How it did on claims it had never seen</h2>
      <p className="-mt-2 text-zinc-500">
        Tested on the {t.rows.toLocaleString()} claims filed after its training period (June 1996 to November 1997); {pct(t.base_rate)} of them were confirmed fraud.
      </p>
      <div className="grid gap-4 md:grid-cols-3">
        <Stat label="High-tier claims that were fraud" value={oneIn(byTier.high.fraud_rate)} hint={`against ${oneIn(t.base_rate)} across all claims (${byTier.high.lift}× as likely)`} testId="stat-high-fraud" />
        <Stat label="Fraud caught by reviewing High and Medium" value={pct(reviewedFraud)} hint={`while reviewing ${pct(reviewedShare)} of claims`} />
        <Stat label="Fraud left in Low" value={pct(byTier.low.share_of_all_fraud)} hint="these claims follow the normal process" />
      </div>

      <Card>
        <CardHeader>
          <CardTitle>By tier, on the test claims</CardTitle>
        </CardHeader>
        <CardContent className="overflow-x-auto">
          <table className="w-full text-sm" data-testid="tier-table">
            <thead className="text-xs text-zinc-500">
              <tr>
                <th className="pb-1.5 text-left font-medium">Tier</th>
                <th className="pb-1.5 text-right font-medium">Claims</th>
                <th className="pb-1.5 text-right font-medium">Share of claims</th>
                <th className="pb-1.5 text-right font-medium">Confirmed fraud</th>
                <th className="pb-1.5 text-right font-medium">Fraud rate</th>
                <th className="pb-1.5 text-right font-medium">Against average</th>
                <th className="pb-1.5 text-right font-medium">Share of all fraud</th>
              </tr>
            </thead>
            <tbody className="tabular-nums">
              {t.tiers.map((r) => (
                <tr key={r.tier} className="border-t border-zinc-100">
                  <td className="py-2">
                    <TierBadge tier={r.tier} />
                  </td>
                  <td className="py-2 text-right">{r.claims.toLocaleString()}</td>
                  <td className="py-2 text-right">{pct(r.share)}</td>
                  <td className="py-2 text-right">{r.fraud}</td>
                  <td className="py-2 text-right">{pct(r.fraud_rate)}</td>
                  <td className="py-2 text-right">{r.lift}×</td>
                  <td className="py-2 text-right">{pct(r.share_of_all_fraud)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="mt-2 text-xs text-zinc-500">
            The tier cut-offs were set before testing, to send about 5% of claims to High and 15% to Medium. In this app they are matched to the claims being triaged, so those shares
            hold on the live queue.
          </p>
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>What it can't do</CardTitle>
        </CardHeader>
        <CardContent>
          <ul className="list-disc space-y-1.5 pl-5 text-zinc-700">
            <li>About {Math.round((1 - byTier.high.fraud_rate) * 4)} in 4 High-tier claims were not fraud. That is why it only ranks claims.</li>
            <li>It misses most fraud: {pct(byTier.low.share_of_all_fraud)} of confirmed fraud landed in Low.</li>
            <li>
              It learned from 1994 to 1996 claims with coarse fields (price bands, age bands). It sees no photos, repair estimates, claim text or links between people, which is where most
              fraud is caught.
            </li>
            <li>Its lead over a much simpler model is not proven on the test claims (see the technical details).</li>
          </ul>
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>Fairness: who gets sent for review</CardTitle>
        </CardHeader>
        <CardContent className="space-y-3">
          <p className="text-zinc-600">
            For each group, the lowest group's referral rate as a share of the highest group's. Under 80% fails the four-fifths rule. Age, sex and marital status are not model inputs,
            so any gap comes through other facts that go with them.
          </p>
          <table className="w-full text-sm" data-testid="fairness-table">
            <thead className="text-xs text-zinc-500">
              <tr>
                <th className="pb-1.5 text-left font-medium">Group</th>
                {Object.keys(m.fairness).map((k) => (
                  <th key={k} className="pb-1.5 text-right font-medium">
                    {OUTCOME[k] ?? k}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="tabular-nums">
              {Object.keys(ATTRIBUTE).map((attr) => (
                <tr key={attr} className="border-t border-zinc-100">
                  <td className="py-2">{ATTRIBUTE[attr]}</td>
                  {Object.keys(m.fairness).map((k) => {
                    const r = m.fairness[k][attr];
                    return (
                      <td key={k} className="py-2 text-right">
                        {r ? (
                          <span className="inline-flex items-center gap-1.5">
                            {Math.round(r.min_max_ratio * 100)}%
                            {r.passes_80_rule ? (
                              <span className="inline-flex items-center gap-1 text-emerald-700">
                                <CheckCircle2 className="size-4" aria-hidden /> passes
                              </span>
                            ) : (
                              <span className="inline-flex items-center gap-1 text-red-700">
                                <XCircle className="size-4" aria-hidden /> fails
                              </span>
                            )}
                          </span>
                        ) : (
                          "—"
                        )}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
          <p className="text-xs text-zinc-500">
            Age was removed as an input on fairness grounds, yet younger and older policyholders are still sent for review at different rates. The model card lists the group rates.
          </p>
        </CardContent>
      </Card>

      <details className="rounded-lg border border-zinc-200 bg-white px-4 py-3 shadow-xs" data-testid="technical-details">
        <summary className="cursor-pointer text-sm font-semibold text-zinc-900">Technical details for reviewers</summary>
        <dl className="mt-3 grid gap-x-6 gap-y-2 text-sm md:grid-cols-2">
          <div>
            <dt className="text-xs text-zinc-500">Test PR-AUC (95% interval)</dt>
            <dd className="tabular-nums">
              {t.pr_auc.value.toFixed(3)} ({t.pr_auc.ci_low.toFixed(3)}–{t.pr_auc.ci_high.toFixed(3)}); guessing scores {t.base_rate.toFixed(3)}
            </dd>
          </div>
          <div>
            <dt className="text-xs text-zinc-500">Logistic baseline, test PR-AUC</dt>
            <dd className="tabular-nums">
              {t.baseline_pr_auc.value.toFixed(3)} ({t.baseline_pr_auc.ci_low.toFixed(3)}–{t.baseline_pr_auc.ci_high.toFixed(3)})
            </dd>
          </div>
          <div>
            <dt className="text-xs text-zinc-500">Test ROC-AUC</dt>
            <dd className="tabular-nums">{t.roc_auc.value.toFixed(3)}</dd>
          </div>
          <div>
            <dt className="text-xs text-zinc-500">Mean PR-AUC across 4 rolling time folds</dt>
            <dd className="tabular-nums">{m.cross_validation.mean_pr_auc.toFixed(3)}</dd>
          </div>
          <div>
            <dt className="text-xs text-zinc-500">Same setup on random splits (would overstate it)</dt>
            <dd className="tabular-nums">
              {m.random_split.pr_auc_mean.toFixed(3)} ± {m.random_split.pr_auc_sd.toFixed(3)}
            </dd>
          </div>
          <div>
            <dt className="text-xs text-zinc-500">Looks at the test period, all logged</dt>
            <dd className="tabular-nums">{m.test_evaluations}</dd>
          </div>
          <div>
            <dt className="text-xs text-zinc-500">Top 5% of scores</dt>
            <dd className="tabular-nums">
              precision {pct(t.top_5pct.precision)}, recall {pct(t.top_5pct.recall)}
            </dd>
          </div>
          <div>
            <dt className="text-xs text-zinc-500">Inputs</dt>
            <dd>{m.features.length} fields from the claim and policy; no age, sex or marital status</dd>
          </div>
        </dl>
        <p className="mt-3 text-xs text-zinc-500">The full model card, leakage audit and test log are in the repository under docs/.</p>
      </details>
    </div>
  );
}
