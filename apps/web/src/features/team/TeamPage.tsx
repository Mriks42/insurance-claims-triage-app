import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router";
import { StatusBadge, TierBadge } from "@/components/badges";
import { ErrorState } from "@/components/states";
import { Badge } from "@/components/ui/badge";
import { BarList, Stat } from "@/components/stats";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/misc";
import { api } from "@/lib/api";
import { formatDate, ROLE_LABEL } from "@/lib/format";
import type { TeamOverview, Tier } from "@/lib/types";

const TIERS: Tier[] = ["high", "medium", "low"];
const TIER_LABEL: Record<Tier, string> = { high: "High", medium: "Medium", low: "Low" };
const pct = (x: number) => `${(x * 100).toFixed(x < 0.1 ? 1 : 0)}%`;

export function TeamPage() {
  const q = useQuery({ queryKey: ["team-overview"], queryFn: () => api.get<TeamOverview>("/team/overview"), refetchInterval: 30_000 });
  if (q.isError) return <ErrorState message={(q.error as Error).message} onRetry={() => q.refetch()} />;
  const o = q.data;
  return (
    <div className="mx-auto max-w-[1400px] space-y-4 px-6 py-6">
      <div>
        <h1 className="text-xl font-semibold">Team overview</h1>
        <p className="text-zinc-500">Open work, ageing and outcomes across the claims team. Outcomes come from people's decisions, never from the model.</p>
      </div>
      {!o ? (
        <div className="grid gap-4 md:grid-cols-5">
          {Array.from({ length: 5 }, (_, i) => (
            <Skeleton key={i} className="h-24" />
          ))}
        </div>
      ) : (
        <>
          <div className="grid gap-4 md:grid-cols-5">
            <Stat label="Open claims" value={o.open_total.toLocaleString()} testId="stat-open" />
            <Stat label="Unassigned" value={o.unassigned.toLocaleString()} hint={`${pct(o.unassigned / Math.max(1, o.open_total))} of open claims`} />
            <Stat label="Past their deadline" value={o.overdue.toLocaleString()} hint={`${pct(o.overdue / Math.max(1, o.open_total))} of open claims`} />
            <Stat label="Referred to SIU" value={pct(o.siu_referral_rate)} hint="of scored claims" />
            <Stat
              label="Median days to a decision"
              value={o.median_days_to_decision.all != null ? String(o.median_days_to_decision.all) : "—"}
              hint={TIERS.filter((t) => o.median_days_to_decision[t] != null)
                .map((t) => `${TIER_LABEL[t]} ${o.median_days_to_decision[t]}`)
                .join(" · ")}
            />
          </div>

          <div className="grid gap-4 lg:grid-cols-3">
            <Card>
              <CardHeader>
                <CardTitle>Open claims by risk tier</CardTitle>
              </CardHeader>
              <CardContent>
                <BarList items={TIERS.map((t) => ({ label: TIER_LABEL[t], value: o.open_by_tier[t] }))} />
              </CardContent>
            </Card>
            <Card>
              <CardHeader>
                <CardTitle>Open claims by time open</CardTitle>
              </CardHeader>
              <CardContent>
                <BarList items={Object.entries(o.ageing).map(([label, value]) => ({ label, value }))} />
              </CardContent>
            </Card>
            <Card>
              <CardHeader>
                <CardTitle>Confirmed fraud by tier</CardTitle>
                <span className="text-xs text-zinc-500">Decided claims</span>
              </CardHeader>
              <CardContent>
                <table className="w-full text-sm">
                  <thead className="text-xs text-zinc-500">
                    <tr>
                      <th className="pb-1.5 text-left font-medium">Tier</th>
                      <th className="pb-1.5 text-right font-medium">Decided</th>
                      <th className="pb-1.5 text-right font-medium">Denied as fraud</th>
                      <th className="pb-1.5 text-right font-medium">Rate</th>
                    </tr>
                  </thead>
                  <tbody className="tabular-nums">
                    {TIERS.map((t) => {
                      const r = o.confirmed_fraud_rate_by_tier[t];
                      return (
                        <tr key={t} className="border-t border-zinc-100">
                          <td className="py-1.5">
                            <TierBadge tier={t} />
                          </td>
                          <td className="py-1.5 text-right">{r.decided.toLocaleString()}</td>
                          <td className="py-1.5 text-right">{r.denied_fraud.toLocaleString()}</td>
                          <td className="py-1.5 text-right">{pct(r.rate)}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
                {o.decisions.simulated > 0 && (
                  <p className="mt-2 text-xs text-zinc-500">
                    {o.decisions.simulated.toLocaleString()} of {o.decisions.total.toLocaleString()} decisions are simulated demo history.
                  </p>
                )}
              </CardContent>
            </Card>
          </div>

          <div className="grid gap-4 lg:grid-cols-12">
            <Card className="lg:col-span-7">
              <CardHeader>
                <CardTitle>Workload</CardTitle>
              </CardHeader>
              <CardContent className="overflow-x-auto">
                <table className="w-full text-sm" data-testid="workload">
                  <thead className="text-xs text-zinc-500">
                    <tr>
                      <th className="pb-1.5 text-left font-medium">Person</th>
                      <th className="pb-1.5 text-right font-medium">Open</th>
                      <th className="pb-1.5 text-right font-medium">In review</th>
                      <th className="pb-1.5 text-right font-medium">With SIU</th>
                      <th className="pb-1.5 text-right font-medium">Waiting for info</th>
                      <th className="pb-1.5 text-right font-medium">Past deadline</th>
                      <th className="pb-1.5 text-right font-medium">Decided, 30 days</th>
                    </tr>
                  </thead>
                  <tbody className="tabular-nums">
                    {o.workload.map((w) => (
                      <tr key={w.user.id} className="border-t border-zinc-100">
                        <td className="py-2">
                          <p className="font-medium text-zinc-900">{w.user.name}</p>
                          <p className="text-xs text-zinc-500">{ROLE_LABEL[w.user.role]}</p>
                        </td>
                        <td className="py-2 text-right">{w.open}</td>
                        <td className="py-2 text-right">{w.in_review}</td>
                        <td className="py-2 text-right">{w.referred_to_siu}</td>
                        <td className="py-2 text-right">{w.pending_info}</td>
                        <td className="py-2 text-right">{w.overdue}</td>
                        <td className="py-2 text-right">{w.decided_last_30_days}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </CardContent>
            </Card>
            <Card className="lg:col-span-5">
              <CardHeader>
                <CardTitle>Recent decisions</CardTitle>
              </CardHeader>
              <CardContent>
                <ul className="divide-y divide-zinc-100" data-testid="recent-decisions">
                  {o.recent_decisions.map((d) => (
                    <li key={`${d.claim_id}-${d.decided_at}`} className="flex items-center justify-between gap-3 py-2">
                      <div className="min-w-0">
                        <Link to={`/claims/${d.claim_id}`} className="font-medium text-zinc-900 hover:underline">
                          {d.claim_number}
                        </Link>
                        <p className="text-xs text-zinc-500">
                          {d.decided_by} · {formatDate(d.decided_at)}
                        </p>
                      </div>
                      <span className="flex flex-wrap items-center justify-end gap-1.5">
                        <TierBadge tier={d.tier} />
                        <StatusBadge status={d.outcome} />
                        {d.simulated && <Badge tone="outline">Simulated</Badge>}
                      </span>
                    </li>
                  ))}
                </ul>
              </CardContent>
            </Card>
          </div>
        </>
      )}
    </div>
  );
}
