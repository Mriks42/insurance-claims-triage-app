import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router";
import { StatusBadge, TierBadge } from "@/components/badges";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/misc";
import { api } from "@/lib/api";
import type { FactsPanel as Panel } from "@/lib/types";

export function FactsPanel({ claimId, onOpenPassage }: { claimId: number; onOpenPassage: (chunkId: number) => void }) {
  const q = useQuery({ queryKey: ["facts", claimId], queryFn: () => api.get<Panel>(`/claims/${claimId}/facts`) });
  return (
    <Card data-testid="facts-panel">
      <CardHeader>
        <CardTitle>Investigation facts</CardTitle>
        <span className="text-xs text-zinc-500">From the claim file, no AI</span>
      </CardHeader>
      <CardContent className="space-y-4">
        {q.isLoading && <Skeleton className="h-24" />}
        {q.data && (
          <>
            <ul className="space-y-2">
              {q.data.facts.map((f) => (
                <li key={f.key}>
                  <p className="text-zinc-900">{f.text}</p>
                  <p className="text-xs text-zinc-500">Source: {f.source}</p>
                </li>
              ))}
            </ul>
            <div>
              <p className="mb-1.5 text-xs font-medium uppercase tracking-wide text-zinc-500">Guideline red flags</p>
              {q.data.red_flags.length === 0 ? (
                <p className="text-zinc-500">None of the guideline red flags apply.</p>
              ) : (
                <ul className="space-y-2" data-testid="red-flags">
                  {q.data.red_flags.map((r) => (
                    <li key={r.id} className="rounded-md border border-zinc-200 px-3 py-2">
                      <p className="font-medium text-zinc-900">{r.title}</p>
                      <p className="text-xs text-zinc-500">
                        {r.base_rate !== null && <>Applies to {Math.round(r.base_rate * 100)}% of decided claims · </>}
                        {r.guideline ? (
                          <button className="text-left text-accent hover:underline" onClick={() => onOpenPassage(r.guideline!.chunk_id)}>
                            {r.guideline.doc_title}, {r.guideline.section}
                          </button>
                        ) : (
                          "Guideline rule"
                        )}
                      </p>
                    </li>
                  ))}
                </ul>
              )}
            </div>
            <div>
              <p className="mb-1.5 text-xs font-medium uppercase tracking-wide text-zinc-500">Most similar decided claims</p>
              {q.data.similar_claims.length === 0 ? (
                <p className="text-zinc-500">No decided claims to compare with yet.</p>
              ) : (
                <ul className="divide-y divide-zinc-100 rounded-md border border-zinc-200" data-testid="similar-claims">
                  {q.data.similar_claims.map((s) => (
                    <li key={s.claim_id} className="flex items-center justify-between gap-2 px-3 py-2">
                      <Link to={`/claims/${s.claim_id}`} className="shrink-0 font-medium whitespace-nowrap text-zinc-900 hover:underline">
                        {s.claim_number}
                      </Link>
                      <span className="flex flex-wrap items-center justify-end gap-1.5">
                        <TierBadge tier={s.tier} />
                        <StatusBadge status={s.outcome} />
                        {s.simulated && <Badge tone="outline">Simulated</Badge>}
                      </span>
                    </li>
                  ))}
                </ul>
              )}
              <p className="mt-1.5 text-xs text-zinc-500">Nearest on the model's inputs among claims already decided in this system.</p>
            </div>
          </>
        )}
      </CardContent>
    </Card>
  );
}
