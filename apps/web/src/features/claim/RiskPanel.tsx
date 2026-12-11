import { TierBadge } from "@/components/badges";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { percentileText } from "@/lib/format";
import type { ClaimDetail } from "@/lib/types";

export function RiskPanel({ risk }: { risk: ClaimDetail["risk"] }) {
  return (
    <Card data-testid="risk-panel">
      <CardHeader>
        <CardTitle>Risk</CardTitle>
        {risk && <TierBadge tier={risk.tier} />}
      </CardHeader>
      <CardContent className="space-y-3">
        {!risk ? (
          <p className="text-zinc-500">This claim is still being scored.</p>
        ) : (
          <>
            <p className="text-base font-semibold text-zinc-900" data-testid="percentile">
              {percentileText(risk.percentile)}
            </p>
            <div>
              <p className="mb-1.5 text-xs font-medium uppercase tracking-wide text-zinc-500">Why it ranks here</p>
              {risk.reasons.length === 0 ? (
                <p className="text-zinc-500">No single factor stands out.</p>
              ) : (
                <ol className="space-y-1.5" data-testid="reasons">
                  {risk.reasons.map((r, i) => (
                    <li key={r} className="flex gap-2">
                      <span className="mt-0.5 flex size-4 shrink-0 items-center justify-center rounded-full bg-zinc-100 text-[10px] font-semibold text-zinc-600">
                        {i + 1}
                      </span>
                      <span>{r}</span>
                    </li>
                  ))}
                </ol>
              )}
            </div>
            <p className="text-xs text-zinc-500">The tier ranks claims for attention. It is not a finding of fraud; a person decides every claim.</p>
          </>
        )}
      </CardContent>
    </Card>
  );
}
