import { Badge } from "@/components/ui/badge";
import { STATUS_LABEL } from "@/lib/format";

const TIER = {
  high: { tone: "red", label: "High" },
  medium: { tone: "amber", label: "Medium" },
  low: { tone: "green", label: "Low" },
} as const;

export function TierBadge({ tier }: { tier: string | null | undefined }) {
  if (!tier || !(tier in TIER)) return <Badge tone="outline">Not scored</Badge>;
  const t = TIER[tier as keyof typeof TIER];
  return (
    <Badge tone={t.tone} data-testid="tier-badge">
      <span className="size-1.5 rounded-full bg-current" aria-hidden />
      {t.label}
    </Badge>
  );
}

const STATUS_TONE: Record<string, "neutral" | "blue" | "violet" | "amber" | "green" | "red" | "outline"> = {
  new: "outline",
  scored: "neutral",
  in_review: "blue",
  referred_to_siu: "violet",
  pending_info: "amber",
  approved: "green",
  denied_fraud: "red",
  closed_insufficient_info: "neutral",
};

export function StatusBadge({ status }: { status: string }) {
  return (
    <Badge tone={STATUS_TONE[status] ?? "neutral"} data-testid="status-badge">
      {STATUS_LABEL[status] ?? status}
    </Badge>
  );
}
