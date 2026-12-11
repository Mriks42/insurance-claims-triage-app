const currency = new Intl.NumberFormat("en-US", { style: "currency", currency: "USD", maximumFractionDigits: 0 });
const dateFmt = new Intl.DateTimeFormat("en-US", { month: "short", day: "numeric", year: "numeric" });
const dateTimeFmt = new Intl.DateTimeFormat("en-US", { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" });

export const formatMoney = (n: number) => currency.format(n);
export const formatDate = (iso: string) => dateFmt.format(new Date(iso));
export const formatDateTime = (iso: string) => dateTimeFmt.format(new Date(iso));

export function formatRelative(iso: string, now = Date.now()): string {
  const days = Math.floor((now - new Date(iso).getTime()) / 86_400_000);
  if (days <= 0) return "today";
  if (days === 1) return "yesterday";
  if (days < 30) return `${days} days ago`;
  const months = Math.round(days / 30);
  return `${months} month${months === 1 ? "" : "s"} ago`;
}

export const STATUS_LABEL: Record<string, string> = {
  new: "New",
  scored: "Scored",
  in_review: "In review",
  referred_to_siu: "Referred to SIU",
  pending_info: "Waiting for info",
  approved: "Approved",
  denied_fraud: "Denied as fraud",
  closed_insufficient_info: "Closed: insufficient info",
};

export const ROLE_LABEL: Record<string, string> = {
  adjuster: "Adjuster",
  investigator: "SIU investigator",
  supervisor: "Supervisor",
};

export const SOURCE_LABEL: Record<string, string> = { web: "Web", phone: "Phone", import: "Import" };

export function percentileText(p: number): string {
  return `Higher risk than ${p}% of claims`;
}
