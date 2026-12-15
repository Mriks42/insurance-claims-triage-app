import { Card } from "@/components/ui/card";

export function Stat({ label, value, hint, testId }: { label: string; value: string; hint?: string; testId?: string }) {
  return (
    <Card className="px-4 py-3" data-testid={testId}>
      <p className="text-xs text-zinc-500">{label}</p>
      <p className="mt-0.5 text-2xl font-semibold tabular-nums text-zinc-900">{value}</p>
      {hint && <p className="mt-0.5 text-xs text-zinc-500">{hint}</p>}
    </Card>
  );
}

/** One series, so one colour; every bar carries its value, so nothing depends on colour alone. */
export function BarList({ items, unit = "" }: { items: { label: string; value: number }[]; unit?: string }) {
  const max = Math.max(1, ...items.map((i) => i.value));
  return (
    <ul className="space-y-2.5">
      {items.map((i) => (
        <li key={i.label} className="grid grid-cols-[7rem_1fr_3.5rem] items-center gap-3" title={`${i.label}: ${i.value.toLocaleString()}${unit}`}>
          <span className="text-zinc-600">{i.label}</span>
          <span className="h-2.5 rounded-sm bg-zinc-100">
            <span className="block h-full rounded-r-[4px] bg-accent" style={{ width: `${(i.value / max) * 100}%` }} />
          </span>
          <span className="text-right tabular-nums text-zinc-900">
            {i.value.toLocaleString()}
            {unit}
          </span>
        </li>
      ))}
    </ul>
  );
}
