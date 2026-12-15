import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { ChevronLeft, ChevronRight, Search } from "lucide-react";
import { useState } from "react";
import { Link } from "react-router";
import { ErrorState } from "@/components/states";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Input, Select } from "@/components/ui/input";
import { api } from "@/lib/api";
import { formatDateTime, STATUS_LABEL } from "@/lib/format";
import type { AuditPage as AuditPageData, AuditRow } from "@/lib/types";

const ACTION_LABEL: Record<string, string> = {
  "auth.signed_in": "Signed in",
  "claim.filed": "Claim filed",
  "claim.viewed": "Claim viewed",
  "score.created": "Risk scored",
  "case.assigned": "Assigned",
  "case.status_changed": "Status changed",
  "decision.created": "Decision recorded",
  "note.added": "Note added",
  "brief.generated": "Brief written",
  "brief.requested": "Brief requested",
  "task.created": "Task created",
  "attachment.added": "Attachment added",
};
const label = (a: string) => ACTION_LABEL[a] ?? a.replace(/[._]/g, " ");

function detailText(r: AuditRow): string {
  const d = r.details as Record<string, unknown>;
  switch (r.action) {
    case "case.status_changed":
      return `${STATUS_LABEL[String(d.from)] ?? d.from} → ${STATUS_LABEL[String(d.to)] ?? d.to}`;
    case "decision.created":
      return `${STATUS_LABEL[String(d.outcome)] ?? d.outcome}${d.reason ? `: ${d.reason}` : ""}`;
    case "score.created":
      return d.tier ? `${String(d.tier)[0].toUpperCase()}${String(d.tier).slice(1)}, higher than ${d.percentile}% of claims` : "";
    case "brief.generated":
      return `${d.citations ?? 0} citations · ${d.generated_by ?? ""}`;
    case "auth.signed_in":
      return d.method === "demo" ? "Demo sign-in" : "Password";
    default: {
      const parts = Object.entries(d)
        .filter(([, v]) => v !== null && typeof v !== "object")
        .map(([k, v]) => `${k.replace(/_/g, " ")}: ${v}`);
      return parts.join(" · ");
    }
  }
}

export function AuditPage() {
  const [claim, setClaim] = useState("");
  const [search, setSearch] = useState("");
  const [action, setAction] = useState("");
  const [hideViews, setHideViews] = useState(false);
  const [page, setPage] = useState(1);
  const q = useQuery({
    queryKey: ["audit", search, action, hideViews, page],
    queryFn: () =>
      api.get<AuditPageData>("/audit", {
        claim_number: search || undefined,
        action: action || undefined,
        include_views: hideViews ? "false" : undefined,
        page,
        page_size: 50,
      }),
    placeholderData: keepPreviousData,
  });
  const data = q.data;
  const pages = data ? Math.max(1, Math.ceil(data.total / data.page_size)) : 1;

  return (
    <div className="mx-auto max-w-[1400px] space-y-4 px-6 py-6">
      <div>
        <h1 className="text-xl font-semibold">Audit log</h1>
        <p className="text-zinc-500">Every sign-in, view, assignment, status change, decision and brief, newest first. Entries can't be edited or deleted.</p>
      </div>
      <div className="flex flex-wrap items-center gap-2">
        <form
          className="relative"
          onSubmit={(e) => {
            e.preventDefault();
            setSearch(claim.trim());
            setPage(1);
          }}
        >
          <Search className="pointer-events-none absolute left-2.5 top-2.5 size-4 text-zinc-400" aria-hidden />
          <Input className="w-64 pl-8" placeholder="Claim number" value={claim} onChange={(e) => setClaim(e.target.value)} aria-label="Filter by claim number" />
        </form>
        <Select
          value={action}
          onChange={(e) => {
            setAction(e.target.value);
            setPage(1);
          }}
          aria-label="Filter by action"
        >
          <option value="">Any action</option>
          {data?.actions.map((a) => (
            <option key={a} value={a}>
              {label(a)}
            </option>
          ))}
        </Select>
        <label className="flex h-9 items-center gap-2 rounded-md border border-zinc-200 bg-white px-3 text-sm">
          <input
            type="checkbox"
            checked={hideViews}
            onChange={(e) => {
              setHideViews(e.target.checked);
              setPage(1);
            }}
          />
          Hide views
        </label>
      </div>

      {q.isError ? (
        <ErrorState message={(q.error as Error).message} onRetry={() => q.refetch()} />
      ) : (
        <Card className="overflow-hidden">
          <table className="w-full table-fixed text-left text-sm" data-testid="audit-table">
            <thead className="border-b border-zinc-200 bg-zinc-50 text-xs text-zinc-500">
              <tr>
                <th className="w-36 px-3 py-2.5 font-medium">When</th>
                <th className="w-40 px-3 py-2.5 font-medium">Who</th>
                <th className="w-52 px-3 py-2.5 font-medium">Action</th>
                <th className="w-40 px-3 py-2.5 font-medium">Claim</th>
                <th className="px-3 py-2.5 font-medium">Details</th>
              </tr>
            </thead>
            <tbody>
              {data?.rows.map((r) => (
                <tr key={r.id} className="border-b border-zinc-100 last:border-0">
                  <td className="whitespace-nowrap px-3 py-2 tabular-nums text-zinc-600">{formatDateTime(r.at)}</td>
                  <td className="whitespace-nowrap px-3 py-2">{r.actor_type === "system" ? <span className="text-zinc-500">System</span> : r.actor}</td>
                  <td className="whitespace-nowrap px-3 py-2">
                    {label(r.action)}
                    {r.simulated && (
                      <Badge tone="outline" className="ml-1.5">
                        Simulated
                      </Badge>
                    )}
                  </td>
                  <td className="whitespace-nowrap px-3 py-2">
                    {r.claim_id ? (
                      <Link to={`/claims/${r.claim_id}`} className="text-zinc-900 hover:underline">
                        {r.claim_number}
                      </Link>
                    ) : (
                      <span className="text-zinc-400">—</span>
                    )}
                  </td>
                  <td className="truncate px-3 py-2 text-zinc-600" title={detailText(r)}>
                    {detailText(r)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          {data && (
            <div className="flex items-center justify-between border-t border-zinc-200 px-3 py-2 text-sm text-zinc-500">
              <span>
                {data.total.toLocaleString()} entr{data.total === 1 ? "y" : "ies"}
              </span>
              <span className="flex items-center gap-1">
                <Button variant="ghost" size="sm" disabled={page <= 1} onClick={() => setPage(page - 1)} aria-label="Previous page">
                  <ChevronLeft />
                </Button>
                Page {page} of {pages.toLocaleString()}
                <Button variant="ghost" size="sm" disabled={page >= pages} onClick={() => setPage(page + 1)} aria-label="Next page">
                  <ChevronRight />
                </Button>
              </span>
            </div>
          )}
        </Card>
      )}
    </div>
  );
}
