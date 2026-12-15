import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { type ColumnDef, flexRender, getCoreRowModel, type SortingState, useReactTable } from "@tanstack/react-table";
import { ArrowDown, ArrowUp, ChevronLeft, ChevronRight, Search } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { useNavigate, useSearchParams } from "react-router";
import { StatusBadge, TierBadge } from "@/components/badges";
import { EmptyState, ErrorState } from "@/components/states";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input, Select } from "@/components/ui/input";
import { Skeleton } from "@/components/ui/misc";
import { api } from "@/lib/api";
import { useAuth } from "@/lib/auth";
import { formatDate, formatMoney, formatRelative, STATUS_LABEL } from "@/lib/format";
import type { QueuePage as Page, QueueRow, Role } from "@/lib/types";
import { cn } from "@/lib/utils";

const VIEWS: Record<Role, { value: string; label: string }[]> = {
  adjuster: [
    { value: "adjuster", label: "My queue" },
    { value: "all", label: "All claims" },
  ],
  investigator: [
    { value: "siu", label: "SIU queue" },
    { value: "all", label: "All claims" },
  ],
  supervisor: [
    { value: "open", label: "Open claims" },
    { value: "decided", label: "Decided" },
    { value: "all", label: "All claims" },
  ],
};
const TITLES: Record<Role, string> = { adjuster: "Your queue", investigator: "SIU queue", supervisor: "Open claims" };
const SORT_KEYS: Record<string, string> = { risk: "risk", filed_at: "filed_at", claim_amount: "amount", days_open: "days_open" };
const TIERS = ["high", "medium", "low"] as const;

export function useQueueParams() {
  const [params, setParams] = useSearchParams();
  const update = (patch: Record<string, string | string[] | null>) => {
    const next = new URLSearchParams(params);
    for (const [k, v] of Object.entries(patch)) {
      next.delete(k);
      if (Array.isArray(v)) v.forEach((x) => next.append(k, x));
      else if (v) next.set(k, v);
    }
    if (!("page" in patch)) next.delete("page");
    setParams(next, { replace: true });
  };
  return { params, update };
}

export function QueuePage() {
  const { user } = useAuth();
  const navigate = useNavigate();
  const { params, update } = useQueueParams();
  const role = (user?.role ?? "adjuster") as Role;
  const view = params.get("view") ?? VIEWS[role][0].value;
  const tiers = params.getAll("tier");
  const status = params.get("status") ?? "";
  const assigned = params.get("assigned") ?? "any";
  const overdue = params.get("overdue") === "true";
  const sort = params.get("sort") ?? "risk";
  const direction = params.get("direction") ?? "desc";
  const page = Number(params.get("page") ?? 1);
  const [search, setSearch] = useState(params.get("q") ?? "");

  useEffect(() => {
    const t = setTimeout(() => {
      if ((params.get("q") ?? "") !== search) update({ q: search || null });
    }, 300);
    return () => clearTimeout(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [search]);

  const query = useQuery({
    queryKey: ["claims", { view, tiers, status, assigned, overdue, sort, direction, page, q: params.get("q") }],
    queryFn: () =>
      api.get<Page>("/claims", {
        view,
        tier: tiers,
        status: status ? [status] : undefined,
        assigned,
        overdue,
        sort,
        direction,
        page,
        page_size: 25,
        q: params.get("q"),
      }),
    placeholderData: keepPreviousData,
    refetchInterval: 15_000, // new claims appear without a reload
  });

  const columns = useMemo<ColumnDef<QueueRow>[]>(
    () => [
      {
        id: "claim_number",
        header: "Claim",
        cell: ({ row }) => (
          <div className="leading-tight">
            <p className="font-medium text-zinc-900">{row.original.claim_number}</p>
            <p className="text-xs text-zinc-500">{row.original.claimant_name}</p>
          </div>
        ),
      },
      {
        id: "filed_at",
        header: "Filed",
        enableSorting: true,
        cell: ({ row }) => (
          <span title={formatRelative(row.original.filed_at)}>{formatDate(row.original.filed_at)}</span>
        ),
      },
      {
        id: "claim_amount",
        header: "Amount",
        enableSorting: true,
        meta: { align: "right" },
        cell: ({ row }) => <span className="tabular-nums">{formatMoney(row.original.claim_amount)}</span>,
      },
      {
        id: "risk",
        header: "Risk",
        enableSorting: true,
        cell: ({ row }) => (
          <span className="flex items-center gap-2">
            <TierBadge tier={row.original.tier} />
            {row.original.percentile !== null && <span className="text-xs text-zinc-500 tabular-nums">{row.original.percentile}th</span>}
          </span>
        ),
      },
      {
        id: "top_reason",
        header: "Top reasons",
        cell: ({ row }) => {
          const [first, second] = row.original.reasons;
          if (!first) return <span className="text-zinc-400">—</span>;
          return (
            <div className="leading-tight" title={row.original.reasons.join("\n")}>
              <p className="truncate text-zinc-700">{first}</p>
              {second && <p className="truncate text-xs text-zinc-500">{second}</p>}
            </div>
          );
        },
      },
      { id: "status", header: "Status", cell: ({ row }) => <StatusBadge status={row.original.status} /> },
      {
        id: "assignee",
        header: "Assignee",
        cell: ({ row }) => (row.original.assignee ? row.original.assignee.name : <span className="text-zinc-400">Unassigned</span>),
      },
      {
        id: "days_open",
        header: "Days open",
        enableSorting: true,
        meta: { align: "right" },
        cell: ({ row }) => (
          <span className="flex items-center justify-end gap-1.5 tabular-nums">
            {row.original.overdue && <Badge tone="red">Overdue</Badge>}
            {row.original.days_open}
          </span>
        ),
      },
    ],
    [],
  );

  const sorting: SortingState = [{ id: Object.keys(SORT_KEYS).find((k) => SORT_KEYS[k] === sort) ?? "risk", desc: direction === "desc" }];
  const data = query.data;
  const table = useReactTable({
    data: data?.rows ?? [],
    columns,
    state: { sorting },
    manualSorting: true,
    manualPagination: true,
    enableSortingRemoval: false,
    getCoreRowModel: getCoreRowModel(),
    onSortingChange: (updater) => {
      const next = typeof updater === "function" ? updater(sorting) : updater;
      const s = next[0];
      if (s) update({ sort: SORT_KEYS[s.id] ?? "risk", direction: s.desc ? "desc" : "asc" });
    },
  });

  const totalPages = data ? Math.max(1, Math.ceil(data.total / data.page_size)) : 1;
  const viewLabel = VIEWS[role].find((v) => v.value === view)?.label;

  return (
    <div className="mx-auto max-w-[1400px] px-6 py-6">
      <div className="mb-4 flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold">{view === VIEWS[role][0].value ? TITLES[role] : viewLabel}</h1>
          <p className="text-zinc-500">
            {data ? `${data.total.toLocaleString()} claim${data.total === 1 ? "" : "s"}` : "Loading…"}
            {view === "adjuster" && " · unassigned claims and claims assigned to you, riskiest first"}
            {view === "siu" && " · claims referred to SIU, unassigned or yours"}
          </p>
        </div>
        <div className="relative w-72">
          <Search className="pointer-events-none absolute left-2.5 top-2.5 size-4 text-zinc-400" aria-hidden />
          <Input
            placeholder="Search claim, claimant or policy"
            className="pl-8"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            aria-label="Search claims"
          />
        </div>
      </div>

      <div className="mb-3 flex flex-wrap items-center gap-2">
        <div className="flex rounded-md border border-zinc-200 bg-white p-0.5 shadow-xs" role="tablist" aria-label="View">
          {VIEWS[role].map((v) => (
            <button
              key={v.value}
              role="tab"
              aria-selected={view === v.value}
              onClick={() => update({ view: v.value === VIEWS[role][0].value ? null : v.value })}
              className={cn("rounded px-3 py-1.5 text-sm", view === v.value ? "bg-zinc-100 font-medium text-zinc-900" : "text-zinc-600 hover:text-zinc-900")}
            >
              {v.label}
            </button>
          ))}
        </div>
        <span className="mx-1 h-5 w-px bg-zinc-200" aria-hidden />
        {TIERS.map((t) => {
          const on = tiers.includes(t);
          return (
            <button
              key={t}
              onClick={() => update({ tier: on ? tiers.filter((x) => x !== t) : [...tiers, t] })}
              className={cn(
                "rounded-md border px-2.5 py-1.5 text-sm capitalize shadow-xs",
                on ? "border-accent bg-accent-soft text-accent" : "border-zinc-200 bg-white text-zinc-600 hover:text-zinc-900",
              )}
              aria-pressed={on}
            >
              {t}
            </button>
          );
        })}
        <Select value={status} onChange={(e) => update({ status: e.target.value || null })} aria-label="Status">
          <option value="">Any status</option>
          {Object.entries(STATUS_LABEL)
            .filter(([k]) => k !== "new")
            .map(([k, v]) => (
              <option key={k} value={k}>
                {v}
              </option>
            ))}
        </Select>
        <label className="flex items-center gap-1.5 rounded-md border border-zinc-200 bg-white px-2.5 py-1.5 text-sm text-zinc-600 shadow-xs">
          <input type="checkbox" checked={assigned === "me"} onChange={(e) => update({ assigned: e.target.checked ? "me" : null })} />
          Assigned to me
        </label>
        <label className="flex items-center gap-1.5 rounded-md border border-zinc-200 bg-white px-2.5 py-1.5 text-sm text-zinc-600 shadow-xs">
          <input type="checkbox" checked={overdue} onChange={(e) => update({ overdue: e.target.checked ? "true" : null })} />
          Overdue
        </label>
      </div>

      <div className="overflow-hidden rounded-lg border border-zinc-200 bg-white shadow-xs">
        {query.isError ? (
          <ErrorState message={(query.error as Error).message} onRetry={() => query.refetch()} />
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm" data-testid="claims-table">
              <thead className="border-b border-zinc-200 bg-zinc-50 text-xs text-zinc-500">
                {table.getHeaderGroups().map((hg) => (
                  <tr key={hg.id}>
                    {hg.headers.map((h) => {
                      const sortable = h.column.columnDef.enableSorting;
                      const sorted = h.column.getIsSorted();
                      const right = (h.column.columnDef.meta as { align?: string } | undefined)?.align === "right";
                      return (
                        <th key={h.id} className={cn("px-3 py-2.5 font-medium whitespace-nowrap", right && "text-right")}>
                          {sortable ? (
                            <button className={cn("inline-flex items-center gap-1 hover:text-zinc-900", sorted && "text-zinc-900")} onClick={h.column.getToggleSortingHandler()}>
                              {flexRender(h.column.columnDef.header, h.getContext())}
                              {sorted === "asc" && <ArrowUp className="size-3" aria-hidden />}
                              {sorted === "desc" && <ArrowDown className="size-3" aria-hidden />}
                            </button>
                          ) : (
                            flexRender(h.column.columnDef.header, h.getContext())
                          )}
                        </th>
                      );
                    })}
                  </tr>
                ))}
              </thead>
              <tbody className="divide-y divide-zinc-100">
                {query.isLoading &&
                  Array.from({ length: 8 }).map((_, i) => (
                    <tr key={i}>
                      {columns.map((c) => (
                        <td key={c.id} className="px-3 py-3">
                          <Skeleton className="h-4 w-full max-w-28" />
                        </td>
                      ))}
                    </tr>
                  ))}
                {table.getRowModel().rows.map((row) => (
                  <tr
                    key={row.id}
                    onClick={() => navigate(`/claims/${row.original.id}`)}
                    onKeyDown={(e) => e.key === "Enter" && navigate(`/claims/${row.original.id}`)}
                    tabIndex={0}
                    className="cursor-pointer hover:bg-zinc-50 focus:bg-zinc-50 focus:outline-none"
                    data-testid="claim-row"
                  >
                    {row.getVisibleCells().map((cell) => {
                      const right = (cell.column.columnDef.meta as { align?: string } | undefined)?.align === "right";
                      return (
                        <td key={cell.id} className={cn("px-3 py-2.5 whitespace-nowrap", right && "text-right", cell.column.id === "top_reason" && "w-full max-w-0 min-w-56")}>
                          {flexRender(cell.column.columnDef.cell, cell.getContext())}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
            {data && data.rows.length === 0 && (
              <EmptyState title="No claims match" body="Try removing a filter, or switch to another view." />
            )}
          </div>
        )}
        {data && data.total > 0 && (
          <div className="flex items-center justify-between border-t border-zinc-200 px-3 py-2 text-zinc-500">
            <span>
              Showing {(data.page - 1) * data.page_size + 1}–{Math.min(data.page * data.page_size, data.total)} of {data.total.toLocaleString()}
            </span>
            <span className="flex items-center gap-1">
              <Button variant="ghost" size="sm" disabled={page <= 1} onClick={() => update({ page: String(page - 1) })} aria-label="Previous page">
                <ChevronLeft /> Previous
              </Button>
              <span className="px-2 tabular-nums">
                Page {page} of {totalPages}
              </span>
              <Button variant="ghost" size="sm" disabled={page >= totalPages} onClick={() => update({ page: String(page + 1) })} aria-label="Next page">
                Next <ChevronRight />
              </Button>
            </span>
          </div>
        )}
      </div>
    </div>
  );
}
