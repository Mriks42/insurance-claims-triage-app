import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ArrowLeft } from "lucide-react";
import { useState, type ReactNode } from "react";
import { Link, useParams } from "react-router";
import { toast } from "sonner";
import { StatusBadge, TierBadge } from "@/components/badges";
import { ErrorState } from "@/components/states";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Dialog, DialogDescription, DialogTitle, SheetContent } from "@/components/ui/dialog";
import { Textarea } from "@/components/ui/input";
import { Skeleton } from "@/components/ui/misc";
import { api } from "@/lib/api";
import { useAuth } from "@/lib/auth";
import { formatDate, formatDateTime, formatMoney, SOURCE_LABEL } from "@/lib/format";
import type { Activity, ClaimDetail, GuidelinePassage } from "@/lib/types";
import { ActionBar } from "./ActionBar";
import { BriefPanel } from "./BriefPanel";
import { FactsPanel } from "./FactsPanel";
import { RiskPanel } from "./RiskPanel";

const FAULT: Record<string, string> = { policy_holder: "Policyholder", third_party: "Other driver", unknown: "Not yet determined" };
const yesNo = (v: boolean | null | undefined) => (v === null || v === undefined ? "Not recorded" : v ? "Yes" : "No");

function Field({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div>
      <dt className="text-xs text-zinc-500">{label}</dt>
      <dd className="text-zinc-900">{children}</dd>
    </div>
  );
}

export function ClaimPage() {
  const { claimId } = useParams();
  const id = Number(claimId);
  const { user } = useAuth();
  const [passageId, setPassageId] = useState<number | null>(null);
  const q = useQuery({
    queryKey: ["claim", id],
    queryFn: () => api.get<ClaimDetail>(`/claims/${id}`),
    // a claim filed a moment ago is scored within seconds: check often until it is
    refetchInterval: (query) => (query.state.data && !query.state.data.risk ? 2000 : 30_000),
  });

  if (q.isError) return <ErrorState message={(q.error as Error).message} onRetry={() => q.refetch()} />;
  if (q.isLoading || !q.data) {
    return (
      <div className="mx-auto max-w-[1400px] space-y-4 px-6 py-6">
        <Skeleton className="h-20" />
        <div className="grid gap-4 lg:grid-cols-12">
          <Skeleton className="h-96 lg:col-span-7" />
          <Skeleton className="h-96 lg:col-span-5" />
        </div>
      </div>
    );
  }
  const c = q.data;
  const p = c.policy as Record<string, string | number | null>;
  const canRegenerate = user?.role === "adjuster" || user?.role === "investigator";

  return (
    <div className="mx-auto max-w-[1400px] px-6 py-5">
      <Link to="/" className="mb-3 inline-flex items-center gap-1 text-zinc-500 hover:text-zinc-900">
        <ArrowLeft className="size-4" aria-hidden /> Claims queue
      </Link>

      <header className="mb-4 rounded-lg border border-zinc-200 bg-white px-5 py-4 shadow-xs">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="space-y-1.5">
            <div className="flex flex-wrap items-center gap-2">
              <h1 className="text-xl font-semibold" data-testid="claim-number">
                {c.claim_number}
              </h1>
              <TierBadge tier={c.risk?.tier} />
              <StatusBadge status={c.case.status} />
              {c.case.overdue && <Badge tone="red">Overdue</Badge>}
            </div>
            <p className="text-zinc-600">
              <span className="font-medium text-zinc-900">{c.claimant.name as string}</span> · Policy {p.policy_number} ·{" "}
              {c.case.assignee ? (
                <>
                  Assigned to <span className="font-medium text-zinc-900" data-testid="assignee">{c.case.assignee.name}</span>
                </>
              ) : (
                <span data-testid="assignee">Unassigned</span>
              )}{" "}
              · Open {c.case.days_open} day{c.case.days_open === 1 ? "" : "s"}
            </p>
          </div>
          <ActionBar claim={c} />
        </div>
        {c.decision && (
          <div className="mt-3 rounded-md border border-zinc-200 bg-zinc-50 px-3 py-2" data-testid="decision">
            <span className="font-medium">
              <StatusBadge status={c.decision.outcome} /> by {c.decision.decided_by.name} on {formatDate(c.decision.decided_at)}
            </span>
            {c.decision.simulated && <Badge tone="outline" className="ml-2">Simulated history</Badge>}
            <p className="mt-1 text-zinc-600">{c.decision.simulated ? c.decision.reason.replace(/^\[Simulated\]\s*/, "") : c.decision.reason}</p>
          </div>
        )}
      </header>

      <div className="grid gap-4 lg:grid-cols-12">
        <div className="space-y-4 lg:col-span-7">
          <Card>
            <CardHeader>
              <CardTitle>Incident</CardTitle>
              <span className="text-xs text-zinc-500">
                Filed {formatDateTime(c.filed_at)} via {SOURCE_LABEL[c.source]}
              </span>
            </CardHeader>
            <CardContent>
              <dl className="grid grid-cols-2 gap-x-6 gap-y-3 md:grid-cols-3">
                <Field label="Accident date">{formatDate(c.accident_date)}</Field>
                <Field label="Location">
                  {c.accident_location} ({c.accident_area.toLowerCase()})
                </Field>
                <Field label="Amount claimed">{formatMoney(c.claim_amount)}</Field>
                <Field label="At fault">
                  {FAULT[c.fault]}
                  {c.fault_provisional && <Badge tone="amber" className="ml-1">Provisional</Badge>}
                </Field>
                <Field label="Police report">{yesNo(c.police_report_filed)}</Field>
                <Field label="Independent witness">{yesNo(c.witness_present)}</Field>
                <Field label="Injuries">{yesNo(c.injuries_reported)}</Field>
                <Field label="Vehicle">
                  {p.vehicle}
                  <span className="block text-xs text-zinc-500">Valued {p.vehicle_price}</span>
                </Field>
                <Field label="Cover">
                  {p.coverage}, {formatMoney(Number(p.deductible))} deductible
                </Field>
              </dl>
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle>What happened</CardTitle>
              {c.seeded && <span className="text-xs text-zinc-500">Demo claim: description generated from the claim's fields</span>}
            </CardHeader>
            <CardContent>
              <p className="leading-relaxed text-zinc-800" data-testid="description">
                {c.description ?? "No description."}
              </p>
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle>Timeline</CardTitle>
            </CardHeader>
            <CardContent>
              <ol className="relative space-y-3 border-l border-zinc-200 pl-4" data-testid="timeline">
                {c.timeline.map((t, i) => (
                  <li key={`${t.at}-${i}`} className="relative">
                    <span className="absolute -left-[21px] top-1.5 size-2.5 rounded-full border-2 border-white bg-zinc-300" aria-hidden />
                    <p className="text-zinc-900">{t.label}</p>
                    <p className="text-xs text-zinc-500">
                      {formatDateTime(t.at)}
                      {t.actor && ` · ${t.actor}`}
                      {t.simulated && " · simulated"}
                    </p>
                  </li>
                ))}
              </ol>
            </CardContent>
          </Card>
          <NotesCard claimId={id} />
        </div>

        <div className="space-y-4 lg:col-span-5">
          <RiskPanel risk={c.risk} />
          <FactsPanel claimId={id} onOpenPassage={setPassageId} />
          <BriefPanel claimId={id} canRegenerate={canRegenerate} onOpenPassage={setPassageId} />
          <ActivityCard claimId={id} />
        </div>
      </div>

      <PassageSheet chunkId={passageId} onClose={() => setPassageId(null)} />
    </div>
  );
}

const useActivity = (claimId: number) =>
  useQuery({ queryKey: ["activity", claimId], queryFn: () => api.get<Activity>(`/claims/${claimId}/activity`) });

function NotesCard({ claimId }: { claimId: number }) {
  const qc = useQueryClient();
  const [body, setBody] = useState("");
  const q = useActivity(claimId);
  const add = useMutation({
    mutationFn: () => api.post(`/claims/${claimId}/notes`, { body }),
    onSuccess: () => {
      setBody("");
      toast.success("Note added");
      qc.invalidateQueries({ queryKey: ["activity", claimId] });
    },
    onError: (e: Error) => toast.error(e.message),
  });
  return (
    <Card>
      <CardHeader>
        <CardTitle>Notes</CardTitle>
      </CardHeader>
      <CardContent className="space-y-3">
        <div className="space-y-2">
          <Textarea placeholder="Add a note for the team" value={body} onChange={(e) => setBody(e.target.value)} aria-label="New note" />
          <div className="flex justify-end">
            <Button size="sm" disabled={!body.trim() || add.isPending} onClick={() => add.mutate()}>
              Add note
            </Button>
          </div>
        </div>
        {q.data?.notes.length === 0 && <p className="text-zinc-500">No notes yet.</p>}
        <ul className="space-y-2">
          {q.data?.notes.map((n) => (
            <li key={n.id} className="rounded-md border border-zinc-200 px-3 py-2">
              <p className="whitespace-pre-wrap text-zinc-800">{n.body}</p>
              <p className="mt-1 text-xs text-zinc-500">
                {n.author} · {formatDateTime(n.created_at)}
              </p>
            </li>
          ))}
        </ul>
      </CardContent>
    </Card>
  );
}

function ActivityCard({ claimId }: { claimId: number }) {
  const q = useActivity(claimId);
  return (
    <Card>
      <CardHeader>
        <CardTitle>Activity log</CardTitle>
        <span className="text-xs text-zinc-500">Every action and view</span>
      </CardHeader>
      <CardContent>
        <ul className="max-h-80 space-y-2 overflow-y-auto" data-testid="activity">
          {q.data?.events.map((e, i) => (
            <li key={`${e.at}-${i}`} className="flex justify-between gap-3">
              <span className="text-zinc-800">
                {e.label}
                {e.actor && <span className="text-zinc-500"> · {e.actor}</span>}
              </span>
              <span className="shrink-0 text-xs text-zinc-500">{formatDateTime(e.at)}</span>
            </li>
          ))}
        </ul>
      </CardContent>
    </Card>
  );
}

function PassageSheet({ chunkId, onClose }: { chunkId: number | null; onClose: () => void }) {
  const q = useQuery({
    queryKey: ["passage", chunkId],
    queryFn: () => api.get<GuidelinePassage>(`/guidelines/chunks/${chunkId}`),
    enabled: chunkId !== null,
  });
  return (
    <Dialog open={chunkId !== null} onOpenChange={(o) => !o && onClose()}>
      <SheetContent data-testid="passage-sheet">
        <DialogTitle className="pr-8 text-base font-semibold">{q.data?.doc_title ?? "Guideline"}</DialogTitle>
        <DialogDescription className="mt-1 text-zinc-500">{q.data?.section.split(" › ").join(" › ")}</DialogDescription>
        <div className="mt-4 leading-relaxed text-zinc-800">{q.isLoading ? <Skeleton className="h-32" /> : q.data?.text}</div>
        <p className="mt-6 text-xs text-zinc-500">From the fraud guideline documents (docs/fraud_guidelines). Guidelines inform people; they don't decide claims.</p>
      </SheetContent>
    </Dialog>
  );
}
