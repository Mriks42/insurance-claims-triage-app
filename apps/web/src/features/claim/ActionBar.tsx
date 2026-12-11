import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { CheckCircle2, ChevronDown, FileQuestion, Play, ShieldAlert, UserPlus, XCircle } from "lucide-react";
import { useState } from "react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Input, Label, Textarea } from "@/components/ui/input";
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuLabel, DropdownMenuTrigger } from "@/components/ui/misc";
import { api } from "@/lib/api";
import { useAuth } from "@/lib/auth";
import type { ClaimDetail, User } from "@/lib/types";

type Outcome = "approved" | "denied_fraud" | "closed_insufficient_info";
const OUTCOME_COPY: Record<Outcome, { button: string; title: string; verb: string; destructive: boolean }> = {
  approved: { button: "Approve", title: "Approve claim", verb: "approve", destructive: false },
  denied_fraud: { button: "Deny as fraud", title: "Deny claim as fraud", verb: "deny as fraud", destructive: true },
  closed_insufficient_info: { button: "Close: insufficient info", title: "Close for insufficient information", verb: "close", destructive: false },
};

function useClaimAction(claim: ClaimDetail) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({ path, body }: { path: string; body: Record<string, unknown> }) =>
      api.post<ClaimDetail>(`/claims/${claim.id}/${path}`, { ...body, version: claim.case.version }),
    onSuccess: (updated) => {
      qc.setQueryData(["claim", claim.id], updated);
      qc.invalidateQueries({ queryKey: ["claims"] });
      qc.invalidateQueries({ queryKey: ["activity", claim.id] });
    },
  });
}

export function ActionBar({ claim }: { claim: ClaimDetail }) {
  const { user } = useAuth();
  const allowed = new Set(claim.allowed_actions);
  const action = useClaimAction(claim);
  const [decision, setDecision] = useState<Outcome | null>(null);
  const [textDialog, setTextDialog] = useState<"refer" | "request_info" | null>(null);
  const members = useQuery({
    queryKey: ["members"],
    queryFn: () => api.get<User[]>("/team/members"),
    enabled: user?.role === "supervisor" && allowed.has("assign"),
  });

  const run = (path: string, body: Record<string, unknown>, success: string) =>
    action.mutateAsync({ path, body }).then(
      () => toast.success(success),
      (e: Error) => {
        toast.error(e.message);
        throw e;
      },
    );

  if (!user) return null;
  const siuLane = claim.case.status === "referred_to_siu" || (claim.case.status === "pending_info" && claim.case.previous_status === "referred_to_siu");
  const assignable = (members.data ?? []).filter((m) => m.role === (siuLane ? "investigator" : "adjuster"));
  const isMine = claim.case.assignee?.id === user.id;

  return (
    <div className="flex flex-wrap items-center gap-2" data-testid="actions">
      {allowed.has("assign") && user.role !== "supervisor" && !isMine && (
        <Button variant="secondary" onClick={() => run("assign", { assignee_id: user.id }, "Assigned to you")} disabled={action.isPending}>
          <UserPlus /> Assign to me
        </Button>
      )}
      {allowed.has("assign") && user.role === "supervisor" && (
        <DropdownMenu>
          <DropdownMenuTrigger asChild>
            <Button variant="secondary">
              <UserPlus /> {claim.case.assignee ? "Reassign" : "Assign"} <ChevronDown />
            </Button>
          </DropdownMenuTrigger>
          <DropdownMenuContent align="end">
            <DropdownMenuLabel>{siuLane ? "SIU investigators" : "Adjusters"}</DropdownMenuLabel>
            {assignable.map((m) => (
              <DropdownMenuItem key={m.id} onSelect={() => run("assign", { assignee_id: m.id }, `Assigned to ${m.name}`)} disabled={m.id === claim.case.assignee?.id}>
                {m.name}
              </DropdownMenuItem>
            ))}
          </DropdownMenuContent>
        </DropdownMenu>
      )}
      {allowed.has("request_info") && (
        <Button variant="secondary" onClick={() => setTextDialog("request_info")}>
          <FileQuestion /> Request info
        </Button>
      )}
      {allowed.has("resume") && (
        <Button variant="secondary" onClick={() => run("resume", {}, "Back in review")} disabled={action.isPending}>
          <Play /> Information received
        </Button>
      )}
      {allowed.has("refer_to_siu") && (
        <Button variant="secondary" onClick={() => setTextDialog("refer")}>
          <ShieldAlert /> Refer to SIU
        </Button>
      )}
      {allowed.has("close_insufficient_info") && (
        <Button variant="secondary" onClick={() => setDecision("closed_insufficient_info")}>
          <XCircle /> Close: insufficient info
        </Button>
      )}
      {allowed.has("deny_fraud") && (
        <Button variant="destructive" onClick={() => setDecision("denied_fraud")}>
          <ShieldAlert /> Deny as fraud
        </Button>
      )}
      {allowed.has("approve") && (
        <Button onClick={() => setDecision("approved")}>
          <CheckCircle2 /> Approve
        </Button>
      )}

      <ReasonDialog
        open={textDialog === "refer"}
        onOpenChange={(o) => !o && setTextDialog(null)}
        title="Refer to SIU"
        description="The claim moves to the SIU queue for an investigator. Say what you want them to look at."
        submitLabel="Refer to SIU"
        minLength={5}
        onSubmit={(reason) => run("refer-to-siu", { reason }, "Referred to SIU").then(() => setTextDialog(null))}
      />
      <ReasonDialog
        open={textDialog === "request_info"}
        onOpenChange={(o) => !o && setTextDialog(null)}
        title="Request information"
        description="The claim pauses (its clock stops) until the information arrives. A task is created for you."
        submitLabel="Request information"
        minLength={5}
        withDueDays
        onSubmit={(reason, dueDays) => run("request-info", { reason, due_days: dueDays }, "Information requested").then(() => setTextDialog(null))}
      />
      {decision && (
        <DecisionDialog
          claim={claim}
          outcome={decision}
          needsHighRiskConfirm={decision === "approved" && claim.risk?.tier === "high" && user.role === "adjuster"}
          onClose={() => setDecision(null)}
          onSubmit={(reason, confirmHigh) =>
            run("decision", { outcome: decision, reason, confirm_high_risk: confirmHigh }, "Decision recorded").then(() => setDecision(null))
          }
        />
      )}
    </div>
  );
}

function ReasonDialog(props: {
  open: boolean;
  onOpenChange: (o: boolean) => void;
  title: string;
  description: string;
  submitLabel: string;
  minLength: number;
  withDueDays?: boolean;
  onSubmit: (reason: string, dueDays: number) => Promise<unknown>;
}) {
  const [reason, setReason] = useState("");
  const [dueDays, setDueDays] = useState(7);
  const [busy, setBusy] = useState(false);
  const valid = reason.trim().length >= props.minLength;
  return (
    <Dialog open={props.open} onOpenChange={props.onOpenChange}>
      <DialogContent>
        <DialogHeader>
          <DialogTitle>{props.title}</DialogTitle>
          <DialogDescription>{props.description}</DialogDescription>
        </DialogHeader>
        <div className="space-y-3">
          <div className="space-y-1.5">
            <Label htmlFor="reason">Reason</Label>
            <Textarea id="reason" value={reason} onChange={(e) => setReason(e.target.value)} autoFocus />
          </div>
          {props.withDueDays && (
            <div className="space-y-1.5">
              <Label htmlFor="due">Due in (days)</Label>
              <Input id="due" type="number" min={1} max={30} value={dueDays} onChange={(e) => setDueDays(Number(e.target.value))} className="w-24" />
            </div>
          )}
        </div>
        <DialogFooter>
          <Button variant="ghost" onClick={() => props.onOpenChange(false)}>
            Cancel
          </Button>
          <Button
            disabled={!valid || busy}
            onClick={() => {
              setBusy(true);
              props.onSubmit(reason.trim(), dueDays).finally(() => setBusy(false));
            }}
          >
            {props.submitLabel}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}

export function DecisionDialog(props: {
  claim: ClaimDetail;
  outcome: Outcome;
  needsHighRiskConfirm: boolean;
  onClose: () => void;
  onSubmit: (reason: string, confirmHighRisk: boolean) => Promise<unknown>;
}) {
  const copy = OUTCOME_COPY[props.outcome];
  const [step, setStep] = useState<"form" | "confirm">("form");
  const [reason, setReason] = useState("");
  const [highRisk, setHighRisk] = useState(false);
  const [busy, setBusy] = useState(false);
  const valid = reason.trim().length >= 10 && (!props.needsHighRiskConfirm || highRisk);
  return (
    <Dialog open onOpenChange={(o) => !o && props.onClose()}>
      <DialogContent data-testid="decision-dialog">
        {step === "form" ? (
          <>
            <DialogHeader>
              <DialogTitle>{copy.title}</DialogTitle>
              <DialogDescription>
                {props.claim.claim_number} · {props.claim.claimant.name as string}. Your decision and reason are recorded under your name.
              </DialogDescription>
            </DialogHeader>
            <div className="space-y-3">
              <div className="space-y-1.5">
                <Label htmlFor="decision-reason">Reason (at least 10 characters)</Label>
                <Textarea id="decision-reason" value={reason} onChange={(e) => setReason(e.target.value)} autoFocus />
              </div>
              {props.needsHighRiskConfirm && (
                <label className="flex items-start gap-2 rounded-md border border-amber-200 bg-amber-50 p-3 text-amber-900">
                  <input type="checkbox" checked={highRisk} onChange={(e) => setHighRisk(e.target.checked)} className="mt-0.5" />
                  <span>This is a High-tier claim. I've reviewed it and want to approve it without an SIU review.</span>
                </label>
              )}
            </div>
            <DialogFooter>
              <Button variant="ghost" onClick={props.onClose}>
                Cancel
              </Button>
              <Button variant={copy.destructive ? "destructive" : "default"} disabled={!valid} onClick={() => setStep("confirm")}>
                Continue
              </Button>
            </DialogFooter>
          </>
        ) : (
          <>
            <DialogHeader>
              <DialogTitle>Confirm: {copy.verb} {props.claim.claim_number}?</DialogTitle>
              <DialogDescription>This closes the claim and can't be undone from the app.</DialogDescription>
            </DialogHeader>
            <blockquote className="rounded-md border border-zinc-200 bg-zinc-50 p-3 text-zinc-700">{reason.trim()}</blockquote>
            <DialogFooter>
              <Button variant="ghost" onClick={() => setStep("form")}>
                Back
              </Button>
              <Button
                variant={copy.destructive ? "destructive" : "default"}
                disabled={busy}
                onClick={() => {
                  setBusy(true);
                  props.onSubmit(reason.trim(), highRisk).catch(() => setBusy(false));
                }}
                data-testid="confirm-decision"
              >
                {copy.button}
              </Button>
            </DialogFooter>
          </>
        )}
      </DialogContent>
    </Dialog>
  );
}
