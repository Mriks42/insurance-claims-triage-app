import { useMutation, useQuery } from "@tanstack/react-query";
import { Search } from "lucide-react";
import { useState, type FormEvent, type ReactNode } from "react";
import { useNavigate } from "react-router";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input, Select, Textarea } from "@/components/ui/input";
import { api, ApiError } from "@/lib/api";
import { formatDate, formatMoney } from "@/lib/format";
import type { FileClaimIn, PolicyLookup } from "@/lib/types";

const today = () => new Date().toISOString().slice(0, 10);

/** The label wraps its control, so screen readers (and tests) find the field by its name. */
function Row({ label, children, hint }: { label: string; children: ReactNode; hint?: string }) {
  return (
    <label className="block space-y-1.5">
      <span className="block text-xs font-medium text-zinc-700">{label}</span>
      {children}
      {hint && <span className="block text-xs text-zinc-500">{hint}</span>}
    </label>
  );
}

function YesNo({ label, value, onChange, name }: { label: string; value: boolean | null; onChange: (v: boolean) => void; name: string }) {
  return (
    <fieldset>
      <legend className="mb-1.5 text-xs font-medium text-zinc-700">{label}</legend>
      <div className="flex gap-2">
        {[true, false].map((v) => (
          <label
            key={String(v)}
            className={`flex h-9 cursor-pointer items-center gap-2 rounded-md border px-3 text-sm ${value === v ? "border-accent bg-accent-soft text-accent" : "border-zinc-300 bg-white"}`}
          >
            <input type="radio" name={name} className="sr-only" checked={value === v} onChange={() => onChange(v)} />
            {v ? "Yes" : "No"}
          </label>
        ))}
      </div>
    </fieldset>
  );
}

export function FileClaimPage() {
  const navigate = useNavigate();
  const [policyInput, setPolicyInput] = useState("");
  const [policyNumber, setPolicyNumber] = useState<string | null>(null);
  const [form, setForm] = useState({
    accident_date: "",
    accident_city: "",
    accident_state: "",
    accident_area: "urban" as FileClaimIn["accident_area"],
    fault: "" as FileClaimIn["fault"] | "",
    police_report_filed: null as boolean | null,
    witness_present: null as boolean | null,
    injuries_reported: null as boolean | null,
    claim_amount: "",
    source: "phone" as FileClaimIn["source"],
    description: "",
  });
  const set = <K extends keyof typeof form>(k: K, v: (typeof form)[K]) => setForm((f) => ({ ...f, [k]: v }));

  const examples = useQuery({ queryKey: ["policy-examples"], queryFn: () => api.get<string[]>("/policies/examples") });
  const policy = useQuery({
    queryKey: ["policy", policyNumber],
    queryFn: () => api.get<PolicyLookup>("/policies/lookup", { policy_number: policyNumber }),
    enabled: policyNumber !== null,
    retry: false,
  });

  const file = useMutation({
    mutationFn: (body: FileClaimIn) => api.post<{ id: number; claim_number: string }>("/claims", body),
    onSuccess: (r) => {
      toast.success(`${r.claim_number} filed. It is being scored now.`);
      navigate(`/claims/${r.id}`);
    },
    onError: (e: Error) => toast.error(e.message),
  });

  const missing = [
    !policy.data && "a policy",
    !form.accident_date && "the accident date",
    !form.accident_city.trim() && "the city",
    form.accident_state.trim().length !== 2 && "the state",
    !form.fault && "who was at fault",
    form.police_report_filed === null && "the police report",
    form.witness_present === null && "the witness",
    form.injuries_reported === null && "injuries",
    form.description.trim().length < 10 && "a description (10 characters or more)",
  ].filter(Boolean) as string[];

  function submit(e: FormEvent) {
    e.preventDefault();
    if (missing.length || !policy.data) return;
    file.mutate({
      policy_number: policy.data.policy_number,
      accident_date: form.accident_date,
      accident_city: form.accident_city.trim(),
      accident_state: form.accident_state.trim().toUpperCase(),
      accident_area: form.accident_area,
      fault: form.fault as FileClaimIn["fault"],
      police_report_filed: form.police_report_filed!,
      witness_present: form.witness_present!,
      injuries_reported: form.injuries_reported!,
      claim_amount: form.claim_amount ? Number(form.claim_amount) : null,
      source: form.source,
      description: form.description.trim(),
    });
  }

  const lookupError = policy.error instanceof ApiError && policy.error.status === 404 ? "No policy with that number." : policy.error?.message;

  return (
    <div className="mx-auto max-w-3xl px-6 py-6">
      <h1 className="text-xl font-semibold">File a claim</h1>
      <p className="mb-5 text-zinc-500">Record a new claim against an existing policy. It is scored and briefed within seconds, then joins the queue.</p>

      <form className="space-y-4" onSubmit={submit}>
        <Card>
          <CardHeader>
            <CardTitle>Policy</CardTitle>
          </CardHeader>
          <CardContent className="space-y-3">
            <div className="flex gap-2">
              <Input
                placeholder="Policy number, e.g. POL-12345678"
                value={policyInput}
                onChange={(e) => setPolicyInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") {
                    e.preventDefault();
                    setPolicyNumber(policyInput.trim().toUpperCase());
                  }
                }}
                aria-label="Policy number"
                className="max-w-xs"
              />
              <Button type="button" variant="secondary" onClick={() => setPolicyNumber(policyInput.trim().toUpperCase())} disabled={!policyInput.trim()}>
                <Search /> Look up
              </Button>
            </div>
            {examples.data && examples.data.length > 0 && (
              <p className="text-xs text-zinc-500">
                Demo policies:{" "}
                {examples.data.map((n, i) => (
                  <span key={n}>
                    {i > 0 && ", "}
                    <button
                      type="button"
                      className="text-accent hover:underline"
                      onClick={() => {
                        setPolicyInput(n);
                        setPolicyNumber(n);
                      }}
                    >
                      {n}
                    </button>
                  </span>
                ))}
              </p>
            )}
            {lookupError && <p className="text-sm text-red-600">{lookupError}</p>}
            {policy.data && (
              <dl className="grid grid-cols-2 gap-x-6 gap-y-2 rounded-md bg-zinc-50 px-3 py-2.5 md:grid-cols-3" data-testid="policy-summary">
                <div>
                  <dt className="text-xs text-zinc-500">Policyholder</dt>
                  <dd>{policy.data.holder}</dd>
                </div>
                <div>
                  <dt className="text-xs text-zinc-500">Vehicle</dt>
                  <dd>{policy.data.vehicle}</dd>
                </div>
                <div>
                  <dt className="text-xs text-zinc-500">Cover</dt>
                  <dd>
                    {policy.data.coverage}, {formatMoney(policy.data.deductible)} deductible
                  </dd>
                </div>
                <div>
                  <dt className="text-xs text-zinc-500">Policy started</dt>
                  <dd>{policy.data.start_date ? formatDate(policy.data.start_date) : "Not on record"}</dd>
                </div>
                <div>
                  <dt className="text-xs text-zinc-500">Vehicle value</dt>
                  <dd>{policy.data.vehicle_price}</dd>
                </div>
                <div>
                  <dt className="text-xs text-zinc-500">Sold through</dt>
                  <dd>{policy.data.agent_type === "External" ? "External agent" : "Internal agent"}</dd>
                </div>
              </dl>
            )}
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle>What happened</CardTitle>
          </CardHeader>
          <CardContent className="grid gap-4 md:grid-cols-3">
            <Row label="Accident date">
              <Input type="date" max={today()} value={form.accident_date} onChange={(e) => set("accident_date", e.target.value)} />
            </Row>
            <Row label="City">
              <Input value={form.accident_city} onChange={(e) => set("accident_city", e.target.value)} />
            </Row>
            <Row label="State" hint="Two letters, e.g. TX">
              <Input value={form.accident_state} maxLength={2} onChange={(e) => set("accident_state", e.target.value.toUpperCase())} />
            </Row>
            <Row label="Area">
              <Select value={form.accident_area} onChange={(e) => set("accident_area", e.target.value as FileClaimIn["accident_area"])}>
                <option value="urban">Urban</option>
                <option value="rural">Rural</option>
              </Select>
            </Row>
            <Row label="At fault">
              <Select value={form.fault} onChange={(e) => set("fault", e.target.value as FileClaimIn["fault"])}>
                <option value="">Choose…</option>
                <option value="me">Policyholder</option>
                <option value="other_driver">Other driver</option>
                <option value="not_sure">Not yet known</option>
              </Select>
            </Row>
            <Row label="Amount claimed (optional)">
              <Input type="number" min={0} step={10} value={form.claim_amount} onChange={(e) => set("claim_amount", e.target.value)} />
            </Row>
            <YesNo name="police" label="Police report filed" value={form.police_report_filed} onChange={(v) => set("police_report_filed", v)} />
            <YesNo name="witness" label="Independent witness" value={form.witness_present} onChange={(v) => set("witness_present", v)} />
            <YesNo name="injuries" label="Injuries reported" value={form.injuries_reported} onChange={(v) => set("injuries_reported", v)} />
            <div className="md:col-span-3">
              <Row label="Description" hint="In the claimant's words, as reported.">
                <Textarea rows={4} value={form.description} onChange={(e) => set("description", e.target.value)} />
              </Row>
            </div>
            <Row label="Reported by">
              <Select value={form.source} onChange={(e) => set("source", e.target.value as FileClaimIn["source"])}>
                <option value="phone">Phone</option>
                <option value="web">Web form</option>
              </Select>
            </Row>
          </CardContent>
        </Card>

        <div className="flex items-center justify-end gap-3">
          {missing.length > 0 && <p className="text-xs text-zinc-500">Still needed: {missing.join(", ")}.</p>}
          <Button type="submit" disabled={missing.length > 0 || file.isPending}>
            File claim
          </Button>
        </div>
      </form>
    </div>
  );
}
