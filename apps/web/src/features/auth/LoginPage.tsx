import { ClipboardCheck, SearchCheck, ShieldCheck, Users } from "lucide-react";
import { useState, type FormEvent } from "react";
import { Navigate, useNavigate } from "react-router";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Input, Label } from "@/components/ui/input";
import { useAuth } from "@/lib/auth";
import type { Role } from "@/lib/types";

const ROLES: { role: Role; title: string; body: string; icon: typeof Users }[] = [
  { role: "adjuster", title: "Adjuster", body: "Work the claims queue, approve low-risk claims, request information, refer to SIU.", icon: ClipboardCheck },
  { role: "investigator", title: "SIU investigator", body: "Investigate claims referred to the special investigations unit and decide them.", icon: SearchCheck },
  { role: "supervisor", title: "Supervisor", body: "See team workload and outcomes, reassign claims.", icon: Users },
];

export function LoginPage() {
  const { user, login, demo } = useAuth();
  const navigate = useNavigate();
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);
  const [demoOpen, setDemoOpen] = useState(false);
  if (user) return <Navigate to="/" replace />;

  async function submit(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    try {
      await login(email, password);
      navigate("/");
    } catch (err) {
      toast.error((err as Error).message);
    } finally {
      setBusy(false);
    }
  }

  async function tryDemo(role: Role) {
    setBusy(true);
    try {
      await demo(role);
      navigate("/");
    } catch (err) {
      toast.error((err as Error).message);
      setBusy(false);
    }
  }

  return (
    <div className="flex min-h-screen items-center justify-center bg-zinc-50 px-4">
      <div className="w-full max-w-sm">
        <div className="mb-6 flex flex-col items-center gap-3 text-center">
          <span className="flex size-10 items-center justify-center rounded-lg bg-accent text-white">
            <ShieldCheck className="size-5" aria-hidden />
          </span>
          <div>
            <h1 className="text-lg font-semibold">Insurance Claims Triage App</h1>
            <p className="text-zinc-500">Fraud triage for the auto claims team</p>
          </div>
        </div>
        <div className="rounded-lg border border-zinc-200 bg-white p-6 shadow-xs">
          <form onSubmit={submit} className="space-y-4">
            <div className="space-y-1.5">
              <Label htmlFor="email">Email</Label>
              <Input id="email" type="email" autoComplete="username" value={email} onChange={(e) => setEmail(e.target.value)} required />
            </div>
            <div className="space-y-1.5">
              <Label htmlFor="password">Password</Label>
              <Input id="password" type="password" autoComplete="current-password" value={password} onChange={(e) => setPassword(e.target.value)} required />
            </div>
            <Button type="submit" className="w-full" disabled={busy}>
              Sign in
            </Button>
          </form>
          <div className="my-4 flex items-center gap-3 text-xs text-zinc-400">
            <span className="h-px flex-1 bg-zinc-200" /> or <span className="h-px flex-1 bg-zinc-200" />
          </div>
          <Button variant="secondary" className="w-full" onClick={() => setDemoOpen(true)} disabled={busy}>
            Try the demo
          </Button>
        </div>
        <p className="mt-4 text-center text-xs text-zinc-400">Demo data: claims and people are synthetic; past outcomes are simulated.</p>
      </div>

      <Dialog open={demoOpen} onOpenChange={setDemoOpen}>
        <DialogContent>
          <DialogHeader>
            <DialogTitle>Try the demo</DialogTitle>
            <DialogDescription>Pick a role. You can sign out and switch at any time.</DialogDescription>
          </DialogHeader>
          <div className="space-y-2">
            {ROLES.map((r) => (
              <button
                key={r.role}
                type="button"
                onClick={() => tryDemo(r.role)}
                disabled={busy}
                className="flex w-full items-start gap-3 rounded-md border border-zinc-200 p-3 text-left hover:border-accent hover:bg-accent-soft disabled:opacity-50"
                data-testid={`demo-${r.role}`}
              >
                <r.icon className="mt-0.5 size-4 text-accent" aria-hidden />
                <span>
                  <span className="block font-medium">{r.title}</span>
                  <span className="block text-zinc-500">{r.body}</span>
                </span>
              </button>
            ))}
          </div>
        </DialogContent>
      </Dialog>
    </div>
  );
}
