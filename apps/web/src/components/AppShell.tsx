import { ChevronDown, ClipboardList, FilePlus2, LineChart, LogOut, ScrollText, ShieldCheck, Users } from "lucide-react";
import { NavLink, Outlet, useNavigate } from "react-router";
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuLabel, DropdownMenuSeparator, DropdownMenuTrigger } from "@/components/ui/misc";
import { useAuth } from "@/lib/auth";
import { ROLE_LABEL } from "@/lib/format";
import { cn } from "@/lib/utils";

interface NavItem {
  to: string;
  label: string;
  icon: typeof ClipboardList;
  roles: string[];
  soon?: boolean;
}

const NAV: NavItem[] = [
  { to: "/", label: "Claims queue", icon: ClipboardList, roles: ["adjuster", "investigator", "supervisor"] },
  { to: "/file", label: "File a claim", icon: FilePlus2, roles: ["adjuster", "supervisor"], soon: true },
  { to: "/team", label: "Team overview", icon: Users, roles: ["supervisor"], soon: true },
  { to: "/model", label: "Model", icon: LineChart, roles: ["supervisor"], soon: true },
  { to: "/audit", label: "Audit log", icon: ScrollText, roles: ["supervisor"], soon: true },
];

export function AppShell() {
  const { user, logout } = useAuth();
  const navigate = useNavigate();
  if (!user) return null;
  return (
    <div className="flex min-h-screen">
      <div className="w-60 shrink-0 border-r border-zinc-200 bg-white">
        <aside className="sticky top-0 flex h-screen flex-col">
          <div className="flex items-center gap-2 px-4 py-4">
            <span className="flex size-7 items-center justify-center rounded-md bg-accent text-white">
              <ShieldCheck className="size-4" aria-hidden />
            </span>
            <span className="text-sm font-semibold leading-tight">Insurance Claims Triage App</span>
          </div>
          <nav className="flex flex-1 flex-col gap-0.5 px-2" aria-label="Main">
            {NAV.filter((n) => n.roles.includes(user.role)).map((n) =>
              n.soon ? (
                <span key={n.to} className="flex items-center gap-2.5 rounded-md px-2.5 py-2 text-zinc-400" title="Coming in the next milestone">
                  <n.icon className="size-4" aria-hidden />
                  {n.label}
                </span>
              ) : (
                <NavLink
                  key={n.to}
                  to={n.to}
                  end
                  className={({ isActive }) =>
                    cn("flex items-center gap-2.5 rounded-md px-2.5 py-2 text-zinc-700 hover:bg-zinc-100", isActive && "bg-zinc-100 font-medium text-zinc-900")
                  }
                >
                  <n.icon className="size-4" aria-hidden />
                  {n.label}
                </NavLink>
              ),
            )}
          </nav>
          <div className="border-t border-zinc-200 p-2">
            <DropdownMenu>
              <DropdownMenuTrigger className="flex w-full items-center gap-2 rounded-md px-2 py-2 text-left hover:bg-zinc-100">
                <span className="flex size-7 items-center justify-center rounded-full bg-zinc-200 text-xs font-semibold text-zinc-700">
                  {user.name.split(" ").map((p) => p[0]).join("")}
                </span>
                <span className="min-w-0 flex-1">
                  <span className="block truncate text-sm font-medium">{user.name}</span>
                  <span className="block truncate text-xs text-zinc-500">{ROLE_LABEL[user.role]}</span>
                </span>
                <ChevronDown className="size-4 text-zinc-400" aria-hidden />
              </DropdownMenuTrigger>
              <DropdownMenuContent align="end" className="w-52">
                <DropdownMenuLabel>{user.email}</DropdownMenuLabel>
                <DropdownMenuSeparator />
                <DropdownMenuItem
                  onSelect={() => {
                    logout();
                    navigate("/login");
                  }}
                >
                  <LogOut className="size-4" aria-hidden /> Sign out
                </DropdownMenuItem>
              </DropdownMenuContent>
            </DropdownMenu>
          </div>
        </aside>
      </div>
      <main className="min-w-0 flex-1">
        <Outlet />
      </main>
    </div>
  );
}
