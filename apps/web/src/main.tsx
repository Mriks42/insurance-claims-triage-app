import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { StrictMode, type ReactNode } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter, Navigate, Route, Routes, useLocation } from "react-router";
import { Toaster } from "sonner";
import { AppShell } from "@/components/AppShell";
import { TooltipProvider } from "@/components/ui/misc";
import { AuditPage } from "@/features/audit/AuditPage";
import { LoginPage } from "@/features/auth/LoginPage";
import { ClaimPage } from "@/features/claim/ClaimPage";
import { FileClaimPage } from "@/features/file/FileClaimPage";
import { ModelPage } from "@/features/model/ModelPage";
import { QueuePage } from "@/features/queue/QueuePage";
import { TeamPage } from "@/features/team/TeamPage";
import { AuthProvider, useAuth } from "@/lib/auth";
import "./index.css";

const queryClient = new QueryClient({
  defaultOptions: { queries: { staleTime: 10_000, retry: 1, refetchOnWindowFocus: true } },
});

function RequireAuth({ children }: { children: ReactNode }) {
  const { user, loading } = useAuth();
  const location = useLocation();
  if (loading) return null;
  if (!user) return <Navigate to="/login" replace state={{ from: location }} />;
  return children;
}

/** Hides screens a role can't use; the API enforces the same rules. */
function RequireRole({ roles, children }: { roles: string[]; children: ReactNode }) {
  const { user } = useAuth();
  if (!user || !roles.includes(user.role)) return <Navigate to="/" replace />;
  return children;
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <QueryClientProvider client={queryClient}>
      <TooltipProvider>
        <BrowserRouter>
          <AuthProvider>
            <Routes>
              <Route path="/login" element={<LoginPage />} />
              <Route
                element={
                  <RequireAuth>
                    <AppShell />
                  </RequireAuth>
                }
              >
                <Route index element={<QueuePage />} />
                <Route path="claims/:claimId" element={<ClaimPage />} />
                <Route
                  path="file"
                  element={
                    <RequireRole roles={["adjuster", "supervisor"]}>
                      <FileClaimPage />
                    </RequireRole>
                  }
                />
                <Route
                  path="team"
                  element={
                    <RequireRole roles={["supervisor"]}>
                      <TeamPage />
                    </RequireRole>
                  }
                />
                <Route
                  path="model"
                  element={
                    <RequireRole roles={["supervisor"]}>
                      <ModelPage />
                    </RequireRole>
                  }
                />
                <Route
                  path="audit"
                  element={
                    <RequireRole roles={["supervisor"]}>
                      <AuditPage />
                    </RequireRole>
                  }
                />
              </Route>
              <Route path="*" element={<Navigate to="/" replace />} />
            </Routes>
          </AuthProvider>
        </BrowserRouter>
        <Toaster position="bottom-right" richColors closeButton />
      </TooltipProvider>
    </QueryClientProvider>
  </StrictMode>,
);
