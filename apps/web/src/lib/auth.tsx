import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { api, tokenStore } from "./api";
import type { Role, TokenOut, User } from "./types";

interface AuthState {
  user: User | null;
  loading: boolean;
  login: (email: string, password: string) => Promise<User>;
  demo: (role: Role) => Promise<User>;
  logout: () => void;
}

const AuthContext = createContext<AuthState | null>(null);

export function AuthProvider({ children }: { children: ReactNode }) {
  const [user, setUser] = useState<User | null>(null);
  const [loading, setLoading] = useState(Boolean(tokenStore.get()));
  const qc = useQueryClient();

  useEffect(() => {
    if (!tokenStore.get()) return;
    api.get<User>("/auth/me").then(setUser).catch(() => tokenStore.clear()).finally(() => setLoading(false));
  }, []);

  useEffect(() => {
    const onSignedOut = () => setUser(null);
    window.addEventListener("triage:signed-out", onSignedOut);
    return () => window.removeEventListener("triage:signed-out", onSignedOut);
  }, []);

  const accept = useCallback(
    (t: TokenOut) => {
      tokenStore.set(t.access_token);
      qc.clear();
      setUser(t.user);
      return t.user;
    },
    [qc],
  );

  const value = useMemo<AuthState>(
    () => ({
      user,
      loading,
      login: (email, password) => api.post<TokenOut>("/auth/login", { email, password }).then(accept),
      demo: (role) => api.post<TokenOut>("/auth/demo", { role }).then(accept),
      logout: () => {
        tokenStore.clear();
        qc.clear();
        setUser(null);
      },
    }),
    [user, loading, accept, qc],
  );
  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth(): AuthState {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error("useAuth must be used inside AuthProvider");
  return ctx;
}
