import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { RefreshCw, Sparkles } from "lucide-react";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/misc";
import { api } from "@/lib/api";
import { formatDateTime } from "@/lib/format";
import type { Brief, CitedPassage } from "@/lib/types";

/** Turn [G1] markers into links the renderer can make clickable. Dollar signs stay literal (no math plugin). */
export function linkCitations(md: string): string {
  return md.replace(/\[(G\d+)\](?!\()/g, "[$1](#cite-$1)");
}

export function BriefMarkdown({ text, passages, onOpenPassage }: { text: string; passages: CitedPassage[]; onOpenPassage: (chunkId: number) => void }) {
  const byMarker = new Map(passages.map((p) => [p.marker, p]));
  return (
    <div className="prose-brief text-zinc-800" data-testid="brief-text">
      <Markdown
        remarkPlugins={[remarkGfm]}
        components={{
          a: ({ href, children }) => {
            const marker = href?.startsWith("#cite-") ? href.slice(6) : null;
            const passage = marker ? byMarker.get(marker) : undefined;
            if (passage) {
              return (
                <button
                  type="button"
                  onClick={() => onOpenPassage(passage.chunk_id)}
                  className="mx-0.5 rounded bg-accent-soft px-1 py-0.5 text-xs font-medium text-accent hover:bg-indigo-100"
                  title={`${passage.doc_title}, ${passage.section}`}
                  data-testid="citation"
                >
                  {marker}
                </button>
              );
            }
            return <a href={href}>{children}</a>;
          },
        }}
      >
        {linkCitations(text)}
      </Markdown>
    </div>
  );
}

export function BriefPanel({ claimId, canRegenerate, onOpenPassage }: { claimId: number; canRegenerate: boolean; onOpenPassage: (chunkId: number) => void }) {
  const qc = useQueryClient();
  const q = useQuery({
    queryKey: ["brief", claimId],
    queryFn: () => api.get<Brief>(`/claims/${claimId}/brief`),
    refetchInterval: (query) => {
      const d = query.state.data;
      return !d || d.status === "pending" || (d.status === "ready" && d.regenerating) ? 3000 : false;
    },
  });
  const regen = useMutation({
    mutationFn: () => api.post(`/claims/${claimId}/brief/regenerate`),
    onSuccess: () => {
      toast.success("Writing a new brief");
      qc.invalidateQueries({ queryKey: ["brief", claimId] });
    },
    onError: (e: Error) => toast.error(e.message),
  });
  const brief = q.data;
  return (
    <Card data-testid="brief-panel">
      <CardHeader>
        <CardTitle className="flex items-center gap-1.5">
          <Sparkles className="size-4 text-accent" aria-hidden /> Investigation brief
        </CardTitle>
        {canRegenerate && brief?.status === "ready" && (
          <Button variant="ghost" size="sm" onClick={() => regen.mutate()} disabled={regen.isPending || brief.regenerating}>
            <RefreshCw className={brief.regenerating ? "animate-spin" : ""} /> Regenerate
          </Button>
        )}
      </CardHeader>
      <CardContent>
        {(q.isLoading || brief?.status === "pending") && (
          <div className="space-y-2">
            <p className="text-zinc-500">Writing the brief from the claim file and the fraud guidelines…</p>
            <Skeleton className="h-4 w-11/12" />
            <Skeleton className="h-4 w-10/12" />
            <Skeleton className="h-4 w-9/12" />
          </div>
        )}
        {brief?.status === "ready" && (
          <>
            <BriefMarkdown text={brief.text_md} passages={brief.cited_passages} onOpenPassage={onOpenPassage} />
            <p className="mt-3 border-t border-zinc-100 pt-2 text-xs text-zinc-500">
              {brief.written_by === "Claude" ? "Written by Claude from the claim file and the fraud guidelines" : "Template brief (no AI)"} ·{" "}
              {formatDateTime(brief.created_at)}. Check it against the file before acting.
            </p>
          </>
        )}
      </CardContent>
    </Card>
  );
}
