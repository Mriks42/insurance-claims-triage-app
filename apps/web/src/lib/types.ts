import type { components } from "./api-types";

type S = components["schemas"];
export type User = S["UserOut"];
export type QueuePage = S["QueuePage"];
export type QueueRow = S["QueueRow"];
export type ClaimDetail = S["ClaimDetail"];
export type TimelineItem = S["TimelineItem"];
export type PersonRef = S["PersonRef"];
export type TokenOut = S["TokenOut"];
export type Tier = "high" | "medium" | "low";
export type Role = "adjuster" | "investigator" | "supervisor";

export interface Fact {
  key: string;
  label: string;
  value: number | boolean | null;
  text: string;
  source: string;
}
export interface RedFlag {
  id: string;
  title: string;
  base_rate: number | null;
  guideline: { chunk_id: number; doc_title: string; section: string } | null;
  source: string;
}
export interface SimilarClaim {
  claim_id: number;
  claim_number: string;
  outcome: string;
  tier: Tier;
  decided_at: string;
  simulated: boolean;
  distance: number;
  source: string;
}
export interface FactsPanel {
  claim_id: number;
  facts: Fact[];
  red_flags: RedFlag[];
  similar_claims: SimilarClaim[];
}
export interface CitedPassage {
  marker: string;
  chunk_id: number;
  doc_title: string;
  section: string;
  text: string;
}
export type Brief =
  | { status: "pending" }
  | {
      status: "ready";
      text_md: string;
      cited_passages: CitedPassage[];
      generated_by: string;
      written_by: string;
      created_at: string;
      regenerating: boolean;
    };
export interface GuidelinePassage {
  id: number;
  doc_title: string;
  section: string;
  text: string;
}
export interface Activity {
  notes: { id: number; body: string; author: string; created_at: string; simulated: boolean }[];
  events: TimelineItem[];
}
