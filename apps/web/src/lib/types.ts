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

export interface PolicyLookup {
  policy_number: string;
  holder: string;
  coverage: string;
  vehicle: string;
  vehicle_price: string;
  deductible: number;
  start_date: string | null;
  agent_type: string;
}

export interface FileClaimIn {
  policy_number: string;
  accident_date: string;
  accident_city: string;
  accident_state: string;
  accident_area: "urban" | "rural";
  description: string;
  police_report_filed: boolean;
  witness_present: boolean;
  injuries_reported: boolean;
  fault: "me" | "other_driver" | "not_sure";
  claim_amount: number | null;
  source: "web" | "phone" | "import";
}

export interface TeamOverview {
  as_of: string;
  open_by_tier: Record<Tier, number>;
  open_total: number;
  unassigned: number;
  ageing: Record<string, number>;
  overdue: number;
  median_days_to_decision: Partial<Record<"all" | Tier, number | null>>;
  siu_referral_rate: number;
  confirmed_fraud_rate_by_tier: Record<Tier, { decided: number; denied_fraud: number; rate: number }>;
  decisions: { total: number; simulated: number; by_outcome: Record<string, number> };
  workload: {
    user: User;
    open: number;
    in_review: number;
    referred_to_siu: number;
    pending_info: number;
    overdue: number;
    decided_last_30_days: number;
  }[];
  recent_decisions: {
    claim_id: number;
    claim_number: string;
    outcome: string;
    tier: Tier | null;
    decided_by: string;
    decided_at: string;
    simulated: boolean;
  }[];
}

interface Interval {
  value: number;
  ci_low: number;
  ci_high: number;
}
export interface ModelInfo {
  model_version: string;
  model: string;
  trained_on: string;
  created_at: string;
  features: string[];
  reference_claims: number;
  test_period: {
    rows: number;
    fraud: number;
    base_rate: number;
    pr_auc: Interval;
    roc_auc: Interval;
    baseline_pr_auc: Interval;
    top_5pct: { k: number; frauds_caught: number; precision: number; recall: number };
    top_20pct: { k: number; frauds_caught: number; precision: number; recall: number };
    tiers: { tier: Tier; claims: number; share: number; fraud: number; fraud_rate: number; lift: number; share_of_all_fraud: number }[];
  };
  cross_validation: { mean_pr_auc: number };
  random_split: { pr_auc_mean: number; pr_auc_sd: number };
  fairness: Record<string, Record<string, { min_max_ratio: number; passes_80_rule: boolean }>>;
  test_evaluations: number;
}

export interface AuditRow {
  id: number;
  at: string;
  actor: string;
  actor_type: string;
  action: string;
  claim_number: string | null;
  claim_id: number | null;
  details: Record<string, unknown>;
  simulated: boolean;
}
export interface AuditPage {
  total: number;
  page: number;
  page_size: number;
  rows: AuditRow[];
  actions: string[];
}
