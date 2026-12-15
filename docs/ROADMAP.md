# Roadmap

What comes after the current app, most valuable first. None of this is built yet.

## 1. Voice intake (next milestone)

**Goal:** a claimant reports a claim by phone. An agent talks to them, or later a voice assistant does, and the claim arrives in the queue already filled in, scored and briefed. The agent's job shrinks to checking the form, not typing it.

### Flow

```mermaid
sequenceDiagram
    participant C as Claimant
    participant T as Telephony
    participant S as Speech-to-text
    participant X as Extraction (Claude)
    participant A as Agent (File a claim)
    participant API as Intake API
    C->>T: Calls the claims line
    T->>S: Call audio (with recording consent)
    S->>X: Transcript, with speaker turns
    X->>A: Proposed claim fields, each linked to the words it came from
    A->>A: Checks and corrects the form
    A->>API: Files the claim (source: phone)
    API-->>A: Scored and briefed in seconds
```

### What it builds on
- **The intake API already accepts `source: "phone"`** and a service token, and attachments already have the types `call_recording` and `transcript`.
- **The file-a-claim screen becomes the review screen.** Fields arrive prefilled, and each one shows the transcript passage it came from.
- **Scoring, briefs and the audit trail don't change.**

### Design decisions
- **Extraction uses structured outputs.** The model must return the intake schema (accident date, place, fault, police report, witness, injuries, amount, description). Anything the caller didn't say is left empty and never guessed. Each field carries the transcript span it came from, so the agent can check it in one click.
- **A person always files.** The extraction only proposes; the agent confirms. This keeps the same rule as decisions: AI assists, people decide.
- **Consent and privacy:** recording consent at the start of the call (states differ on one- or two-party consent). Personal details (card numbers, health information) are redacted from stored transcripts, and the recording and transcript follow the claim's retention period.
- **Fraud signals stay out of it.** The transcript goes into the description and the brief, never into the model's inputs, until a retrained model has been validated on it. Speech and accent must not become a proxy for anything.

### How we'd know it works
- **Field accuracy** against a labelled set of calls: share of fields correct, share wrongly filled (worse than left empty), and time saved per claim.
- **Fairness:** accuracy by accent and line quality, using consented test calls.
- **The agent's correction rate,** tracked in the audit log as a running quality signal.

### Open questions
- Live assistance during the call, or processing after it?
- Which speech-to-text service, and where it runs (data residency)?
- Should Claude draft follow-up questions for the agent while the caller is still on the line?

## 2. Decisions based on cost

Today the tiers send roughly 5% of claims to SIU and 15% to manual review, a fixed split. An insurer thinks in money instead: the cost of an investigation against the expected fraud payout it prevents. The next step is to set the cut-offs by expected value, with the insurer's own investigation cost and recovery rate. The model page would then say what the triage saves per 1,000 claims, with an interval. The model doesn't change, so this needs no new look at the test period.

## 3. A glass-box challenger

Train an Explainable Boosting Machine or a points scorecard on the same time folds and show it next to XGBoost on the model page. If it's within noise, which is likely on this data, it may be the better production choice: every rule can be read, and regulators tend to prefer that. Any test-period evaluation is logged as a new look.

## 4. Learning from decisions, without blind spots

- **Retraining:** decisions made in the app become new labelled claims, so retrain on a schedule (say quarterly) and validate the result on the latest quarter, never at random.
- **Random audit sample:** send a small random sample of Low-tier claims for review. Otherwise fraud the model never flags is never confirmed, and the model learns to ignore it even more.
- **Drift alerts:** watch for shifts in input bands and score distribution between retrains.

## 5. Production readiness

- Company single sign-on (OIDC/SAML), user administration and password reset.
- A policy feed and a claims feed from the insurer's own systems.
- Deployment (see the README's Render section), backups, and monitoring of job latency and the LLM fallback rate.
- A per-insurer review of data retention, and of the agreement to send claim facts to the LLM provider.
