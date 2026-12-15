# Insurance Claims Triage App: build plan

Status: approved on 2026-12-10 with every default in §13 accepted. M1 (ML pipeline) in progress.

This plan covers what the dataset actually looks like, what the earlier capstone taught us, the architecture, the ML plan, the synthetic claims layer, the database schema, the API, the screens, the milestones, and the risks and open questions. Every open question has a recommended default, so "approve as written" is a valid answer.

---

## 1. What the data says (M0 findings)

Source: `data/fraud_oracle.csv` (Kaggle vehicle insurance fraud). Not committed.

### 1.1 Shape and label

| Item | Value |
|---|---|
| Rows × columns | 15,420 × 33 |
| Nulls / duplicate rows | 0 / 0 |
| Label `FraudFound_P` | 923 fraud (5.99%) |
| Accident years (`Year`) | 1994: 6,142 rows (6.7% fraud), 1995: 5,195 (5.8%), 1996: 4,083 (5.2%) |
| `PolicyNumber` | 1…15,420, unique, in row order (sorted by `Year`): a row ID |
| `RepNumber` | 16 values, fraud rate flat (4.8%–7.0%): an internal processing ID |

### 1.2 Data issues to validate and report (Pandera, M1)

1. **Age = 0 (320 rows) is "not recorded".** All 320 rows, and only those rows, have `AgeOfPolicyHolder = "16 to 17"`. The band was derived from the 0, so the "16 to 17" band is also "not recorded". Recorded ages run 16–80 (median 39). Missing-age rows have a 9.7% fraud rate, so missingness itself carries signal.
2. **One row has no claim date** (`MonthClaimed = 0`, `DayOfWeekClaimed = 0`, PolicyNumber 1517, not fraud). It can't be placed in time, so it is dropped from the split, and the drop is reported.
3. **`PolicyType` is redundant with `VehicleCategory` × `BasePolicy`, and the two disagree.** All 4,987 `"Sedan - Liability"` rows have `VehicleCategory = Sport`. So 93% of "Sport" vehicles carry liability-only cover, and Sport's low fraud rate (1.6%) is really Liability's (0.7%). The model uses `BasePolicy` + `VehicleCategory` and drops `PolicyType`. The UI shows the vehicle category from `VehicleCategory`, so what the adjuster sees matches what the model saw.
4. **Make typos and rare makes:** Accura, Mecedes, Nisson, Porche. Lexus has 1 row, Ferrari 2, Mecedes 4, Porche 5, Jaguar 6, BMW 15. The model input groups rare makes as "Other", and the display uses corrected names.
5. **Several fields barely vary:** no police report in 97.2% of rows, no witness in 99.4%, external agent in 98.4%, deductible $400 in 96.2%, `Days_Policy_Accident = "more than 30"` in 98.9%.
6. **The calendar fields don't follow any single convention.** Three week-of-month conventions were tested: days 1–7 as week 1, Sunday-start calendar rows, and Monday-start calendar rows. Each one produces 680–1,905 rows whose (week, weekday) pair can't exist in that month. See §1.3 for how dates are rebuilt.
7. **The fraud rate swings a lot over time.** By filing quarter it ranges from 1.4% (1994 Q4) to 9.8% (1994 Q2). The 124 claims filed in 1997 (late filings for 1996 accidents) contain 0 fraud, which looks like immature labels: investigations not finished when the data was pulled.
8. **Proxy risk:** Utility vehicles are 99.7% male policyholders, so `VehicleCategory` partly stands in for sex. The fairness audit must look at this.

### 1.3 Filed-date reconstruction (prototype, finalised in M1)

- Accident date comes from `Year`, `Month`, `WeekOfMonth` and `DayOfWeek`. Claim date comes from the claim year, `MonthClaimed`, `WeekOfMonthClaimed` and `DayOfWeekClaimed`. The claim year is `Year + 1` when the claim month falls before the accident month (528 rows, e.g. December accident, January claim).
- Exact days are unreliable (finding 6), so each date resolves to **the date in that month with the given weekday that is closest to the middle of the stated week** (day `7·(week−1)+4`, capped at month end). This always gives a valid date and keeps the week and weekday roughly right.
- 74% of claims are filed in the accident month, 21% the next month, and the rest up to 11 months later.
- 1,221 rows (7.9%) come out with the claim date a few days before the accident date. In 1,183 of them both dates share the same week number, so this is weekday-level noise and the gap is clipped to 0.
- Accident-to-claim gap: median 4 days, 90th percentile 24, 99th about 135, max 361. Fraud rates: under 1 week 4.9%, 1–2 weeks 7.6%, 2–4 weeks 7.7%, 1–2 months 8.0%, 2+ months 7.4%. **The gap is kept as a model feature** (`claim_gap_days`), with the caveat that it is accurate to about ±3 days.

### 1.4 Prototype time-based split

Claims are ordered by filed date, and the cuts fall on date boundaries so no date appears in two splits:

| Split | Filed period | Rows | Fraud |
|---|---|---|---|
| Train | 1994-01-03 → 1995-12-08 | 10,797 (70.0%) | 657 (6.09%) |
| Validation | 1995-12-09 → 1996-06-21 | 2,318 (15.0%) | 128 (5.52%) |
| Test | 1996-06-24 → 1997-11-05 | 2,304 (14.9%) | 138 (5.99%) |

- **Is the test set big enough?** 138 fraud cases clears my stop rule (at least 100 positives). I'll also check the bootstrap 95% CI half-width for PR-AUC in M1, and if it is wider than ±0.06 I'll stop and propose an alternative, such as rolling-origin evaluation over several time windows.
- **Product slice:** the oldest 70% of the test period (1,613 claims, 121 fraud, 7.5%) becomes decided history. The newest 30% (691 claims, 17 fraud, 2.5%) becomes the incoming queue. The incoming fraud rate is much lower, partly because of the label lag in finding 7.
- **Test-period groups for the fairness audit:** Female 361 (17 fraud), Male 1,943 (121). Married 1,594, Single 687, Divorced 15, Widow 8. Age not recorded: 25. Divorced and Widow are too small to judge (§4.8).

---

## 2. Lessons from the capstone repo (read only, nothing reused)

| Lesson | What this build does about it |
|---|---|
| `PolicyNumber` leaked in as a feature and inflated test PR-AUC from about 0.20 to 0.79 | A hard exclude list plus a test that inspects the trained model's input columns |
| The random 80/10/10 split gave test PR-AUC 0.244 (95% CI 0.170–0.327) and ROC-AUC 0.833 on 92 test frauds | A time-based split, with the random split reported next to it to show the gap |
| Calibration was diagnostic only, and triage used rank | Calibrate and report Brier before and after, but keep tiers and percentiles rank-based (§4.5) |
| Males were referred at about 22% vs 12% for females (DI 0.574) | Sex and MaritalStatus stay out of model inputs by default, plus a proxy check (Utility ≈ male) |
| The LLM prompt included Age, Sex and MaritalStatus | Prompts never contain demographics, claimant identity or the label (§7.4) |
| Brief citations were checked against retrieved passages | Kept: every `[G#]` marker must match a retrieved chunk, and unmatched markers are removed and logged |
| Live scoring filled 6 hidden fields with assumed values and pinned `Year = 1996` | No silent defaults: every model input for a new claim comes from the policy record or the intake form, with its source recorded (§6.3) |
| Pickles, `mlflow.db` and a Chroma DB were committed (21 MB repo) | The bundle is plain JSON plus the booster file, a few MB. `mlruns/` is ignored |
| **The 4 guideline docs contradict the data** (new finding) | See §8, risk R5, and open question Q3 |

---

## 3. Architecture

```mermaid
flowchart LR
  subgraph offline["Offline (make train)"]
    CSV[(data/fraud_oracle.csv)] --> ML[ml/ pipeline]
    ML --> BUNDLE[ml/artifacts/VERSION/]
    ML --> MLF[(mlruns/ MLflow)]
    ML --> CARD[docs/MODEL_CARD.md]
  end

  subgraph compose["docker compose up"]
    WEB[web: React SPA<br/>nginx] -->|/api| API[api: FastAPI]
    API -->|SCORER_URL| SCORER[scorer: FastAPI<br/>loads bundle]
    WORKER[worker: job loop] -->|SCORER_URL| SCORER
    API --> DB[(Postgres 16 + pgvector)]
    WORKER --> DB
    SEED[seed: one-shot] --> DB
    SEED -->|SCORER_URL| SCORER
    MIGRATE[migrate: alembic upgrade head] --> DB
  end

  BUNDLE --> SCORER
  WORKER -->|briefs, descriptions| CLAUDE[Claude API<br/>template fallback]
  SEED -.reads.-> CSV
```

### 3.1 Repo layout

```
ml/                      training pipeline (python -m ml.train), tests, artifacts/<version>/
apps/scorer/             FastAPI: loads the bundle; /score, /model, /health
apps/api/                FastAPI: auth, claims, lifecycle, facts panel, team, audit; Alembic migrations
apps/worker/             job loop: score_claim, generate_brief, generate_description, embed_guidelines
apps/web/                React + TS + Vite, Tailwind + shadcn/ui, TanStack Query/Table, React Router
packages/core/           shared Python: settings, SQLAlchemy models, job queue, LLM client
packages/model_runtime/  loads a model bundle and scores claims; used by ml/ and apps/scorer so there is one scoring code path
infra/                   docker-compose.yml, Dockerfiles, Postgres init (roles, pgvector), seed/ and scripts/
docs/                    PLAN.md, MODEL_CARD.md, ROADMAP.md, fraud_guidelines/
```

`packages/core` is my addition to the layout in the brief. The API and the worker share the same models and queue code, and a shared package avoids the worker importing the API app. The seed pipeline lives in `infra/seed/`, and the outcome simulator in `infra/scripts/simulate_outcomes.py`.

### 3.2 Runtime decisions

- **Python 3.12 for every service**, pinned with a `uv` workspace (one lockfile). The machine's default Python is 3.14, which some ML wheels may not support yet. **Node 24 LTS** for the web app. Lint and type-check with ruff + mypy, and ESLint + tsc.
- **Compose project name:** `insurance-claims-triage-app`. **Services:** `db` (`pgvector/pgvector:pg16`), `migrate` (one-shot), `scorer`, `api`, `worker`, `seed` (one-shot and idempotent: it does nothing if the database is already seeded, and exits cleanly with a message if the CSV is missing), and `web` (nginx serving the built SPA and proxying `/api`).
- **Training is separate:** `make train` (or `uv run python -m ml.train`). The bundle is committed, so `docker compose up` works on a fresh clone once the CSV is in `data/`.
- **Job queue:** a `jobs` table claimed with `SELECT … FOR UPDATE SKIP LOCKED`. `LISTEN/NOTIFY` wakes the worker, with a 2-second polling fallback. Retries use backoff up to `max_attempts`, and a reaper requeues jobs stuck in `running` for over 5 minutes. No Redis.
- **Retrieval embeddings:** `fastembed` with `BAAI/bge-small-en-v1.5` (384 dimensions, ONNX, CPU, no torch). The model is downloaded once at worker image build. It needs no extra API key and keeps the images small.
- **Env:** `.env` at the repo root, with `data/.env` read as a fallback because that is where yours lives today (see Q7). `.env.example` lists every variable with no secrets: `ANTHROPIC_API_KEY=`, `LLM_PROVIDER=anthropic`, `LLM_MODEL=claude-haiku-5-5`, `JWT_SECRET`, `DATABASE_URL`, `SCORER_URL`, `DEMO_MODE`, and so on.

---

## 4. ML plan (`ml/`, M1)

One command, `python -m ml.train`, with every step deterministic: numpy, Optuna and booster seeds are fixed, threads are fixed, and LightGBM runs with `deterministic=True`. Each run is logged to MLflow in a local SQLite store at `mlruns/mlflow.db` (MLflow 3.x refuses the plain file store by default). The model card is **generated from `metrics.json`**, so no number is typed by hand.

> **Changed after the first M1 review (approved 2026-12-10):** the first model scored test PR-AUC 0.153. Tuning on one validation split chased noise, so tuning moved to 4 rolling time folds inside train + validation. Three changes (a constrained search, guideline flags, an XGBoost + LightGBM average) are adopted only if their gain clears noise. The final model is refit on train + validation, which reverses Q9. Calibration and tiers come from the out-of-fold scores. Every test-period evaluation is logged in `ml/test_evaluations.json`. After the fairness review, Age was excluded (see Q1), and a tie-break was agreed before the next run: when XGBoost and LightGBM are within noise on the folds, XGBoost is used, because its effects were smoother on this data. The rest of §4 describes the original plan.

### 4.1 Validation (Pandera)

The schema checks the allowed values of every categorical, the ranges of `Age` (0 or 16–80), the week (1–5) and the year, and that the label is binary. A data-issues report lists each issue in §1.2 with row counts. `Age == 0` becomes `NaN`, and `AgeOfPolicyHolder = "16 to 17"` is treated as not recorded.

### 4.2 Split

The split follows §1.3–1.4 and is written out as `split_report.json` (period, rows and fraud count per split). Tests check that the splits share no dates, that `max(train) < min(val) ≤ max(val) < min(test)`, that the row counts add up, and that the result is the same across runs.

### 4.3 Features and plain-English sentences

A feature goes into the model only if it has a sentence an adjuster understands. Ordered bands become integer codes, nominal fields become one-hot columns, and SHAP values are summed back to the source feature.

| Feature | Example sentence when it raises risk |
|---|---|
| `Fault` | "Policyholder was at fault" |
| `BasePolicy` | "All-perils (comprehensive) policy" / "Collision policy" |
| `VehicleCategory` | "Utility vehicle" |
| `VehiclePrice` | "Vehicle valued over $69,000" / "Vehicle valued under $20,000" |
| `Make` (rare makes → Other) | "Vehicle make (Acura) has a higher rate of confirmed fraud" |
| `AgeOfVehicle` | "Vehicle is new" / "Vehicle is 3 years old" |
| `Deductible` | "$500 deductible, higher than most policies" |
| `Days_Policy_Accident` | "Accident happened within 7 days of the policy starting" |
| `Days_Policy_Claim` | "Claim filed within 30 days of the policy starting" |
| `PastNumberOfClaims` | "No previous claims on record" / "More than 4 previous claims" |
| `AddressChange_Claim` | "Address changed less than 6 months before the claim" |
| `NumberOfCars` | "Policy covers 3 to 4 vehicles" |
| `AgentType` | "Policy sold through an external agent" |
| `PoliceReportFiled` | "No police report filed" |
| `WitnessPresent` | "No witness at the scene" |
| `AccidentArea` | "Accident happened in a rural area" |
| `Age` (NaN when not recorded) | "Policyholder's age is not on file" / "Policyholder is under 25" (see Q1) |
| `claim_gap_days` (derived) | "Claim filed 6 weeks after the accident" |

- **Always excluded:** `PolicyNumber`, `RepNumber`, `Year`.
- **Excluded by default:** the six calendar fields (`Month`, `WeekOfMonth`, `DayOfWeek`, `MonthClaimed`, `WeekOfMonthClaimed`, `DayOfWeekClaimed`); the gap between them is kept as `claim_gap_days`. Also `Sex` and `MaritalStatus`, which are kept only for the fairness audit.
- **Excluded as redundant:** `PolicyType` (finding 3) and `AgeOfPolicyHolder` (a band of `Age`).
- **Proposed for exclusion (Q2):** `NumberOfSuppliments`, because supplements are added after filing and are unknown when a new claim is scored. Also `DriverRating`: a 1–4 code with no documented meaning and a flat fraud rate, so there is no honest sentence for it.
- **Tests:** the bundle's feature list never contains any excluded column (checked on the trained booster's feature names, not just the config), and every model feature has a sentence template.

### 4.4 Models and tuning

- **Baseline:** logistic regression (one-hot + standardised, L2), with C chosen on validation.
- **XGBoost and LightGBM:** each tuned with Optuna (TPE, seed 42, about 100 trials, `n_jobs=1`), scored by **validation PR-AUC only**. The number of trees is a tuned parameter; there is no early stopping on validation.
- **Selection:** the highest validation PR-AUC among the three wins, reported with bootstrap CIs. The test set is not touched until §4.7.
- **The final model is trained on train only, not refit on train + validation.** Calibration, thresholds and percentiles are fit on validation, and refitting would leave them without a clean holdout. (Q9)

### 4.5 Calibration

Platt (sigmoid) and isotonic calibration are fit on validation scores and compared by cross-fitted Brier score on validation (5 folds). The chosen calibrator is saved as JSON. Brier before and after is reported on validation, and on test at the end.

- **Tiers and percentiles use the ranking of the raw score.** Platt calibration preserves that ranking exactly. Isotonic creates ties, which would blur the 5% and 20% cut-offs. Using the raw ranking keeps tiers stable whichever calibrator wins.
- The calibrated probability is stored for evaluation and monitoring, such as the expected fraud rate per tier. **It is never shown in the UI.**

### 4.6 Tiers and percentiles

- On validation, the top 5% of scores are **High** (SIU), the next 15% **Medium** (manual review) and the rest **Low** (approve).
- The thresholds and 1,001 reference quantiles of the validation score distribution are saved. Percentile means the share of reference claims with a lower score, capped at 99 so the UI never says "higher than 100%".
- On test, the actual share in each tier is reported. It won't be exactly 5/15/80, because the test period differs from validation.

> **Decided on 2026-12-10 for the product (M2):** the final model put only 2.5% of test-period claims in High instead of 5%, because its scores run slightly lower than the fold models'. The app therefore recalibrates tiers and percentiles to the claims being triaged. The seed saves the score distribution of the seeded claims, using scores only and no labels, in `score_references`, and the scorer uses it so roughly 5/15/80 holds. The model card's top-5% and top-20% figures describe this setting.

### 4.7 Test evaluation (run once, at the end)

- PR-AUC with a bootstrap 95% CI (2,000 resamples), and ROC-AUC with a CI.
- Precision and recall at the top 5% and top 20%, measured both at the saved thresholds and at exact top-k.
- Fraud rate and count per tier, a calibration plot (10 quantile bins), and Brier before and after calibration.
- **Comparison with the baseline:** a paired bootstrap CI for the difference in PR-AUC.
- **Random-split comparison:** the same pipeline with the same hyperparameters on a stratified random 70/15/15 split, over 5 seeds, against the time-split result. This measures how much optimism a random split adds.
- **Ablations, all on validation**, refit with fixed hyperparameters, each with a paired-bootstrap CI for the change in PR-AUC versus the default:
  - A1: add the calendar features (requested)
  - A2: add Sex + MaritalStatus (requested)
  - A3: remove Age (Q1)
  - A4: add NumberOfSuppliments (Q2)
  - A5: remove Make
  - A6: remove `claim_gap_days`

  With 128 validation frauds, differences under about 0.03 are likely noise, and the write-up will say so.

### 4.8 Fairness (test period)

- **Measure:** SIU referral rate (High tier) per group, and also the High + Medium rate, since manual review is a burden too. Groups: age band (not recorded, 16–25, 26–35, 36–50, 51–65, 65+), sex and marital status.
- **80% rule:** referral is an adverse outcome, so a pair of groups is flagged when the less-referred group's rate is under 80% of the more-referred group's rate. Each group's ratio to the reference group (the largest group) is reported as well.
- **Context shown with each group:** its fraud base rate and false-positive rate. Groups with fewer than 30 claims or fewer than 5 referrals are listed as "too small to judge" (Divorced and Widow will be).
- **Proxy check:** the A2 ablation, plus referral rates for the Utility vehicle category by sex.

### 4.9 Explanations

- Exact TreeSHAP comes from the booster's own contribution output (`pred_contribs` / `pred_contrib`) on the uncalibrated log-odds. The scorer therefore needs no `shap` package. The `shap` library is used in `ml/` for analysis plots only.
- Contributions are summed per source feature, and the **top 3 positive** ones are mapped to sentences using the feature's actual value. When fewer than 3 features push risk up, only those are shown.
- **Tests:** every feature has a template, sentences are value-aware, and the reason list never shows a feature that lowered risk.

### 4.10 Bundle (`ml/artifacts/<version>/`, committed if under 20 MB, expected a few MB)

| File | Contents |
|---|---|
| `manifest.json` | Version, created time, git commit, dataset SHA-256, library versions, SHA-256 of each file |
| `model.ubj` / `model.txt` | Booster in its native format (no pickle) |
| `preprocessing.json` | Ordered feature list, encodings, missing handling, standardisation for the similarity vector |
| `calibration.json`, `thresholds.json`, `percentiles.json`, `reasons.json` | Calibrator, tier cut-offs, reference quantiles, sentence templates |
| `metrics.json`, `fairness.json`, `split_report.json`, `data_issues.json` | Everything in the model card |
| `plots/` | PR curve, calibration plot, SHAP summary (PNG) |

`ml/artifacts/LATEST` names the version the scorer loads (overridable with `MODEL_VERSION`). A test loads the bundle in the scorer app and checks that it scores a known row identically to `ml/`.

### 4.11 Scorer API (`apps/scorer`)

- `POST /score`: a batch of claims, each given as dataset-format model inputs only. Returns `risk_score` (calibrated, for storage), `tier`, `percentile`, `reasons[]` (feature, sentence, contribution), `model_version`, and `feature_vector` (standardised encoded inputs, used for the similar-claims search).
- `GET /model`: the manifest, a metrics summary and the fairness summary.
- `GET /health`: liveness and the loaded model version.

Nothing besides the scorer loads the model.

---

## 5. Synthetic claims layer (M2)

### 5.1 Rules

- **Only test-period rows enter the product.** The seed reruns the split code from `ml/` and asserts that the count and fraud rate match the bundle's `split_report.json`.
- **Labels live in `truth.ground_truth`, in a separate Postgres schema.** The `triage_app` role (used by the API and worker) has **no privileges** on it. Only the `triage_truth` role, used by the seeder, the outcome simulator and offline evaluation, can read or write it. This enforces isolation in the database, in addition to code and tests.
- **Synthetic fields never go to the model.** Claims are scored from `claim_features` (the original dataset inputs) only.
- **Names and contact details don't depend on Sex or MaritalStatus.** Neither field is stored in the product database at all.

### 5.2 Generated display fields (Faker and numpy with a fixed seed)

| Field | How it is generated |
|---|---|
| Claim number | `CLM-<filed year>-<6-digit sequence>` in filed-date order, e.g. `CLM-2026-004821` |
| Policy number | `POL-` + 8 random digits from a seeded RNG, unrelated to the dataset's `PolicyNumber` |
| Claimant | Faker name, email, phone and address. Date of birth is consistent with `Age` at the accident, or empty when not recorded |
| Dates | Reconstructed accident and filed dates (§1.3), shifted forward by a fixed number of **whole weeks**, which keeps order, gaps and weekdays (see Q4 for the anchor) |
| Policy record | Start date sampled inside the `Days_Policy_Accident` band (and consistent with `Days_Policy_Claim` where possible; conflicts are counted in the seed report). Address-change date from the `AddressChange_Claim` band, past-claims count from the `PastNumberOfClaims` band, plus deductible, agent type and number of cars |
| Vehicle | Corrected make name with the recorded category, age band and price band ("Pontiac sedan, 3 years old"). **Changed in M5:** no model name or model year is shown, because invented period models produced cars that never existed once dates were shifted (a 2024 Pontiac Grand Am). The year stays on the policy, unseen, so intake can derive the age band. Value is sampled inside the `VehiclePrice` band and only drives the claim amount |
| Accident location | Faker city and state: large cities for Urban, small towns for Rural |
| Claim amount | Vehicle value × a damage fraction drawn by coverage type (liability = third-party damage), × a category factor, at least deductible + $100, rounded to $10. **Drawn without the label**; a test checks this |
| Description | 2–3 sentences from the LLM, built from fault, police report, witnesses, vehicle, coverage and area only. Template fallback without a key (§7.4) |
| Source | Seeded claims get web or phone (about 65/35), independent of the label and marked synthetic. Newly filed claims use their real source (Q10) |

### 5.3 Arrival over time and the outcome simulator

- **History:** the oldest 70% of test-period claims. `infra/scripts/simulate_outcomes.py` (running as `triage_truth`) walks each claim through the lifecycle using its tier and ground truth, with seeded noise:

  | Tier | Route | Fraud claims | Legitimate claims |
  |---|---|---|---|
  | High | Referred to SIU | Denied as fraud about 85%, closed for insufficient info about 10%, approved about 5% | Approved about 90%, insufficient info about 8%, wrongly denied about 2% |
  | Medium | Manual review | Referred to SIU about 60% (then as High), approved by mistake about 30%, insufficient info about 10% | Approved about 93%, referred about 5% |
  | Low | Approve path | Approved by mistake about 90%, referred about 10% (spot checks) | Approved about 98% |

  Durations are drawn from realistic distributions (days for approvals, weeks for SIU) and capped before "now". Every simulated decision, case change and audit row has a human `decided_by`/actor and `is_simulated = true`. The UI labels this history "Simulated outcome".
- **Incoming:** the newest 30% are seeded as `scored` with no decision, some assigned and some not.
- **Team:** one demo login per role, plus non-login colleagues (4 adjusters and 2 investigators in total) so that workload-per-person means something (Q6).

---

## 6. Database (Alembic, M2)

### 6.1 Tables

| Table | Key columns |
|---|---|
| `users` | id, email, full_name, role (`adjuster` / `investigator` / `supervisor`), password_hash (argon2), is_demo, can_login, is_active |
| `claimants` | id, full_name, email, phone, address fields, date_of_birth (nullable) |
| `policies` | id, policy_number (unique), claimant_id, start_date, coverage, vehicle_make, vehicle_model, vehicle_year, vehicle_category, vehicle_value, deductible, agent_type, number_of_cars, address_changed_on, past_claims_count |
| `claims` | id, claim_number (unique), claimant_id, policy_id, **source** (`web` / `import` / `phone`), accident_date, filed_at, location, accident_area, description, fault, police_report_filed, witness_present, injuries_reported (nullable), claim_amount, is_seeded |
| `cases` | id, claim_id (unique), **status**, assignee_id, priority, opened_at, closed_at, paused_at, paused_seconds, sla_due_at, version (optimistic lock) |
| `claim_features` | claim_id (PK), features (JSONB, dataset-format model inputs), feature_sources (JSONB: where each input came from), embedding `vector(n)` (for similar claims) |
| `scores` | id, claim_id, model_version, risk_score, tier, percentile, reason_codes (JSONB), scored_at, is_current |
| `briefs` | id, claim_id, text_md, cited_passages (JSONB: marker → chunk id), generated_by (e.g. `claude-haiku-5-5`, `template`, `template:no-key`, `template:refusal`), prompt_version, created_at |
| `decisions` | id, claim_id, outcome (`approved` / `denied_fraud` / `closed_insufficient_info`), reason (required), decided_by (NOT NULL), decided_at, is_simulated |
| `notes` | id, claim_id, author_id, body, created_at |
| `attachments` | id, claim_id, type (`document` / `photo` / `call_recording` / `transcript` / `other`), url, metadata (JSONB), created_at |
| `tasks` | id, claim_id, type (`callback` / `request_info` / `follow_up`), title, priority, due_at, status, assignee_id, created_by, completed_at |
| `audit_log` | id, at, actor_id, actor_type (`user` / `system` / `simulator`), action, claim_id, details (JSONB, e.g. from/to), is_simulated. Append-only: `UPDATE` and `DELETE` are revoked from `triage_app` |
| `jobs` | id, type, payload (JSONB), status, attempts, max_attempts, run_after, locked_at, locked_by, last_error, created_at, finished_at |
| `guideline_chunks` | id, doc_slug, doc_title, section_path, text, embedding `vector(384)`, retrievable (bool), content_hash |
| `truth.ground_truth` | claim_id, fraud_found, dataset_row_id. Isolated schema; only `triage_truth` can access it |
| `seed_runs` | id, data_sha256, model_version, date_shift_days, row counts, created_at |

### 6.2 Claim lifecycle

```mermaid
stateDiagram-v2
  [*] --> new
  new --> scored: worker scores (system)
  scored --> in_review: adjuster takes it
  scored --> referred_to_siu: adjuster or supervisor refers
  in_review --> referred_to_siu: refer to SIU
  in_review --> pending_info: request info
  referred_to_siu --> pending_info: request info
  pending_info --> in_review: info received (back to previous state)
  pending_info --> referred_to_siu: info received (back to previous state)
  in_review --> approved
  in_review --> closed_insufficient_info
  referred_to_siu --> denied_fraud: investigator only
  referred_to_siu --> approved: investigator clears it
  referred_to_siu --> closed_insufficient_info
  approved --> [*]
  denied_fraud --> [*]
  closed_insufficient_info --> [*]
```

- **Only scoring is automatic.** No claim is routed or decided by the model. High-tier claims are pinned to the top of the adjuster queue with a "Consider referring to SIU" hint.
- **Every transition** checks the role and the state, writes `audit_log` in the same transaction, and uses the case `version` to stop two people acting at once (the second gets 409).
- **Request info** pauses the SLA clock. Default SLA targets, configurable: Low 14 days, Medium 21, High/SIU 45.

### 6.3 Model inputs for a newly filed claim

- The policy lookup supplies vehicle make, category, value and age, coverage, deductible, agent type, number of cars and past claims.
- The intake form supplies accident date, area, police report, witnesses and fault.
- The rest are computed: days from policy start to the accident, and to the claim; the address-change band; age at the accident from date of birth; and `claim_gap_days`.
- Each input records its source in `feature_sources`. There are no silent defaults.

### 6.4 Investigation facts panel (deterministic, computed in the API)

| Fact | Source label shown |
|---|---|
| Days from policy start to accident | Policy record + claim intake |
| Days from accident to filing | Claim intake |
| Address change before the claim | Policy record |
| Past claims count | Policy record (claims history) |
| Police report and witness status | Claim intake |
| 5 most similar decided claims and their outcomes | pgvector nearest neighbours on the scorer's feature vector over decided claims; simulated outcomes labelled "Simulated" |
| Guideline red flags that apply | Rules in `docs/fraud_guidelines/red_flags.yaml`, each linked to its guideline passage and shown with **how often it applies** across decided claims (e.g. "applies to 97% of claims") so near-universal flags read as weak |

---

## 7. API, worker and LLM

### 7.1 Routes (`/api/v1`)

| Method and path | Who | Purpose |
|---|---|---|
| `POST /auth/login` | anyone | Email and password, returns a JWT |
| `POST /auth/demo` | anyone, `DEMO_MODE` only | `{role}`, returns a token for that role's demo user |
| `GET /auth/me` | signed in | Current user and role |
| `GET /claims` | all roles | Queue: filters (tier, status, assigned to me, overdue), search, sort, pagination. Default view depends on role |
| `POST /claims` | adjuster, supervisor, service token | File a claim (source `web` / `phone` / `import`). Queues scoring and the brief. Ready for the future voice agent |
| `GET /claims/{id}` | role-scoped | Workspace payload: claim, claimant, policy, case, current score, timeline. Logs `claim.viewed` |
| `GET /claims/{id}/facts` | role-scoped | Investigation facts panel |
| `GET /claims/{id}/brief` | role-scoped | Latest brief and cited passages |
| `POST /claims/{id}/brief/regenerate` | adjuster, investigator | Queue a new brief |
| `GET /claims/{id}/activity` | role-scoped | Audit entries and notes for the claim |
| `POST /claims/{id}/notes` | all roles | Add a note |
| `POST /claims/{id}/attachments`, `POST /claims/{id}/tasks` | adjuster, investigator, service token | Attachment metadata and callback tasks (voice-ready) |
| `POST /claims/{id}/assign` | adjuster or investigator (self, own lane); supervisor (anyone) | Assign or reassign |
| `POST /claims/{id}/refer-to-siu` | adjuster, supervisor | Requires a reason |
| `POST /claims/{id}/request-info`, `POST /claims/{id}/resume` | adjuster, investigator | Pause and resume |
| `POST /claims/{id}/decision` | adjuster (approve, insufficient info); investigator (also `denied_fraud`) | Requires a reason. The UI confirms before saving |
| `GET /policies/lookup?policy_number=` | adjuster, supervisor | Auto-fill for filing a claim |
| `GET /guidelines/chunks/{id}` | all roles | Passage behind a citation |
| `GET /team/overview`, `GET /team/members` | supervisor (members also for assign pickers) | Team metrics and people |
| `GET /model` | supervisor | Model card summary and scorer health (proxied from the scorer) |
| `GET /audit` | supervisor | Audit log with filters |
| `GET /health` | anyone | Database and scorer status |

**No route touches `truth.ground_truth`.** A test walks every registered route as every role and checks that no response contains label fields or a canary value planted in `ground_truth`. The database role makes it impossible regardless.

### 7.2 Permissions summary

| Action | Adjuster | SIU investigator | Supervisor |
|---|---|---|---|
| See queue and claims | Non-SIU lane + own | SIU lane + own | All |
| Assign | Self, non-SIU lane | Self, SIU lane | Anyone, any claim |
| Refer to SIU | Yes | (already SIU) | Yes |
| Approve / close for insufficient info | Yes | Yes (SIU claims) | No |
| Deny as fraud | No | **Yes, and only this role** | No |
| Request info | Yes | Yes | No |
| File a claim | Yes | No | Yes |
| Team overview, model page, audit log | No | No | Yes |

### 7.3 Worker jobs

- `score_claim`: call the scorer, write `scores` and the feature vector.
- `generate_brief`: retrieve guideline chunks, write the brief.
- `generate_description`: seed only.
- `embed_guidelines`: on start, when the content hash changes.

Filing a claim queues `score_claim` and then `generate_brief`. The queue page refetches every 10 seconds, so the new claim appears without a reload.

### 7.4 LLM use

- **Client:** the official `anthropic` Python SDK. `LLM_PROVIDER` is `anthropic` or `template`, and `LLM_MODEL` defaults to `claude-haiku-5-5`.
- **Key handling:** the key is read into a pydantic `SecretStr` and never printed or logged, and HTTP client debug logging stays off. If the key is missing, the app uses templates and logs a one-line notice.
- **Settings:** effort `low` for descriptions and the default (`medium`) for briefs, tuned in M3. No sampling parameters, since the current API rejects them. Outputs therefore vary between runs, so generated descriptions are cached by prompt hash in `data/cache/` (ignored) to keep reseeds reproducible and avoid paying twice.
- **Failures:** if `stop_reason == "refusal"` (Haiku has no server-side fallback) or an API error persists after the job's retries, the template takes over and `generated_by` records why.
- **What goes into prompts:** claim facts, plain-English reasons, tier and percentile, the facts panel, and retrieved passages marked `[G1]…[Gk]`. **Never** the claimant's name or contact details, age, sex, marital status, or anything from `truth`.
- **Label isolation in descriptions:** the description generator takes a `DescriptionInput` model that has no label field. Tests check that (a) its fields are an explicit allow-list, (b) a fraud and a non-fraud claim with the same fields produce identical prompts, and (c) a scan of the module's source finds no reference to `ground_truth` or `FraudFound_P`.
- **Briefs:** returned as markdown. Citations are checked against the retrieved chunks, and the guideline section on demographics is excluded from retrieval.
- **Cost estimate:** about 2,300 descriptions plus about 700 briefs comes to well under $5 on Haiku 5.5.

---

## 8. Guideline documents

The 4 files in the capstone's `docs/fraud_guidelines/` will be copied (provenance noted). Several statements contradict this dataset:

| Guideline says | Data says |
|---|---|
| "Sport vehicles have consistently shown elevated fraud rates" | Sport 1.6%, the lowest category (Sedan 8.2%, Utility 11.3%) |
| "Liability-only policies exhibit the highest fraud correlation" | Liability 0.7%, the lowest (All Perils 10.2%, Collision 7.3%) |
| "Liability-only coverage on a sport vehicle is the highest-risk configuration" | 1 such row, not fraud |
| Claims filed in the same week as the accident suggest premeditation, and a zero-day gap is a mandatory SIU trigger | Under 1 week has the lowest fraud rate (4.9%) |
| Weekend and holiday timing | Calendar features are excluded by design |
| Section 3: demographic risk factors (age 16–25, single) | Using these would reintroduce what the model deliberately leaves out |
| No police report and no witness means "automatically escalate to SIU" | That describes 96.9% of claims |
| Score above 0.50 means SIU regardless of bucket | The product doesn't show probabilities, and calibrated scores rarely exceed 0.5 |

Proposal (Q3):

1. Copy the files verbatim in one commit.
2. Add a reviewed revision in a second commit with a `CHANGELOG.md` that lists each correction against the data.
3. Mark Section 3 (demographics) as not retrievable.
4. Turn only data-consistent statements into red-flag rules, each shown with its base rate.

The model ranks claims and the guidelines inform people; neither routes a claim automatically.

---

## 9. Screens (M4–M5)

Shared shell: a left sidebar (Queue, File a claim, Team, Model, Audit, filtered by role), "Insurance Claims Triage App" in the header, and a user menu showing the role.

| # | Screen | Key content |
|---|---|---|
| 0 | Login | Email and password, plus a "Try the demo" button that opens a role picker (adjuster, SIU investigator, supervisor) |
| 1 | Claims queue | TanStack Table columns: claim number, claimant, filed date, amount, tier badge, top reason as a sentence, status, assignee, days open, source. Filters (tier, status, assigned to me, overdue), search, sort. Clicking a row opens the claim. Default view by role: adjuster sees open non-SIU claims (unassigned + mine) by tier then age; investigator sees the SIU lane; supervisor sees everything, overdue first |
| 2 | Claim workspace | **Header:** claim number, claimant, policy, status, assignee, role-allowed actions. **Left:** incident summary, description, key facts, timeline. **Right:** risk panel (badge, "Higher risk than 97% of claims", 3 reasons), facts panel, brief with clickable `[G#]` citations that open the passage in a side sheet. **Bottom:** notes and activity. Decisions need a reason and a confirm dialog |
| 3 | File a claim | Policy number lookup that fills vehicle and policy details. Accident date, location and area; what happened; police report; witnesses; injuries; who was at fault (Q2). On submit: toast, redirect to the new claim, which shows "Scoring…" and then the brief |
| 4 | Team overview | Open claims by tier, ageing buckets and overdue count, time to decision, SIU referral rate, confirmed fraud rate per tier (from decisions only), workload per person |
| 5 | Model page | Model version, test-period results in plain language first ("Of claims in High, X% were confirmed fraud vs Y% overall"), with the technical name beneath (PR-AUC with CI), a calibration summary, a fairness summary and scorer health |
| 6 | Audit log | Filterable table of who did what, when, on which claim, including views |

**Design:** neutral zinc palette with one indigo accent. Colour is used only on tier badges (High red, Medium amber, Low green) and status badges. Inter font, sentence case, no emojis. Skeleton loading states and written empty states, Sonner toasts, and layouts down to 1280px laptop width.

**Markdown:** briefs render with `react-markdown` + `remark-gfm` and **no math plugin**, so `$4,200` stays literal. A Vitest case covers two dollar amounts in one line.

**API types** are generated from the FastAPI OpenAPI schema (`openapi-typescript`), and CI fails when they are out of date.

---

## 10. Quality and CI

- **ML tests:** the split has no overlapping dates, train comes strictly before test, and counts reconcile. No excluded feature reaches the model. Training is deterministic (two runs on a fixture give identical predictions). The bundle loads and scores identically in the scorer. Every feature has a sentence.
- **Backend tests** (pytest against real Postgres + pgvector):
  - auth, plus a permission matrix test covering every role × action
  - every legal and illegal lifecycle transition
  - an audit row for every state change and every claim view
  - `ground_truth` exposure across all routes (canary), plus the database role check
  - the description label test (§7.4)
  - the reason mapping, and facts panel values against hand-computed fixtures
- **Frontend tests:** Vitest for the tier badge, reason list, markdown/$ rendering, action buttons by role and the decision dialog. One Playwright smoke test: adjuster opens the top claim and refers it to SIU, then the investigator denies it as fraud, then the supervisor sees it on the team overview.
- **CI (GitHub Actions):** ruff, mypy, ESLint, tsc, pytest, Vitest, Vite build, Docker build, and the Playwright smoke test against compose.
  - **The dataset isn't in CI**, so the ML and seed tests run on a small synthetic fixture with the same schema (generated by a test helper), and the Playwright run seeds from that fixture with the committed bundle.

---

## 11. Milestones and branches

Each milestone gets its own branch, starting from the previous one: `feat/m0-plan` → `feat/m1-ml` → `feat/m2-data` → `feat/m3-api` → `feat/m4-queue-workspace` → `feat/m5-complete`. Small commits, nothing pushed.

| Milestone | Deliverable | Stop and show |
|---|---|---|
| M0 | This plan, and `.gitignore` | ✅ now |
| M1 | `ml/` pipeline, bundle, MLflow, `docs/MODEL_CARD.md` | Split report, baseline vs final, test metrics with CIs, random-split gap, ablations, fairness table, 5 example claims with reasons |
| M2 | Compose (db, scorer, api, worker, seed), migrations, seeding, simulator | 10 sample claims (all fields), counts per tier, proof of label isolation (role check, route canary, description test) |
| M3 | API, auth, lifecycle, worker (scoring and briefs), tests | No stop requested (I'll summarise in M4) |
| M4 | Queue and workspace | Playwright screenshots |
| M5 | File a claim, team overview, model page, audit view, smoke test, CI, README, ROADMAP | Summary: done, test results, known gaps, what Render needs |

---

## 12. Risks

| # | Risk | Mitigation |
|---|---|---|
| R1 | **The label isn't stable over time:** quarterly fraud rate ranges from 1.4% to 9.8%, and 1997 filings have 0 fraud (label lag) | Report it in the model card. Use bootstrap CIs everywhere. Don't over-read small differences. Rolling-origin evaluation is the fallback (§1.4) |
| R2 | Small positive counts (128 in validation, 138 in test) | A stop rule before evaluation, paired bootstrap for comparisons, ablation differences under about 0.03 called noise |
| R3 | Filed dates are approximate (no consistent calendar convention) | A documented rule, clipped gaps, and the gap feature described as approximate |
| R4 | Validation is used for tuning, model choice, calibration and thresholds, so validation metrics are optimistic | The headline numbers are test-only, and the model card says so |
| R5 | The guideline docs contradict the data, and two "mandatory" rules match about 97% of claims | §8, Q3, and base rates shown on every red flag |
| R6 | Train/serve skew for new claims (features unknown at filing) | §6.3 provenance, no defaults, Q2 |
| R7 | Proxies for protected attributes (Utility ≈ male), and tiny fairness groups | Proxy check, "too small to judge" labels, and a limitations section |
| R8 | LLM output varies between runs, can refuse, and costs money on a public demo | Prompt-hash cache, template fallback, `DEMO_MODE` rate limits, and `LLM_PROVIDER=template` for public hosting |
| R9 | Queue ages drift as real time passes after seeding | A `make reseed` that re-anchors dates. M5 covers a nightly reseed for a hosted demo |
| R10 | Managed Postgres may not allow extra roles (database-level label isolation) | Checked in M5. The fallback is isolation in code and tests (still enforced by the route canary test) |
| R11 | Image size from the ONNX embedding model, and ML wheels | A slim scorer image (no shap, no sklearn at runtime); the embedding model only in the worker |
| R12 | The Python `.gitignore` template's `lib/` would have hidden `apps/web/src/lib` | Fixed in the first commit (anchored to the root) |

---

## 13. Open questions (each has a default I'll use unless you say otherwise)

- **Q1: Should `Age` be a model input?** *Overridden on 2026-12-10 after the M1 fairness review: Age is out of the model and kept only for the fairness audit. Its effect was jagged noise, "age not recorded" was heavily over-referred, and age-based reasons can't be defended. The rule below would have kept it (removing it cost 0.022 fold PR-AUC).* The brief doesn't exclude it, but showing "Policyholder is under 25" as a reason is uncomfortable, and age is protected in some places.
  - *Default:* keep it, with "not recorded" as its own state, and run ablation A3. If dropping Age costs less than 0.01 validation PR-AUC, drop it and use Age for the fairness audit only.
- **Q2: What about inputs a claimant can't know at filing?**
  - *Default for `NumberOfSuppliments`:* drop it, since it is added after filing. A4 will show what that costs.
  - *Default for `Fault`:* the form asks "Who caused the accident? Me / the other driver / not sure". "Not sure" scores as policyholder at fault (the cautious choice), marks the score as provisional, and lets the adjuster correct fault, which rescores the claim.
- **Q3: Should the guideline copies be corrected?**
  - *Default:* verbatim copy, then a reviewed revision with a changelog (§8). The demographics section is not retrievable.
- **Q4: What should "today" be for the date shift?** If the newest test claim (filed 1997-11-05) lands on the seed date, about 600 of the 691 incoming claims are 10–12 months old and almost the whole queue is overdue.
  - *Default:* shift by whole weeks so that the 97.5th percentile of test filed dates (1997-01-15) lands on the seed date. The incoming queue then runs from 0 to about 9 weeks old.
  - The 56 later claims (late filings for 1996 accidents) are held back and released by a worker "arrivals" job a few per hour, each keeping its own accident-to-filing gap. All 2,304 still count toward the verification.
- **Q5: Should the model refuse to score a claim with missing policy data?**
  - *Default:* yes. It returns a clear "can't score: missing X" state rather than guessing.
- **Q6: Should the seed include colleagues without logins, so workload per person is meaningful?**
  - *Default:* yes: 4 adjusters, 2 investigators and 1 supervisor, of whom 3 can log in as demo users.
- **Q7: Where should `.env` live?** Yours is at `data/.env`.
  - *Default:* load the root `.env` first, then fall back to `data/.env`. Moving it to the root is cleaner, because Compose reads that location by itself.
- **Q8: Can an adjuster approve a High-tier claim?**
  - *Default:* yes, because a human decides, but it needs an extra confirmation and is counted on the team overview. The alternative is to allow it only for SIU or a supervisor.
- **Q9: Should the final model be refit on train + validation?**
  - *Default:* no (§4.4).
- **Q10: What source should seeded claims show?**
  - *Default:* a synthetic web/phone mix, independent of the label and documented as synthetic. The alternative is to show them all as `import`.
