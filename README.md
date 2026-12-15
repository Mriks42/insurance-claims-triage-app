# Insurance Claims Triage App

A fraud-triage workspace for an auto insurer's claims team. Each new claim is scored by a fraud model trained for this project, explained in plain English, and given an investigation brief that Claude writes from the claim file and the insurer's fraud guidelines. Adjusters, SIU investigators and supervisors then work the claim through a queue with role-based actions and a full audit trail.

**The model ranks claims for attention. It never decides one:** a person reviews and signs every decision.

![Claim workspace](docs/screenshots/02-workspace-adjuster.png)

## What it does

- **Claims queue.** Each role sees its own queue (unassigned claims and the user's own for adjusters, the SIU lane for investigators, all open claims for supervisors), riskiest first. Every claim shows its tier (High, Medium, Low), a percentile ("higher risk than 97% of claims") and its top two reasons. No probabilities or model jargon appear in the queue or the workspace.
- **Claim workspace.**
  - The incident, the policy and a timeline.
  - The three facts that pushed the score up.
  - An **investigation facts panel** computed straight from the database, with no AI: time from policy start to accident, red flags from the guidelines and how often each applies, and the most similar decided claims.
  - The **investigation brief**, whose citations open the guideline passage they cite.
- **Lifecycle.** Assign, request information, refer to SIU, approve, deny as fraud, or close for insufficient information. The API enforces the same rules for each role that the UI shows. Approving a High-tier claim needs an explicit confirmation, a decision needs a written reason, and concurrent edits are caught.
- **File a claim.** A claim filed against an existing policy is scored and briefed within seconds (about 8 s in testing), then joins the queue. An intake service token allows the same thing from another system.
- **Team overview, model page, audit log** (supervisor only):
  - **Team overview:** workload, ageing, deadlines and confirmed-fraud rates, taken from decisions and never from the model.
  - **Model page:** test results in plain words, with fairness checks.
  - **Audit log:** an append-only record of every sign-in, view, change, decision and brief.

| Queue | Team overview | Model |
|---|---|---|
| ![Queue](docs/screenshots/01-queue-adjuster.png) | ![Team overview](docs/screenshots/10-team-overview.png) | ![Model page](docs/screenshots/11-model-page.png) |

More screenshots are in [docs/screenshots](docs/screenshots/).

## Architecture

```mermaid
flowchart LR
    B[Browser] --> WEB["web<br/>React + nginx"]
    WEB -- /api --> API["api<br/>FastAPI"]
    API --> DB[("Postgres 16<br/>+ pgvector")]
    WK["worker"] -- "jobs: SKIP LOCKED,<br/>LISTEN/NOTIFY" --> DB
    WK -- score --> SC["scorer<br/>loads the model"]
    API -- model summary --> SC
    WK -- brief --> CL["Claude API"]
    SEED["seed<br/>one-shot"] --> DB
    SEED --> SC
    SEED -- descriptions --> CL
    ML["ml/<br/>training"] -- versioned bundle --> SC
```

What happens when a claim is filed:

1. The **api** stores the claim and queues a `score_claim` job in Postgres. There's no Redis: the job table uses `SELECT … FOR UPDATE SKIP LOCKED` and LISTEN/NOTIFY.
2. The **worker** sends the claim's model inputs to the **scorer**, the only service that loads the model. The scorer returns the tier, the percentile and reasons from exact TreeSHAP contributions.
3. The worker retrieves the most relevant guideline passages with pgvector, and Claude writes a brief that cites them. Citations Claude didn't receive are dropped.
4. Work someone is waiting for runs first: job priority puts a just-filed claim or an opened brief ahead of background work.

Labels are walled off in the database: the fraud labels live in a separate `truth` schema that the app's database role cannot read. A test also walks every API route to check that no response carries a label.

| Part | Stack |
|---|---|
| Frontend | React 19, TypeScript, Vite, Tailwind, TanStack Query and Table, React Router, react-markdown (dollar amounts stay literal) |
| Backend | FastAPI, SQLAlchemy 2, Alembic, Pydantic v2, JWT with role-based permissions |
| Data and jobs | Postgres 16 with pgvector; a Postgres job table and a worker |
| Model | pandas, Pandera, scikit-learn, XGBoost, LightGBM, Optuna, SHAP, MLflow |
| LLM | Claude (`claude-haiku-5-5` by default) via the official `anthropic` SDK, with a template fallback when no key is set |

## Run it

You need Docker, and the source data: `fraud_oracle.csv` from Kaggle's *Vehicle Insurance Claim Fraud Detection* dataset. It isn't committed, so download it into `data/`.

```bash
cp .env.example .env        # optional: add ANTHROPIC_API_KEY, set JWT_SECRET
docker compose up --build   # builds, migrates, seeds once, starts everything
```

Open http://localhost:8080 and choose **Try the demo**, then pick a role:

| Role | Demo user | Can |
|---|---|---|
| Adjuster | Dana Reyes | Work the queue, approve, request info, refer to SIU, file claims |
| SIU investigator | Sam Okafor | Investigate referred claims and decide them |
| Supervisor | Priya Natarajan | See everything, reassign, team overview, model page, audit log |

Without an API key, descriptions and briefs come from deterministic templates and the app works the same. With a key, the first seed writes about 2,300 descriptions and 640 briefs; at Haiku 5.5 prices that measured at about $0.75. Descriptions are cached, so reseeding doesn't regenerate them.

| Command | What it does |
|---|---|
| `make reseed` | Empty the database and seed it again |
| `make train` | Retrain the model and rewrite the bundle and the model card (needs the dataset) |
| `make test` | All Python tests (needs `docker compose up -d db`) |
| `make lint`, `make typecheck` | ruff and mypy across the repo |
| `make web-check` | Web: type-check, lint, unit tests, production build |
| `make e2e` | Playwright smoke test and screenshots against the running stack |

## Results

The model is XGBoost on 17 inputs from the claim and the policy. Adding the guidelines' red-flag indicators as inputs made no difference on the time folds, so they were left out. It was trained on claims from 1994 to mid-1996 and tested on the 2,304 later claims it never saw (June 1996 to November 1997, 6.0% confirmed fraud). The full numbers are in the [model card](docs/MODEL_CARD.md).

| On the test claims | Result |
|---|---|
| High tier (2.5% of claims) | 24.6% fraud, **4.1×** the average; catches 10% of all fraud |
| High + Medium (15% of claims) | catches **43.5%** of all fraud |
| PR-AUC (guessing scores 0.06) | **0.191** (95% CI 0.145–0.250); ROC-AUC 0.810 |
| Logistic-regression baseline | 0.145; the lead (+0.045, CI −0.005 to +0.095) is **not proven** on the test claims, though it is clear across the four time folds (+0.071, CI +0.032 to +0.111) |
| Same setup on a random split | 0.236 ± 0.031, which overstates it; hence the time split |

How it was evaluated:
- **Splits by time,** not at random, because the model's real job is to score future claims.
- **Tuning on rolling time folds only.** A change was adopted only if its paired bootstrap interval was above zero.
- **Every look at the test period is logged:** four in total, including one by mistake, which is recorded ([`ml/test_evaluations.json`](ml/test_evaluations.json)).
- **A [leakage audit](docs/LEAKAGE_AUDIT.md)** found that related claims sit together in the file and that calendar fields carry that leak. This model's inputs hold up when related claims are kept apart.

**Limits, plainly:**
- About 3 in 4 High-tier claims are not fraud.
- 56.5% of fraud lands in Low.
- The data's coarse bands and missing signals (claim text, photos, repair estimates, links between people) cap what any method can do here.

**Fairness:** referral to SIU fails the four-fifths rule on age band (lowest-to-highest ratio 0.57) and passes on sex (0.87) and marital status (0.87). Age was removed as an input on fairness grounds; the remaining gap comes through other inputs that go with age, and the model card reports it.

## Data: what's real, what's synthetic

This matters for reading the demo, so it's spelled out.

- **Real:** the claims come from a public dataset of US auto insurance claims from 1994–96 (`fraud_oracle.csv`). The model was trained and tested only on that data, and every model input is the recorded value: fault, policy type, vehicle category, age band, price band, past-claims band, the band of time from policy start to accident, and so on.
- **The demo shows the test-period claims,** the 2,304 the model never trained on, turned into a live queue:
  - **Dates shifted to the present by whole weeks.** Accident and filing dates are rebuilt from the data's year, month, week-of-month and weekday fields, so their weekdays and the gap between them stay as recorded. The model sees only gaps and bands, so its scores are unchanged.
  - **Exact values generated inside the recorded bands.** The data stores ranges, so the policy start date, address-change date, past-claim count and vehicle value are drawn inside the recorded band. The data has no claim amount; the amount shown is generated from the vehicle value. A fact such as "accident 1,303 days after the policy started" is consistent with the data's "more than 30 days" but the exact number is generated.
  - **Synthetic people and places:** names, addresses, phone numbers (from the fictional 555-01xx range) and cities are generated.
  - **Vehicles exactly as the data records them:** "Pontiac sedan, 3 years old, valued $20,000 to $29,000". The data has no model names, so none are invented. Defunct brands such as Pontiac appear as recorded.
  - **Claim descriptions written by Claude from the claim's fields only,** labelled as such in the app. The prompt never contains the fraud label, and a test checks this.
- **Simulated history:** the oldest 70% of those claims are shown as already decided. Their outcomes were simulated from the dataset's fraud labels, with realistic handling times, by a separate role with access to the labels. Each one is marked **Simulated** in the app. The newest 30% form the open queue and carry no outcome at all.
- **Not shown anywhere:** the fraud labels of open claims, raw scores or probabilities.

## What a real insurer would need

This is a working prototype of the whole workflow, not a product an insurer could switch on as it stands. A real deployment needs:

1. **Its own model.** Retrain on the insurer's own decided claims, using the same pipeline and the same time-split protocol. Then run it in **shadow mode** (scoring without affecting anyone's work) before it orders a real queue.
2. **Integrations:** a feed of new claims into the intake API (the service token exists) and a feed of policies.
3. **Accounts:** company single sign-on, user administration and password reset.
4. **Governance:**
   - hosting, data retention, and approval to send claim facts to Claude (names and demographics are already kept out of briefs, and a test checks this)
   - periodic fairness review
   - a random audit sample of low-ranked claims, so the model keeps learning about fraud it doesn't flag

Later ideas, including voice intake, are in [docs/ROADMAP.md](docs/ROADMAP.md).

## Deploying to Render (not yet done)

The stack maps onto Render, but it hasn't been deployed there yet. What it would take:

| Piece | On Render |
|---|---|
| Postgres | A Render Postgres database with the `vector` extension. If extra login roles can't be created, the migrations skip the grants, and the app and the labels then share one role: the database-level isolation of labels is lost, so seed without the truth role or restrict it another way |
| `scorer`, `api` | Docker web services from `infra/docker/python.Dockerfile` (`PACKAGE=triage-scorer` / `triage-api`); the API runs `alembic upgrade head` as its pre-deploy command |
| `worker` | A background worker (paid plans) from the same Dockerfile (`PACKAGE=triage-worker`) |
| `web` | A static site from `apps/web` (`npm run build`, publish `dist`) with two rewrite rules: `/api/*` → the API service, and `/*` → `/index.html`; nginx isn't needed there |
| Secrets | `JWT_SECRET`, `ANTHROPIC_API_KEY`, database passwords; `DEMO_MODE=true` keeps the demo sign-in |
| Seed | Once, from a machine that has the dataset: run the seed locally against the Render database URL, with a local scorer (same model bundle) |

## Repository layout

```
ml/                   training pipeline, model bundles (ml/artifacts), test log
packages/model_runtime  loads a bundle, encodes inputs, computes reasons
packages/core         settings, database models, job queue, lifecycle, facts, briefs, LLM client
apps/scorer           the only service that loads the model
apps/api              FastAPI app and Alembic migrations
apps/worker           job worker: scoring, briefs, guideline embeddings
apps/web              React app, unit tests, Playwright tests
infra/                docker compose, Dockerfiles, Postgres roles, seed pipeline
docs/                 plan, model card, leakage audit, fraud guidelines, roadmap, screenshots
```

## Tests

- **Python: 137 tests.**
  - The model: data validation, time folds, calibration, the bundle round-trip.
  - The scorer, the lifecycle and permission rules, and the audit trail.
  - Label isolation, at the database-role level and on every API route.
  - Job claiming under concurrency.
  - Briefs: citation checks and inputs free of identity and labels.
  - Seed determinism.
- **Web:** unit tests (badges, risk panel, brief rendering including literal `$`, the decision dialog, the model page, dates).
- **End to end:** a Playwright smoke test in which an adjuster refers the top claim to SIU, an investigator denies it as fraud, and the supervisor sees it on the team overview.
- **CI:** [GitHub Actions](.github/workflows/ci.yml) runs lint, types and the Python tests against a real pgvector Postgres, plus the web checks and the Docker image builds. The end-to-end test needs the seeded stack, so it runs locally (`make e2e`).

## Documents

- [docs/PLAN.md](docs/PLAN.md): the plan, the decisions and why
- [docs/MODEL_CARD.md](docs/MODEL_CARD.md): data, protocol, results, fairness, explanations
- [docs/LEAKAGE_AUDIT.md](docs/LEAKAGE_AUDIT.md): the PolicyNumber and related-claims audit
- [docs/fraud_guidelines/](docs/fraud_guidelines/): the guideline documents that briefs cite
- [docs/ROADMAP.md](docs/ROADMAP.md): voice intake and other next steps
