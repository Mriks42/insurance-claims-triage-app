#!/bin/bash
# Runs once, when the database volume is first created.
# - triage_app:   used by the API, worker and scorer; no access to the truth schema (labels)
# - triage_truth: used only by the seed and the outcome simulator; can read/write truth.ground_truth
# - triage_test:  a separate database for the test suite
set -euo pipefail
psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" <<EOSQL
CREATE ROLE triage_app LOGIN PASSWORD '${APP_DB_PASSWORD}';
CREATE ROLE triage_truth LOGIN PASSWORD '${TRUTH_DB_PASSWORD}';
GRANT CONNECT ON DATABASE ${POSTGRES_DB} TO triage_app, triage_truth;
CREATE DATABASE triage_test OWNER ${POSTGRES_USER};
GRANT CONNECT ON DATABASE triage_test TO triage_app, triage_truth;
EOSQL
