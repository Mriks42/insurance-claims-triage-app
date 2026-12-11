"""Outcome simulator (SIMULATED decisions for past claims, from ground truth with noise).

Usually run by the seed. Standalone: `docker compose run --rm seed python infra/scripts/simulate_outcomes.py`
Needs TRUTH_DATABASE_URL (the only role that can read labels). Idempotent.
"""

from triage_seed.simulate import main

if __name__ == "__main__":
    main()
