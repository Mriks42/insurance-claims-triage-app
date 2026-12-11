# Changes to the guideline documents

The documents were copied verbatim from the capstone (see git history). The edits below bring them in line with the claims data this app uses, and with the product rule that the model only ranks claims and never decides. Each edit lists the evidence. Fraud rates are from the full Kaggle dataset (15,420 claims).

## fraud_red_flags.md
- **1.2 Claim timing.** Removed "same-week filing suggests premeditation" and the weekend/weekday indicators. Claims filed within a week of the accident are the *lowest*-risk group (4.9% fraud against about 7.5–8% for later filings), and day-of-week fields are excluded from the model because they carry no stable signal (docs/MODEL_CARD.md, ablations; docs/LEAKAGE_AUDIT.md).
- **1.3 Documentation.** "No police report and no witness means automatic SIU escalation" would apply to 96.9% of claims. It is now a weighting factor, not an automatic trigger.
- **2.1 Vehicle category.** Sport vehicles have the *lowest* fraud rate (1.6%), not an elevated one; utility vehicles have the highest (11.3%), and sedans 8.2%. 93% of sport-vehicle policies are liability-only.
- **2.2 Policy type.** Liability-only cover has the *lowest* fraud rate (0.7%), not the highest; all perils has 10.2% and collision 7.3%.
- **Section 3 (age, marital status).** Kept for reference, marked "not used for triage", and excluded from retrieval for briefs. The model does not use age, sex or marital status.

## staged_accident_patterns.md
- **2.1, 2.3, 2.5 schemes.** Removed "sport vehicle", "weekend timing" and "same-day / same-week filing" as indicators, for the reasons above.
- **3.1, 3.2.** "Mandatory escalation" and "automatic routing to SIU regardless of the score" are now a "closer review" and a strengthening factor. Policyholder at fault with no police report describes 71% of claims.
- **3.3 Timing.** "Zero-day gap is a mandatory SIU trigger" removed (see 1.2 above).
- **3.4 Vehicle and policy configuration.** "Liability-only on a sport vehicle is the highest-risk configuration" is contradicted by the data (one such claim in the dataset, not fraud).
- **3.6 Address change.** The three-factor combination remains a strong red flag, but referral is the adjuster's decision, not mandatory.

## policy_coverage_standards.md
- **2.3.** "Mandatory SIU review" for claims within 7 days of inception is now a "close review". People decide referrals.

## triage_procedures.md
- **1.1.** The tiers rank claims; the Low tier is approved by an adjuster, not by an automated workflow.
- **1.2.** Replaced the probability cut-offs (0.50 / 0.30 / 0.10) with the tier and percentile the app shows. The app never shows a probability, and calibrated scores rarely exceed 0.5.
- **2.1.** "Must be referred" is now "consider referring", and "risk score exceeds the SIU threshold" is now "the claim is in the High tier".
