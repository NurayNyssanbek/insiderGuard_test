# Progress log

## Pre-defense 1 (December 2026)

- Data pipeline rebuilt from the raw CERT r5.2 logs (21 user-day features, labels from `answers/`),
  replacing the earlier preprocessed feature table, so every number is reproducible from code.
- Personal 30-day baseline with cold start; leakage tests (future days, training-only statistics).
- Six detectors + hybrid; budget-aware evaluation with 5 seeds and bootstrap CIs; explanation match rate.
- Daily replay export and the analyst console (FastAPI, 6 screens, verdicts).

Open: run on r5.2 in Colab and update report sections 1.5, 4.3, 4.6, 6.10 with the new numbers.
