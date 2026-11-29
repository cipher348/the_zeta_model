# Formal Verification (Lean 4)

Formalized properties of the switch ensembles and drift predictor models.

## How to verify locally
1. Install Lean 4 (`elan`)
2. Fetch precompiled Mathlib cache:
   ```bash
   lake exe cache get
   ```
3. Build and verify proofs:
   ```bash
   lake build
   ```
