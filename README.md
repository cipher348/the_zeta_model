# The Zeta Model - List of Publications  
**'Numeric and analytic research regarding the Riemann Zeta Function'**  
[![DOI](https://img.shields.io/badge/DOI-10.5281/zenodo.23976226-blue)](https://doi.org/10.5281/zenodo.23976226)  

---
<br />
<br />
<br />

## Gamma Phase

# A Quantile-Based Regression Framework for Physical Measurements with Calibrated Prediction Intervals

[![DOI](https://img.shields.io/badge/DOI-10.5281/zenodo.21397331-blue)](https://doi.org/10.5281/zenodo.21397331) [![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

The methodological framework presents a fully documented, quantile-based regression framework for constructing calibrated, state
dependent prediction intervals from structured measurement data derived from the non-trivial zeros of the Riemann zeta function. This
working paper focuses exclusively on methodological development, reproducibility, bootstrap validation, and deployment, while predictive
applications and theoretical interpretation are intentionally reserved for subsequent stages of the project.

[SOURCE](./src/framework/)

<br />
<br />

## Beta Phase

# A Causal Drift Predictor for Relative Phase Dynamics

[![DOI](https://img.shields.io/badge/DOI-10.5281/zenodo.22823985-blue)](https://doi.org/10.5281/zenodo.22823985) [![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

Beta Phase, Part I of The Zeta Model presents a causal drift predictor for relative phase dynamics within the Radiale Zahlenräume
framework. Using only information available up to each forecast anchor, an Extended Kalman Filter estimates the local phase and
frequency state and projects the relative phase forward. Across the dense anchor geometry, the predictor consistently outperforms a
frozen-phase baseline from the first tested horizon with a fully positive moving-block confidence interval onward, with the forecast
advantage increasing toward the longest tested horizon. The paper focuses on causal information boundaries, baseline comparison,
reproducibility, and transparent treatment of bootstrap limitations. Beta Part I establishes the dynamical predictor layer; Beta Part II
will address the transition toward a structural predictor of the zeta sequence.

[SOURCE](./src/drift_predictor/)

# Conditioned Harmonic Geometry of Switch Ensembles

[![DOI](https://img.shields.io/badge/DOI-10.5281/zenodo.23599324-blue)](https://doi.org/10.5281/zenodo.23599324) [![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

Several independent tests support a geometric interpretation at the ensemble level. Macro-scale switch organization is reproduced by
conditioned harmonic constructions without introducing an additional orbit-history term. In particular, adjacent-switch depletion and
redistribution toward larger jumps persist under independent detection and convention checks, while a previously apparent low-tier
boundary anomaly is resolved analytically.
The paper also reports negative predictive bridge tests. Simple local-state models do not establish a specific causal mapping from the
previously forecastable internal phase dynamics of Beta Phase Part I to future switch classes or switch-ensemble observables. A
subsequent sampling audit further shows that the fixed dynamical representation loses reliable per-zero resolution as its effective
samples-per-cycle approach the Nyquist limit. The conditional defect distribution remains structured at the ensemble level but broadens
and becomes asymmetric near the sampling boundary.

[SOURCE](./src/switch_ensembles/)

<br />
<br />

## Alpha Phase

+++upcoming+++

<br />
<br />

---

## Formal Verification (Lean 4)

Selected mathematical structures and consistency properties of this repository have been formally verified using [Lean 4](https://lean-lang.org) and `mathlib`.

* **Drift Predictor (`lean/LeanMathe/DriftPredictor.lean`)** — Formalizes the Duffing oscillator dynamics with the fixed model parameters, proves energy non-negativity and damping dissipation, and verifies horizon additivity for the causal predictors (`PERSIST`, `TREND`). ([Verification Log](lean/logs/DriftPredictor.log))
* **Switch Ensembles (`lean/LeanMathe/ZetaSwitchTest.lean`)** — Formalizes the partial Dirichlet-sum walk $P_k(t)$ and proves the exact geometric closed-form identity for the dyadic ladder $L_{\mathrm{pred}}(M, \phi)$. ([Verification Log](lean/logs/ZetaSwitchTest.log))

See [`lean/README.md`](lean/README.md) for instructions on how to reproduce the formal verification locally.

---

<br />
<br />

**The Zeta Model is part of the non-profit 5D-QRT research branch.**

Note: It does not instrumentalize prime gaps.

<br />

Project Philosophy: 'It's not about testing what we know, but what we don't know'

05 Nov 2026, 10:39

<br />

## Contributors and collaborative AI

[Kai5](https://orcid.org/0009-0001-6193-032X) & Cipher, Lumo

<br />
<br />

## References

This project uses the Odlyzko Zeta Tables:

  Odlyzko, A. M. (1987–2001). *Tables of zeros of the Riemann zeta function*. University of Minnesota.  
  Available here: [https://www-users.cse.umn.edu/~odlyzko/zeta_tables/index.html](https://www-users.cse.umn.edu/~odlyzko/zeta_tables/index.html)



