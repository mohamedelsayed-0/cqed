# Cavity-QED Disorder & Parameter Identifiability Benchmark

Starter numerical benchmark exploring emitter inhomogeneity and parameter identifiability in a single-cavity + M-emitter model under measurement noise, inspired by arXiv:2611.00620 (Discovering Models for Experimental Quantum Systems with Agentic AI).

## Key Takeaways
- Above detuning disorder scale ~1.25, a homogeneous-emitter model's spectral fit error jumps sharply with high variance, whereas an inhomogeneous fit keeps low MSE.
- Low spectral MSE does not guarantee recovery of individual emitter couplings when measurement noise or disorder is non-negligible.

## Run
Run `python3 benchmark_disorder.py` to generate `plots/identifiability_sweep.png` and `plots/spectrum_fit_example.png`.

## Caveats
Uses a simplified weak-drive linearized cavity-QED observable; does not yet model saturation, multi-observable/time-resolved measurements, or experimental datasets.
