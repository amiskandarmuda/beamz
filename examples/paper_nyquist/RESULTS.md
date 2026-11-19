# Executed S2 reconstruction results

See [PROVENANCE.md](PROVENANCE.md) for published settings and explicit reconstruction choices.

The 10 nm run selected 14,007 steps (70.035 a/c); final decay ratio: 4.37e-8.
All methods give F=0.2175284159 in a/c time units.

| Method | Gradient error against AD | Retained design-field bytes |
|---|---:|---:|
| autodiff, M=1, increment | 0.0000000% | not measured |
| time_adjoint, M=1, increment | 0.0015704% | 589470588 |
| time_adjoint, M=24, increment | 0.0016019% | 24577056 |
| time_adjoint, M=24, field | 0.0016768% | 24577056 |

Two central directional differences (steps 0.02, 0.01) give sampled-adjoint relative errors between 1.17e-6 and 1.55e-5. The random direction is scaled for feasible control perturbations. These checks validate this discretized reconstruction, not continuum convergence or the authors' unknown initial design.

Retained-field storage drops 23.98×; this is not whole-process peak memory. First-call timings include compilation and cannot establish the paper's runtime speedup. The optional PyMeep control has not been run.
