# Meep cross-solver verification

Actual PyMeep 1.35.1 was run with the exported binary cell geometry, source samples, 10 nm resolution, matched timestep, 0.7 µm surrounding PML, and the same air-only incident reference. No density re-optimization or MaterialGrid resampling was used.

| Wavelength | BeamZ | Meep, common bounds | Meep, own minima |
|---|---:|---:|---:|
| 500 nm | 78.132% | 77.427% | 77.495% |
| 550 nm | 74.205% | 73.914% | 73.914% |
| 600 nm | 66.011% | 65.408% | 65.433% |
| 650 nm | 61.691% | 61.396% | 61.321% |
| 700 nm | 61.229% | 61.786% | 57.934% |

Across all 41 wavelengths, maximum difference with identical integration bounds is **0.799 percentage points**; RMS difference is 0.471 points. Maximum normalized-profile relative L2 error is 2.008%. The raw point-integral relative difference is 0.604%.

Doubling Meep duration to 12,000 steps changes efficiencies with the same integration bounds by at most 0.00592 percentage points. The stated acceptance checks (1 point in common-bound efficiency, 3% profile error, 0.05 point duration change) passed: True.

**Metric sensitivity:** independent first-minimum selection differs by up to 3.295 points, especially near the red-edge shoulder. Common-bound agreement does not erase this sensitivity: both curves and aperture widths are reported. Meep uses its native PML and geometric subpixel averaging; BeamZ uses CPML and cell-to-Yee averaging. These are forward-solver checks, not an independent Meep gradient check or reproduction of the authors' unpublished numerical design.
