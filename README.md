# mdmean

Statistical analysis of molecular-dynamics (MD) time series. `mdmean` automatically
detects the equilibration cutoff, estimates the integrated autocorrelation time, and
reports the production-region mean with a **correlation-corrected** standard error of the
mean (SEM).

The key idea: successive MD samples are correlated, so a naive `σ/√N` underestimates the
true uncertainty. `mdmean` instead uses the effective sample size `N_eff = N / τ_int`,
giving `SEM = σ/√N_eff = σ·√(τ_int/N)`.

## Method

1. **Autocorrelation** — normalized autocorrelation `C(k)` computed via a zero-padded FFT
   (Wiener–Khinchin), so it is the true *linear* (non-circular) correlation.
2. **Integrated autocorrelation time** — `τ_int = 1 + 2·Σ C(k)`, summed up to the first
   negative `C(k)` (standard truncation that avoids accumulating tail noise).
3. **Equilibration detection** — scans candidate cutoffs `t0` and picks the one that
   maximizes the effective sample size `N_eff = (N − t0) / τ_int`, automatically locating
   the end of burn-in.
4. **Statistics** — on the production region `data[t0:]`: mean, `τ_int`, `N_eff`, and the
   corrected `SEM`.

## Usage

```bash
python mdmean.py
```

Reads `series.dat` (one value per line) and writes:

- `summary.txt` — text report (t0, production length, τ_int, N_eff, mean, SEM)
- `timeseries_equilibration.png` — raw series with the t0 marker, mean line, SEM band, and τ_int bar
- `autocorrelation.png` — `C(k)` with the truncation lag `k_max`

> **Note:** the input filename `series.dat` is currently hardcoded in `mdmean.py`.

### Example output

```
===== MD MEAN ANALYSIS =====
Equilibration t0           = 0
Production length          = 20000
Integrated tau_int         = 186.166960
Effective sample size Neff = 107.430
Mean (production)          = -1.010372
SEM                        = 0.068661
```

![Time series with equilibration detection](timeseries_equilibration.png)
![Autocorrelation function](autocorrelation.png)

## Validation

`generate_timeseries.py` produces a synthetic AR(1) process (`φ=0.99`, `μ=−1.0`), whose
integrated autocorrelation time is known analytically: `τ_int = (1+φ)/(1−φ) = 199.6`.
Running `mdmean` on this series recovers `τ_int ≈ 186`, well within the expected
estimator uncertainty at this sample size (`N_eff ≈ 107`).

```bash
python generate_timeseries.py   # writes series_known_tau.dat
# rename/copy to series.dat to analyze it, since the input name is hardcoded
```

## Requirements

- Python 3
- `numpy`
- `matplotlib`

```bash
pip install numpy matplotlib
```
