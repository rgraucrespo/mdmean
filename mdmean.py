import numpy as np
import matplotlib.pyplot as plt
from numpy.fft import fft, ifft

# ==========================================================
# 1. Load data
# ==========================================================
data = np.loadtxt("series.dat")


# ==========================================================
# 2. Fast FFT autocorrelation
# ==========================================================
def autocorrelation_fft(x):
    """Compute normalized autocorrelation using FFT (fast)."""
    x = x - np.mean(x)
    N = len(x)
    f = fft(x, n=2*N)
    acf = ifft(f * np.conjugate(f))[:N].real
    acf /= acf[0]  # normalize
    return acf


def integrated_autocorr_time(corr):
    """
    Integrated autocorrelation time:
    tau = 1 + 2 sum_{k>0} C(k), truncated at the first negative C(k).
    Returns (tau, kmax) where kmax is that truncation lag.
    """
    # First lag where C(k) < 0. corr[0] is the (positive) normalization,
    # so argmax==0 means "no negative lag found" -> sum the whole array.
    first_neg = int(np.argmax(corr < 0))
    kmax = first_neg if first_neg > 0 else len(corr)
    tau = 1.0 + 2.0 * np.sum(corr[1:kmax])
    return tau, kmax


# ==========================================================
# 3. Automatic equilibration detection
# ==========================================================
def detect_equilibration(series):
    """
    Find t0 that maximizes N_eff = (N - t0) / tau_int.

    Returns (best_t0, best_Neff, best_corr) where best_corr is the
    autocorrelation of series[best_t0:], so the caller can reuse it
    instead of recomputing the FFT.
    """
    N = len(series)
    best_t0 = 0
    best_Neff = 0.0
    best_corr = None

    # check t0 values spaced at least 5 steps apart for speed
    for t0 in range(0, N//2, 5):
        truncated = series[t0:]
        corr = autocorrelation_fft(truncated)
        tau, _ = integrated_autocorr_time(corr)
        Neff = len(truncated) / tau
        if Neff > best_Neff:
            best_Neff = Neff
            best_t0 = t0
            best_corr = corr

    return best_t0, best_Neff, best_corr


# ==========================================================
# 4. Apply equilibration detection
# ==========================================================
t0, Neff_guess, corr_prod = detect_equilibration(data)
production = data[t0:]


# ==========================================================
# 5. Compute statistics on production region
# ==========================================================
# Reuse corr_prod (= autocorrelation of production) from the scan.
sigma = np.std(production, ddof=1)
tau_int, kmax = integrated_autocorr_time(corr_prod)
Neff = len(production) / tau_int
mean_prod = np.mean(production)
SEM = sigma / np.sqrt(Neff)


# ==========================================================
# 6. Save results to summary.txt
# ==========================================================
with open("summary.txt", "w") as f:
    f.write("===== MD MEAN ANALYSIS =====\n")
    f.write(f"Equilibration t0           = {t0}\n")
    f.write(f"Production length          = {len(production)}\n")
    f.write(f"Integrated tau_int         = {tau_int:.6f}\n")
    f.write(f"Effective sample size Neff = {Neff:.3f}\n")
    f.write(f"Mean (production)          = {mean_prod:.6f}\n")
    f.write(f"SEM                        = {SEM:.6f}\n")

print(open("summary.txt").read())


# ==========================================================
# 7. Save PLOTS as files — no plt.show()
# ==========================================================

# --- Time series with equilibration mark, mean, SEM, tau_int ---
plt.figure(figsize=(12, 5))

# Plot raw data
plt.plot(data, lw=1, label="Data")

# Mark equilibration point
plt.axvline(t0, color='red', ls='--', lw=1.5, label=f"t0 = {t0}")

# Horizontal mean line (production only)
plt.axhline(mean_prod, color='blue', ls='-', lw=1.8)
plt.text(
    0.02 * len(data), mean_prod,
    f"Mean = {mean_prod:.4f}",
    color='blue', fontsize=10, va='bottom'
)

# SEM shaded region
plt.fill_between(
    np.arange(len(data)),
    mean_prod - SEM,
    mean_prod + SEM,
    color='gray', alpha=0.25, label=f"SEM = {SEM:.4f}"
)

# Show tau_int as a horizontal bar with arbitrary origin
y_tau = mean_prod + 2 * sigma    # place it safely above the data
x0_tau = int(0.7 * len(data))    # place it near the right side
plt.hlines(y_tau, x0_tau, x0_tau + tau_int, color='green', lw=3)
plt.text(
    x0_tau, y_tau,
    f"τ_int = {tau_int:.1f}",
    color='green', fontsize=10, va='bottom'
)

plt.title("Time Series with Equilibration Detection, Mean, SEM, and τ_int")
plt.xlabel("Time step")
plt.ylabel("Value")
plt.legend()
plt.tight_layout()
plt.savefig("timeseries_equilibration.png", dpi=200)
plt.close()

# --- Autocorrelation function with truncation marker ---
plt.figure(figsize=(12, 4))

# Compute C(k) only once above, so reuse corr_prod
plt.plot(corr_prod[:500], lw=1.5, label="C(k)")

# Horizontal line at C(k) = 0
plt.axhline(0, color='black', lw=1, ls='--', label="C(k) = 0")

# Vertical line at kmax (truncation lag, reused from step 5)
plt.axvline(kmax, color='red', ls='--', lw=1.5, label=f"k_max = {kmax}")

plt.title("Normalized Autocorrelation Function C(k)")
plt.xlabel("Lag k")
plt.ylabel("C(k)")
plt.legend()
plt.tight_layout()
plt.savefig("autocorrelation.png", dpi=200)
plt.close()
