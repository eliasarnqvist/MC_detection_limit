import numpy as np
import matplotlib.pyplot as plt

from scipy.special import logsumexp
from scipy.stats import poisson, gaussian_kde

np.random.seed(42)
inch_to_mm = 25.4

peaks = [
    {"name": "Peak 1", "n_G": 10, "n_0": 4, "t_G": 1e3, "t_0": 1e3,
     "k": 1e5, "s": 1e7, "i": 0.3, "u_i": 0.03},

    {"name": "Peak 2", "n_G": 21, "n_0": 5, "t_G": 1e3, "t_0": 1e3,
     "k": 1e5, "s": 1e7, "i": 0.6, "u_i": 0.06},

    {"name": "Peak 3", "n_G": 5, "n_0": 3, "t_G": 1e3, "t_0": 1e3,
     "k": 1e5, "s": 1e7, "i": 0.1, "u_i": 0.01},
]

m = int(1e5)
a_steps = 100
# a_grid = np.linspace(0.0, 10.0, a_steps)
a_grid = np.linspace(1e-6, 10.0, a_steps)

# Regularization of the otherwise divergent induced prior.
# These bounds affect the corrected Bayesian result.
r_min = 1e-6
r_max = 10.0


def sample_intensity(i, u_i, size):
    samples = np.random.normal(i, u_i, size=size)

    invalid = samples <= 0

    while np.any(invalid):
        samples[invalid] = np.random.normal(
            i, u_i, size=np.sum(invalid)
        )
        invalid = samples <= 0

    return samples


# ============================================================
# 1. Bayesian method
# ============================================================

likelihoods = []
ISO_compatible = []
induced_priors = []

for peak in peaks:

    n_G = peak["n_G"]
    n_0 = peak["n_0"]
    t_G = peak["t_G"]
    t_0 = peak["t_0"]
    k = peak["k"]
    s = peak["s"]
    i = peak["i"]
    u_i = peak["u_i"]

    r_0_samples = np.random.gamma(n_0, 1/t_0, size=m)

    e_samples = np.random.beta(
        k + 0.5,
        s - k + 0.5,
        size=m
    )

    i_samples = sample_intensity(i, u_i, m)

    q_samples = i_samples * e_samples

    log_L = np.zeros(a_steps)

    for j, A in enumerate(a_grid):

        r_G = r_0_samples + A * q_samples

        log_integrand = (
            poisson.logpmf(n_G, t_G * r_G)
            - np.log(r_G)
            + np.log(q_samples)
        )

        log_L[j] = logsumexp(log_integrand) - np.log(m)

    # Original ISO-compatible density
    M = np.exp(log_L - np.max(log_L))

    ISO_compatible.append(M)

    # ========================================================
    # 1b. Calculate the induced activity prior C_i(A)
    # ========================================================

    # Independent samples from the intensity and efficiency
    # distributions, without conditioning on measured counts.

    n_prior = 10000

    e_prior = np.random.beta(
        k + 0.5,
        s - k + 0.5,
        size=n_prior
    )

    i_prior = sample_intensity(i, u_i, n_prior)

    q_prior = i_prior * e_prior

    prior_A = np.zeros(a_steps)

    # Analytical integration over r_0:
    #
    # integral q/[r_0(r_0+Aq)] dr_0
    #
    # with r_min <= r_0 <= r_max.
    #
    # At A=0, the limiting integral is
    # q*(1/r_min - 1/r_max).

    for j, A in enumerate(a_grid):

        if A == 0:

            prior_A[j] = np.mean(
                q_prior * (1/r_min - 1/r_max)
            )

        else:

            b = A * q_prior

            integral = (
                np.log1p(b / r_min)
                - np.log1p(b / r_max)
            ) / A

            prior_A[j] = np.mean(integral)

    induced_priors.append(prior_A)

    # ========================================================
    # 1c. Remove the induced prior
    # ========================================================

    L = M / prior_A

    L /= np.max(L)

    likelihoods.append(L)

# ============================================================
# 2. Combine the corrected Bayesian likelihoods
# ============================================================

# combined = np.prod(likelihoods, axis=0)

# # Flat prior on common activity
# posterior = combined / np.trapz(combined, a_grid)

# A_bayes = np.trapz(a_grid * posterior, a_grid)

# print(f"Combined Bayesian activity: {A_bayes:.3f} Bq")


combined = np.prod(likelihoods, axis=0)

# Activity prior pi(A) proportional to 1/A
# A=0 must be excluded

prior_A = 1 / a_grid

posterior = combined * prior_A
posterior /= np.trapz(posterior, a_grid)

A_bayes = np.trapz(a_grid * posterior, a_grid)

print(f"Combined Bayesian activity: {A_bayes:.3f} Bq")


# ============================================================
# 3. ISO 11929-2: individual MC activity distributions
# ============================================================

ISO_11929_2_pdfs = []
ISO_densities = []

for peak in peaks:

    n_G = peak["n_G"]
    n_0 = peak["n_0"]
    t_G = peak["t_G"]
    t_0 = peak["t_0"]
    k = peak["k"]
    s = peak["s"]
    i = peak["i"]
    u_i = peak["u_i"]

    e_samples = np.random.beta(
        k + 0.5,
        s - k + 0.5,
        size=m
    )

    r_G_samples = np.random.gamma(n_G, 1/t_G, size=m)
    r_0_samples = np.random.gamma(n_0, 1/t_0, size=m)

    i_samples = sample_intensity(i, u_i, m)

    a_samples = (
        (r_G_samples - r_0_samples)
        / (i_samples * e_samples)
    )

    hist, edges = np.histogram(
        a_samples,
        bins=100,
        density=True
    )

    ISO_11929_2_pdfs.append((edges, hist))

    density = gaussian_kde(a_samples)(a_grid)

    ISO_densities.append(density)

    print(f"{peak['name']} ISO MC mean: {np.mean(a_samples):.3f} Bq")

# ============================================================
# 4. Product of ISO MC PDFs
# ============================================================

log_ISO_product = np.sum(
    np.log(np.maximum(ISO_densities, 1e-300)),
    axis=0
)

ISO_combined = np.exp(
    log_ISO_product - np.max(log_ISO_product)
)

ISO_combined /= np.trapz(ISO_combined, a_grid)

A_ISO = np.trapz(a_grid * ISO_combined, a_grid)

print(f"Combined ISO PDF product: {A_ISO:.3f} Bq")


# ============================================================
# 5. Plot individual distributions
# ============================================================

fig, ax = plt.subplots(
    figsize=(120/inch_to_mm, 80/inch_to_mm)
)

colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

for idx, (peak, L, M, ISO_pdf) in enumerate(zip(
    peaks,
    likelihoods,
    ISO_compatible,
    ISO_11929_2_pdfs
)):

    color = colors[idx % len(colors)]

    # Corrected Bayesian likelihood
    ax.plot(
        a_grid,
        L,
        color=color,
        linestyle="-",
        label=f"{peak['name']} corrected Bayesian"
    )

    # Original ISO-compatible Bayesian contribution
    ax.plot(
        a_grid,
        M,
        color=color,
        linestyle=":",
        label=f"{peak['name']} before prior correction"
    )

    # ISO MC histogram
    edges, hist = ISO_pdf

    ax.step(
        edges[:-1],
        hist / np.max(hist),
        where="post",
        color=color,
        linestyle="--",
        label=f"{peak['name']} ISO MC"
    )

ax.set_xlim(0, 10)
ax.set_xlabel("Activity, A (Bq)")
ax.set_ylabel("Relative density / likelihood")
ax.legend(fontsize=6)

plt.tight_layout(pad=0.2)


# ============================================================
# 6. Plot combined distributions
# ============================================================

fig, ax = plt.subplots(
    figsize=(120/inch_to_mm, 80/inch_to_mm)
)

ax.plot(
    a_grid,
    posterior,
    label=f"Corrected Bayesian (mean = {A_bayes:.2f} Bq)",
    linewidth=2
)

ax.plot(
    a_grid,
    ISO_combined,
    "--",
    label=f"Product of ISO MC PDFs (mean = {A_ISO:.2f} Bq)",
    linewidth=2
)

ax.set_xlabel("Activity, A (Bq)")
ax.set_ylabel("Probability density (Bq$^{-1}$)")
ax.legend(fontsize=7)

plt.tight_layout(pad=0.2)
plt.show()
