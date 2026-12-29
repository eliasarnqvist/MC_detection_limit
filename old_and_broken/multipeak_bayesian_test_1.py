import numpy as np
import matplotlib.pyplot as plt
from scipy.special import gammaln, logsumexp
from scipy.stats import gamma, lognorm
import math

np.random.seed(42)
inch_to_mm = 25.4

# Example for three independent peaks
# A = (r_G - r_0) * w

peaks = [
    {
        "name": "Peak 1",
        "n_G": 10,
        "n_0": 4,
        "t_G": 1e3,
        "t_0": 1e3,
        "k": 1e5,
        "s": 1e7,
        "i": 0.3,
        "u_i": 0.03,
    },
    {
        "name": "Peak 2",
        "n_G": 21,
        "n_0": 5,
        "t_G": 1e3,
        "t_0": 1e3,
        "k": 1e5,
        "s": 1e7,
        "i": 0.6,
        "u_i": 0.06,
    },
    {
        "name": "Peak 3",
        "n_G": 5,
        "n_0": 3,
        "t_G": 1e3,
        "t_0": 1e3,
        "k": 1e5,
        "s": 1e7,
        "i": 0.1,
        "u_i": 0.01,
    },
]

m = int(1e5)

a_steps = 100

a_grid = np.linspace(0.0, 6.0, a_steps)

log_likelihoods = []

for peak in peaks:
    n_G = peak["n_G"]
    n_0 = peak["n_0"]
    t_G = peak["t_G"]
    t_0 = peak["t_0"]
    k = peak["k"]
    s = peak["s"]
    i = peak["i"]
    u_i = peak["u_i"]

    r_G_samples = np.random.gamma(n_G, 1/t_G, size=m)
    r_0_samples = np.random.gamma(n_0, 1/t_0, size=m)
    e_samples = np.random.beta(k+1/2, s-k+1/2, size=m)
    i_samples = np.random.normal(i, u_i, size=m)

    log_L = np.empty(a_grid.size)

    for j, a_sample in enumerate(a_grid):

        lambda_samples = t_G * (r_0_samples + (a_sample * e_samples * i_samples))

        # This is the Poisson distribution formula but in log, for stability
        log_p = (n_G * np.log(lambda_samples) - lambda_samples - gammaln(n_G + 1))

        log_L[j] = logsumexp(log_p) - np.log(m)

    log_L -= np.max(log_L)
    log_likelihoods.append(log_L)

log_likelihoods = np.asarray(log_likelihoods)
print(log_likelihoods)

combined_log_likelihood = np.sum(log_likelihoods, axis=0)

# Prior
log_prior = np.zeros(a_steps)
# log_prior = np.log(1/a_steps)

log_posterior = log_prior + combined_log_likelihood

log_posterior -= np.max(log_posterior)

posterior = np.exp(log_posterior)

# Normalize
posterior /= np.trapezoid(posterior, a_grid)




# Compare to ISO 11929-2 method
ISO_11929_2_pdfs = []
for peak in peaks:
    n_G = peak["n_G"]
    n_0 = peak["n_0"]
    t_G = peak["t_G"]
    t_0 = peak["t_0"]
    k = peak["k"]
    s = peak["s"]
    i = peak["i"]
    u_i = peak["u_i"]

    e_samples = np.random.beta(k+1/2, s-k+1/2, size=m)
    r_G_samples = np.random.gamma(n_G, 1/t_G, size=m)
    r_0_samples = np.random.gamma(n_0, 1/t_0, size=m)
    i_samples = np.random.normal(i, u_i, size=m)

    a_samples = 1/(i_samples*e_samples) * (r_G_samples - r_0_samples)

    a_histo, ex_a = np.histogram(a_samples, bins=100)
    # a_histo_norm = a_histo / (m * (ex_a[1]-ex_a[0]))
    a_histo_norm = a_histo / np.max(a_histo)

    ISO_11929_2_pdfs.append([ex_a, a_histo_norm])



fig, ax = plt.subplots(1, 1, figsize=(120/inch_to_mm, 80/inch_to_mm))
for peak, log_L, ISO_pdf in zip(peaks, log_likelihoods, ISO_11929_2_pdfs):
    relative_L = np.exp(log_L)
    # ax.step(a_grid, relative_L, label=f"{peak['name']} relative likelihood")
    ax.plot(a_grid, relative_L, label=f"{peak['name']} relative likelihood")
    ex_a, a_histo_norm = ISO_pdf
    # ax.step(ex_a[:-1], a_histo_norm, where="post", label=f"{peak['name']} ISO")
    ax.plot(ex_a[:-1], a_histo_norm, label=f"{peak['name']} ISO")

# ax.step(a_grid, posterior / np.max(posterior), color="black", label="Combined posterior")
ax.set_xlabel("Activity, a")
ax.set_ylabel("Relative likelihood or posterior")
ax.legend()
plt.tight_layout(pad = 0.2)
fig.subplots_adjust(hspace=0, wspace=0)



plt.show()
