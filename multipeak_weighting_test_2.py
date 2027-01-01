import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq

np.random.seed(42)
inch_to_mm = 25.4

# Example for three independent peaks
# Calculates the individual and combined activity using the ISO 11929-2 method
# Calculated characteristic limits for individual and combined peaks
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

# Acceptible false positive and false negative rates
alpha = 0.05
beta = 0.05

# Number of MC trials in ISO 11929 MC method
N_mc = int(1e6)
# Number of peaks measuring the same activity
m_peaks = len(peaks)

# Activity grid for later histograms and plotting
a_steps = 500
a_grid = np.linspace(-7.0, 11.0, a_steps)

# ISO 11929-2 method begins here
# Make array with what to save
peak_activity_pdf_histos = []
peak_activity_samples = np.empty([m_peaks, N_mc])
peak_activity_a_star = []
peak_activity_a_hash = []

def model(r_g, r_0, e, p):
    y = 1/(e * p) * (r_g - r_0)
    return y

def objective_function(n_G_value):
    if n_0 != 0:
        r_0_samples = np.random.gamma(n_0, scale=1/t_0, size=N_mc)
    else:
        r_0_samples = np.random.gamma(n_0+1, scale=1/t_0, size=N_mc)
    e_samples = np.random.beta(k+1/2, s-k+1/2, size=N_mc)
    p_samples = np.random.normal(p, u_p, size=N_mc)
    r_G_samples = np.random.gamma(n_G_value, scale=1/t_G, size=N_mc)

    y_hash_samples = model(r_G_samples, r_0_samples, e_samples, p_samples)
    beta_candidate = np.mean(y_hash_samples < a_star)
    loss = beta_candidate - beta
    return loss

# Iterate though the peaks
for i, peak in enumerate(peaks):
    # Input quantities for the peak
    # n_G = peak["n_G"]
    n_0 = peak["n_0"]
    t_G = peak["t_G"]
    t_0 = peak["t_0"]
    k = peak["k"]
    s = peak["s"]
    p = peak["i"]
    u_p = peak["u_i"]

    # Take samples from all of the input quantities
    # The prior for count rates changes if zero counts are recorded
    if n_0 != 0:
        r_0_samples = np.random.gamma(n_0, scale=1/t_0, size=N_mc)
        r_G_samples = np.random.gamma(n_0, scale=1/t_G, size=N_mc)
    else:
        r_0_samples = np.random.gamma(n_0+1, scale=1/t_0, size=N_mc)
        r_G_samples = np.random.gamma(n_0+1, scale=1/t_G, size=N_mc)
    e_samples = np.random.beta(k+1/2, s-k+1/2, size=N_mc)
    p_samples = np.random.normal(p, u_p, size=N_mc)

    # Plug sampled input quantities in the model equation to obtain samples of the activity
    a_samples = model(r_G_samples, r_0_samples, e_samples, p_samples)
    a_star = np.quantile(a_samples, 1 - alpha)
    peak_activity_a_star.append(a_star)

    n_G_hash = brentq(objective_function, 1*n_0, 10*n_0)
    r_G_samples = np.random.gamma(n_G_hash, scale=1/t_G, size=N_mc)
    a_hash_samples = model(r_G_samples, r_0_samples, e_samples, p_samples)
    a_hash = np.mean(a_hash_samples)
    peak_activity_a_hash.append(a_hash)

    peak_activity_samples[i, :] = a_samples

    # a_histo, ex_a = np.histogram(a_samples, bins=a_grid)
    a_histo, ex_a = np.histogram(a_samples, bins=a_steps)
    a_histo_norm = a_histo / (N_mc * (ex_a[1]-ex_a[0]))
    # print(a_histo_norm.sum())
    peak_activity_pdf_histos.append([ex_a, a_histo_norm])



# print(peak_activity_samples)
x = peak_activity_samples

# Weighted combination of the peaks
# Covarience matrix
U_x = np.cov(x)
# Assuming independent peaks (!)
U_x = np.diag(np.diag(U_x))

A = np.ones(m_peaks)

U_y = 1/(A.T @ np.linalg.inv(U_x) @ A)

w = (U_y * A.T @ np.linalg.inv(U_x))

y = w @ x

# print(U_x)
# print(U_y)
print(w)
print(y)

combined_histo, ex_a_combined = np.histogram(y, bins=a_steps)
combined_histo_norm = combined_histo / (N_mc * (ex_a_combined[1]-ex_a_combined[0]))

a_comb_star = np.quantile(y, 1 - alpha)

print(peak_activity_a_star)
print(a_comb_star)
print(peak_activity_a_hash)


# Expected background rates and detection factors
r_0_means = np.array([(peak["n_0"] if peak["n_0"] > 0 else 1) / peak["t_0"] for peak in peaks])
e_means = np.array([(peak["k"] + 0.5) / (peak["s"] + 1) for peak in peaks])
p_means = np.array([(peak["i"]) for peak in peaks])

def combined_objective(a_candidate):
    x_guess = np.empty((m_peaks, N_mc))
    for i, peak in enumerate(peaks):
        r_G_guess = r_0_means[i] + a_candidate * e_means[i] * p_means[i]
        n_G_hash_guess = r_G_guess * peak["t_G"]

        n_0 = peak["n_0"]
        t_0 = peak["t_0"]
        k = peak["k"]
        s = peak["s"]
        p = peak["i"]
        u_p = peak["u_i"]

        if n_0 != 0:
            r_0_samples = np.random.gamma(n_0, scale=1/t_0, size=N_mc)
        else:
            r_0_samples = np.random.gamma(n_0+1, scale=1/t_0, size=N_mc)
        r_G_samples = np.random.gamma(n_G_hash_guess, scale=1/t_0, size=N_mc)
        e_samples = np.random.beta(k+1/2, s-k+1/2, size=N_mc)
        p_samples = np.random.normal(p, u_p, size=N_mc)

        x_guess[i] = model(r_G_samples, r_0_samples, e_samples, p_samples)

    # Recalculate GLS weights
    U_x_guess = np.diag(np.var(x_guess, axis=1))
    A = np.ones(m_peaks)
    U_y_guess = 1 / (A.T @ np.linalg.inv(U_x_guess) @ A)
    w_guess = (U_y_guess * A.T @ np.linalg.inv(U_x_guess))
    # Combined ISO MC distribution
    y_guess = w_guess @ x_guess

    beta_candidate = np.mean(y_guess < a_comb_star)
    loss = beta_candidate - beta
    return loss

# Solve for common activity
a_comb_hash = brentq(combined_objective, 0.0, 20.0, xtol=1e-3)

print(f"Combined decision threshold: {a_comb_star:.4f} Bq")
print(f"Combined detection limit: {a_comb_hash:.4f} Bq")



fig, ax = plt.subplots(1, 1, figsize=(120/inch_to_mm, 80/inch_to_mm))
for peak, ISO_pdf in zip(peaks, peak_activity_pdf_histos):
    ex_a, a_histo_norm = ISO_pdf
    ax.step(ex_a[:-1], a_histo_norm, where="post", label=f"{peak['name']} ISO")
    # ax.plot(ex_a[:-1], a_histo_norm, label=f"{peak['name']} ISO")

ax.step(ex_a_combined[:-1], combined_histo_norm, color="black", label="Combined")
ax.set_xlim([-4, 9])
ax.set_xlabel("Activity, a")
ax.set_ylabel("PDF")
ax.legend()
plt.tight_layout(pad = 0.2)
fig.subplots_adjust(hspace=0, wspace=0)



plt.show()


