import numpy as np
import matplotlib.pyplot as plt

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

a_grid = np.linspace(-7.0, 11.0, a_steps)

# Compare to ISO 11929-2 method
ISO_11929_2_pdfs = []
ISO_11929_2_samples = []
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

    a_histo, ex_a = np.histogram(a_samples, bins=a_grid)
    a_histo_norm = a_histo / m
    print(a_histo_norm.sum())
    # a_histo_norm = a_histo / np.max(a_histo)

    ISO_11929_2_pdfs.append([ex_a, a_histo_norm])
    ISO_11929_2_samples.append(a_samples)

# Weighted combination of the peaks
unc_is = [np.std(samples) for samples in ISO_11929_2_samples]
print(unc_is)
weights = [(1/unc_i**2)/sum(1/np.array(unc_is)**2) for unc_i in unc_is]
print(weights)

ISO_11929_2_samples = np.array(ISO_11929_2_samples)
weights = np.array(weights)

combined = (weights[:,np.newaxis] * ISO_11929_2_samples).sum(axis=0)
print(combined)
print(np.mean(combined))

combined_histo, ex_a = np.histogram(combined, bins=a_grid)
combined_histo_norm = combined_histo / m
print(combined_histo_norm.sum())


fig, ax = plt.subplots(1, 1, figsize=(120/inch_to_mm, 80/inch_to_mm))
for peak, ISO_pdf in zip(peaks, ISO_11929_2_pdfs):
    ex_a, a_histo_norm = ISO_pdf
    ax.step(ex_a[:-1], a_histo_norm, where="post", label=f"{peak['name']} ISO")
    # ax.plot(ex_a[:-1], a_histo_norm, label=f"{peak['name']} ISO")

ax.step(ex_a[:-1], combined_histo_norm, color="black", label="Combined")
ax.set_xlabel("Activity, a")
ax.set_ylabel("PDF")
ax.legend()
plt.tight_layout(pad = 0.2)
fig.subplots_adjust(hspace=0, wspace=0)



plt.show()
