import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stats
from scipy.stats import beta, gamma, norm

np.random.seed(42)

plt.close('all')
inch_to_mm = 25.4
color = plt.cm.tab10

ns = [2, 5, 10, 20]
ts = [4, 10, 20, 40]
rate_x = np.linspace(0, 2, 100)

fig, ax = plt.subplots(1, 1, figsize=(100/inch_to_mm, 80/inch_to_mm))
for n, t in zip(ns, ts):
    shape = n
    scale = 1/t
    posterior_rate = gamma.pdf(rate_x, shape, scale=scale)
    ax.plot(rate_x, posterior_rate, label=r"$n=$" + f"{n}, " + r"$t=$" + f"{t} s")
ax.set_xlabel(r"$\tilde{r}$ [1/s]")
ax.set_ylabel(r"$f_R(\tilde{r} | n, t)$ [s]")
ax.legend(frameon=False)
plt.tight_layout(pad = 0.2)
fig.subplots_adjust(hspace=0, wspace=0)
plt.savefig("figs2/rate_posterior_examples_1.jpg", dpi=600)



plt.show()

