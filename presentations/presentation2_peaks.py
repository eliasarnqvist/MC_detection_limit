import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stats

np.random.seed(42)

# energy axis
bins = 50
Emin = 0
Emax = 10
E = np.linspace(Emin, Emax, bins)

# make Gaussian peak
sigma = 0.5
Egamma = 5
scale = 1.5e3
offset = 3e2
counts = offset + scale * stats.norm.pdf(E, Egamma, sigma)
# add noise
amp = 2e1
noise = np.random.normal(0, amp, bins)
counts += noise

plt.close('all')
inch_to_mm = 25.4
color = plt.cm.tab10

fig, ax = plt.subplots(figsize=(120/inch_to_mm,90/inch_to_mm))
ax.axvline(x=Egamma, color="gray", ls="--", alpha=0.7)
ax.step(E, counts, where="mid")
ax.set_xlim([Emin, Emax])
ax.set_ylim([0, None])
ax.set_xticks([Egamma])
ax.set_xticklabels(["$E_\gamma$"])
ax.set_ylabel("Counts per bin")
ax.set_xlabel("Energy")
ax.set_ylim([0, 1600])
ax.set_xlim([1, Emax])
plt.tight_layout(pad = 0.2)
plt.savefig(f'figs2/example_peak_1_0.jpg', dpi=600)



# 27 is center
bin_0 = 11
bin_1 = 18
bin_2 = 32
bin_3 = 39

fig, ax = plt.subplots(figsize=(120/inch_to_mm,90/inch_to_mm))
ax.axvline(x=Egamma, color="gray", ls="--", alpha=0.7)
ax.step(E, counts, where='mid')
ax.fill_between(E[bin_1:bin_2+1]-(Emax-Emin)/bins/2, counts[bin_1:bin_2+1], 
                step='post', alpha=0.5, label="Gross counts, $n_G$")
ax.set_xlim([Emin, Emax])
ax.set_ylim([0, None])
ax.set_xticks([Egamma])
ax.set_xticklabels(["$E_\gamma$"])
ax.set_ylabel("Counts per bin")
ax.set_xlabel("Energy")
ax.set_ylim([0, 1600])
ax.set_xlim([1, Emax])
ax.legend(frameon=False)
plt.tight_layout(pad = 0.2)
plt.savefig(f'figs2/example_peak_1_1.jpg', dpi=600)



fig, ax = plt.subplots(figsize=(120/inch_to_mm,90/inch_to_mm))
ax.axvline(x=Egamma, color="gray", ls="--", alpha=0.7)
ax.step(E, counts, where='mid')
ax.fill_between(E[bin_1:bin_2+1]-(Emax-Emin)/bins/2, counts[bin_1:bin_2+1], 
                step='post', alpha=0.5, label="Gross counts, $n_G$")
ax.fill_between(E[bin_0:bin_1+1]-(Emax-Emin)/bins/2, counts[bin_0:bin_1+1], 
                step='post', color=color(1), alpha=0.5, label="Background counts, $n_0$")
ax.fill_between(E[bin_2:bin_3+1]-(Emax-Emin)/bins/2, counts[bin_2:bin_3+1], 
                step='post', color=color(1), alpha=0.5)
ax.annotate("", xy=(E[bin_1]-(Emax-Emin)/bins/2,30), 
            xytext=(E[bin_2]-(Emax-Emin)/bins/2,30), 
            arrowprops=dict(arrowstyle="<->", shrinkA=0, shrinkB=0), xycoords='data')
ax.annotate("", xy=(E[bin_0]-(Emax-Emin)/bins/2,30), 
            xytext=(E[bin_1]-(Emax-Emin)/bins/2,30), 
            arrowprops=dict(arrowstyle="<->", shrinkA=0, shrinkB=0), xycoords='data')
ax.annotate("", xy=(E[bin_2]-(Emax-Emin)/bins/2,30), 
            xytext=(E[bin_3]-(Emax-Emin)/bins/2,30), 
            arrowprops=dict(arrowstyle="<->", shrinkA=0, shrinkB=0), xycoords='data')
ax.text(5.2, 70, "$L$", ha="center")
ax.text(7.2, 70, "$0.5L$", ha="center")
ax.text(2.8, 70, "$0.5L$", ha="center")
# ax.set_xlim([Emin, Emax])
ax.set_xlim([1, Emax])
# ax.set_ylim([0, None])
ax.set_ylim([0, 1600])
ax.set_xticks([Egamma])
ax.set_xticklabels(["$E_\gamma$"])
ax.set_ylabel("Counts per bin")
ax.set_xlabel("Energy")
ax.legend(frameon=False, loc="upper right")
plt.tight_layout(pad = 0.2)
plt.savefig(f'figs2/example_peak_1_2.jpg', dpi=600)



# make Gaussian peak
scale = 0.4e3
counts = offset + scale * stats.norm.pdf(E, Egamma, sigma)
# add noise
amp = 2e1
noise = np.random.normal(0, amp, bins)
counts += noise

fig, ax = plt.subplots(figsize=(120/inch_to_mm,90/inch_to_mm))
ax.axvline(x=Egamma, color="gray", ls="--", alpha=0.7)
ax.step(E, counts, where='mid')
ax.fill_between(E[bin_1:bin_2+1]-(Emax-Emin)/bins/2, counts[bin_1:bin_2+1], 
                step='post', alpha=0.5, label="Gross counts, $n_G$")
ax.fill_between(E[bin_0:bin_1+1]-(Emax-Emin)/bins/2, counts[bin_0:bin_1+1], 
                step='post', color=color(1), alpha=0.5, label="Background counts, $n_0$")
ax.fill_between(E[bin_2:bin_3+1]-(Emax-Emin)/bins/2, counts[bin_2:bin_3+1], 
                step='post', color=color(1), alpha=0.5)
ax.annotate("", xy=(E[bin_1]-(Emax-Emin)/bins/2,30), 
            xytext=(E[bin_2]-(Emax-Emin)/bins/2,30), 
            arrowprops=dict(arrowstyle="<->", shrinkA=0, shrinkB=0), xycoords='data')
ax.annotate("", xy=(E[bin_0]-(Emax-Emin)/bins/2,30), 
            xytext=(E[bin_1]-(Emax-Emin)/bins/2,30), 
            arrowprops=dict(arrowstyle="<->", shrinkA=0, shrinkB=0), xycoords='data')
ax.annotate("", xy=(E[bin_2]-(Emax-Emin)/bins/2,30), 
            xytext=(E[bin_3]-(Emax-Emin)/bins/2,30), 
            arrowprops=dict(arrowstyle="<->", shrinkA=0, shrinkB=0), xycoords='data')
ax.text(5.2, 70, "$L$", ha="center")
ax.text(7.2, 70, "$0.5L$", ha="center")
ax.text(2.8, 70, "$0.5L$", ha="center")
# ax.set_xlim([Emin, Emax])
ax.set_xlim([1, Emax])
# ax.set_ylim([0, None])
ax.set_ylim([0, 1600])
ax.set_xticks([Egamma])
ax.set_xticklabels(["$E_\gamma$"])
ax.set_ylabel("Counts per bin")
ax.set_xlabel("Energy")
ax.legend(frameon=False, loc="upper right")
plt.tight_layout(pad = 0.2)
plt.savefig(f'figs2/example_peak_2_0.jpg', dpi=600)



# make Gaussian peak
scale = 0.1e3
counts = offset + scale * stats.norm.pdf(E, Egamma, sigma)
# add noise
amp = 2e1
noise = np.random.normal(0, amp, bins)
counts += noise

fig, ax = plt.subplots(figsize=(120/inch_to_mm,90/inch_to_mm))
ax.axvline(x=Egamma, color="gray", ls="--", alpha=0.7)
ax.step(E, counts, where='mid')
ax.fill_between(E[bin_1:bin_2+1]-(Emax-Emin)/bins/2, counts[bin_1:bin_2+1], 
                step='post', alpha=0.5, label="Gross counts, $n_G$")
ax.fill_between(E[bin_0:bin_1+1]-(Emax-Emin)/bins/2, counts[bin_0:bin_1+1], 
                step='post', color=color(1), alpha=0.5, label="Background counts, $n_0$")
ax.fill_between(E[bin_2:bin_3+1]-(Emax-Emin)/bins/2, counts[bin_2:bin_3+1], 
                step='post', color=color(1), alpha=0.5)
ax.annotate("", xy=(E[bin_1]-(Emax-Emin)/bins/2,30), 
            xytext=(E[bin_2]-(Emax-Emin)/bins/2,30), 
            arrowprops=dict(arrowstyle="<->", shrinkA=0, shrinkB=0), xycoords='data')
ax.annotate("", xy=(E[bin_0]-(Emax-Emin)/bins/2,30), 
            xytext=(E[bin_1]-(Emax-Emin)/bins/2,30), 
            arrowprops=dict(arrowstyle="<->", shrinkA=0, shrinkB=0), xycoords='data')
ax.annotate("", xy=(E[bin_2]-(Emax-Emin)/bins/2,30), 
            xytext=(E[bin_3]-(Emax-Emin)/bins/2,30), 
            arrowprops=dict(arrowstyle="<->", shrinkA=0, shrinkB=0), xycoords='data')
ax.text(5.2, 70, "$L$", ha="center")
ax.text(7.2, 70, "$0.5L$", ha="center")
ax.text(2.8, 70, "$0.5L$", ha="center")
# ax.set_xlim([Emin, Emax])
ax.set_xlim([1, Emax])
# ax.set_ylim([0, None])
ax.set_ylim([0, 1600])
ax.set_xticks([Egamma])
ax.set_xticklabels(["$E_\gamma$"])
ax.set_ylabel("Counts per bin")
ax.set_xlabel("Energy")
ax.legend(frameon=False, loc="upper right")
plt.tight_layout(pad = 0.2)
plt.savefig(f'figs2/example_peak_3_0.jpg', dpi=600)



A_array = np.linspace(-2, 19, 1000)
A_1 = 15
u_A_1 = 1
A_2 = 4
u_A_2 = 0.8
A_3 = 1
u_A_3 = 0.7
A_1_pdf = stats.norm.pdf(A_array, A_1, u_A_1)
A_2_pdf = stats.norm.pdf(A_array, A_2, u_A_2)
A_3_pdf = stats.norm.pdf(A_array, A_3, u_A_3)

fig, ax = plt.subplots(figsize=(120/inch_to_mm,70/inch_to_mm))
ax.axvline(x=A_1, color="gray", ls="--", alpha=0.7)
ax.plot(A_array, A_1_pdf)
# ax.set_xlim([Emin, Emax])
# ax.set_ylim([0, None])
ax.set_xticks([0, A_1])
ax.set_xticklabels(["0", "$A_{m,1}$"])
ax.set_yticks([])
ax.set_yticklabels([])
ax.set_ylabel("Probability density (s)")
ax.set_xlabel("Activity (1/s)")
# ax.set_ylim([0, 1600])
# ax.set_xlim([1, Emax])
plt.tight_layout(pad = 0.2)
plt.savefig(f'figs2/example_activity_1_0.jpg', dpi=600)

fig, ax = plt.subplots(figsize=(120/inch_to_mm,70/inch_to_mm))
ax.axvline(x=A_1, color="gray", ls="--", alpha=0.7)
ax.axvline(x=A_2, color="gray", ls="--", alpha=0.7)
ax.plot(A_array, A_2_pdf)
# ax.set_xlim([Emin, Emax])
# ax.set_ylim([0, None])
ax.set_xticks([0, A_2, A_1])
ax.set_xticklabels(["0", "$A_{m,2}$", "$A_{m,1}$"])
ax.set_yticks([])
ax.set_yticklabels([])
ax.set_ylabel("Probability density (s)")
ax.set_xlabel("Activity (1/s)")
# ax.set_ylim([0, 1600])
# ax.set_xlim([1, Emax])
plt.tight_layout(pad = 0.2)
plt.savefig(f'figs2/example_activity_1_1.jpg', dpi=600)

fig, ax = plt.subplots(figsize=(120/inch_to_mm,70/inch_to_mm))
ax.axvline(x=A_1, color="gray", ls="--", alpha=0.7)
ax.axvline(x=A_2, color="gray", ls="--", alpha=0.7)
ax.axvline(x=A_3, color="gray", ls="--", alpha=0.7)
ax.plot(A_array, A_3_pdf)
# ax.set_xlim([Emin, Emax])
# ax.set_ylim([0, None])
ax.set_xticks([0, A_3, A_2, A_1])
ax.set_xticklabels(["0", "$A_{m,3}$", "$A_{m,2}$", "$A_{m,1}$"])
ax.set_yticks([])
ax.set_yticklabels([])
ax.set_ylabel("Probability density (s)")
ax.set_xlabel("Activity (1/s)")
# ax.set_ylim([0, 1600])
# ax.set_xlim([1, Emax])
plt.tight_layout(pad = 0.2)
plt.savefig(f'figs2/example_activity_1_2.jpg', dpi=600)



plt.show()

