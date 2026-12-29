import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde, poisson
from scipy.special import logsumexp

peaks = [
    dict(name='Peak 1', n_G=10, n_0=4, t_G=1e3, t_0=1e3, k=1e5, s=1e7, i=.3, u_i=.03),
    dict(name='Peak 2', n_G=21, n_0=5, t_G=1e3, t_0=1e3, k=1e5, s=1e7, i=.6, u_i=.06),
    dict(name='Peak 3', n_G=5, n_0=3, t_G=1e3, t_0=1e3, k=1e5, s=1e7, i=.1, u_i=.01),
]
rng=np.random.default_rng(42)
m=100_000
x=np.linspace(0,6,300)
mc_dens=[]; bayes_like=[]
for p in peaks:
    rg=rng.gamma(p['n_G'],1/p['t_G'],m)
    b=rng.gamma(p['n_0'],1/p['t_0'],m)
    e=rng.beta(p['k']+.5,p['s']-p['k']+.5,m)
    intensity=rng.normal(p['i'],p['u_i'],m)
    valid=intensity>0
    a=(rg[valid]-b[valid])/(e[valid]*intensity[valid])
    kde=gaussian_kde(a)
    dens=kde(x)
    dens/=np.trapz(dens,x)
    mc_dens.append(dens)
    # Poisson likelihood for gross counts conditional on A, b, e, intensity;
    # nuisance background distribution is Gamma(n0, rate=t0), matching supplied convention.
    b=b[valid]; e=e[valid]; intensity=intensity[valid]
    vals=[]
    for av in x:
        mu=p['t_G']*(b+av*e*intensity)
        vals.append(logsumexp(poisson.logpmf(p['n_G'],mu))-np.log(len(mu)))
    ll=np.array(vals)
    bayes_like.append(ll)
mc_comb=np.prod(mc_dens,axis=0);mc_comb/=np.trapz(mc_comb,x)
ll_comb=np.sum(bayes_like,axis=0);bayes_comb=np.exp(ll_comb-np.max(ll_comb));bayes_comb/=np.trapz(bayes_comb,x)
fig,ax=plt.subplots(figsize=(8,4.8))
for p,d,ll in zip(peaks,mc_dens,bayes_like):
    ax.plot(x,d,label=p['name']+' MC')
    bb=np.exp(ll-np.max(ll));bb/=np.trapz(bb,x)
    ax.plot(x,bb,'--',alpha=.75,label=p['name']+' joint-model marginal')
ax.set(xlabel='Activity A (Bq)',ylabel='Probability density (1/Bq)',title='Individual peak activity distributions')
ax.legend(ncol=2,fontsize=8);ax.grid(alpha=.2);fig.tight_layout()
# fig.savefig('/mnt/data/individual_peaks.png',dpi=180);plt.close(fig)
fig,ax=plt.subplots(figsize=(8,4.8))
ax.plot(x,mc_comb,label='Product of individual MC PDFs',lw=2)
ax.plot(x,bayes_comb,'--',label='Joint Poisson model, flat prior on A',lw=2)
ax.set(xlabel='Activity A (Bq)',ylabel='Probability density (1/Bq)',title='Combined activity distributions')
ax.legend();ax.grid(alpha=.2);fig.tight_layout()
# fig.savefig('/mnt/data/combined_activity.png',dpi=180);plt.close(fig)
print('MC product mean',np.trapz(x*mc_comb,x),'joint mean',np.trapz(x*bayes_comb,x))
plt.show()