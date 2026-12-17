import numpy as np

def simulate(theta,m,p,k,horizon=1000,seed=42):
    rng=np.random.default_rng(seed)
    n=len(theta)
    x=np.array([rng.multivariate_normal(m[j],p[j]) for j in range(n)])
    q0,a,rho,b,kap=np.asarray(theta).T
    rul=np.full(n,np.inf)
    for h in range(1,horizon+1):
        t=k+h
        x=np.multiply(x,[.98,.3])+rng.normal(0,[.003,.01],size=x.shape)
        q=q0+np.multiply(a,np.expm1(-t/rho))
        q-=np.multiply(b,np.expm1(np.minimum(t/kap,30)))
        q+=x.sum(axis=1)+rng.normal(0,.02,n)
        hit=np.isinf(rul)&(q<=1.4)
        rul[hit]=h
        if np.isfinite(rul).all():
            break
    return rul
