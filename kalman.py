import numpy as np

def kalman(m,p,residual,phi=(.98,.3),
           noise=(.003,.01),obs=.02):
    f=np.diag(phi)
    m=f@m
    p=f@p@f.T+np.diag(np.square(noise))
    h=np.ones(2)
    v=residual-h@m
    s=h@p@h+np.square(obs)
    gain=p@h/s
    m=m+np.multiply(gain,v)
    a=np.eye(2)-np.outer(gain,h)
    p=a@p@a.T
    p+=np.multiply(np.outer(gain,gain),np.square(obs))
    ll=-np.divide(np.log(np.multiply(2*np.pi,s))+np.square(v)/s,2)
    return m,p,ll
