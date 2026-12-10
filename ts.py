import numpy as np
def ts_nodes(h=0.05, tmax=3.2):
    """tanh-sinh nodes on [0,1]: returns x, 1-x (accurate), weights."""
    tau=np.arange(-tmax,tmax+h/2,h)
    v=0.5*np.pi*np.sinh(tau)
    x=1/(1+np.exp(-2*v)); omx=1/(1+np.exp(2*v))
    w=h*0.5*np.pi*np.cosh(tau)/(2*np.cosh(v)**2)
    return x,omx,w
