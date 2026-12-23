"""RGB separable Gaussian filter used in the recorded blur tests."""
import numpy as np
def make_kernel(sigma):
    r=int(np.ceil(3*sigma))
    d=np.arange(-r,r+1,dtype=np.float64)
    w=np.exp(-.5*(d/sigma)**2)
    return (w/w.sum()).astype(np.float32)
def blur(x,w):
    r=len(w)//2
    padded=np.pad(x,((0,0),(0,0),(r,r),(0,0)),mode='reflect')
    y=np.zeros_like(x)
    for j,b in enumerate(w): y+=b*padded[:,:,j:j+32,:]
    padded=np.pad(y,((0,0),(r,r),(0,0),(0,0)),mode='reflect')
    z=np.zeros_like(x)
    for j,b in enumerate(w): z+=b*padded[:,j:j+32,:,:]
    return z
