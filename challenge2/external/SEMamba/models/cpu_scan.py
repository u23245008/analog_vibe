"""Fused CPU recurrence for the external SEMamba inference backend.
Uses precomputed transition coefficients, with no model parameter changes.
"""
import numpy as np
from numba import njit,prange,set_num_threads
set_num_threads(8)

@njit(parallel=True,cache=True)
def recurrence(ac,udt,B,C):
 batch,length,channels,states=ac.shape
 out=np.empty((batch,length,channels),dtype=np.float32)
 for b in prange(batch):
  for d in range(channels):
   state=np.zeros(states,dtype=np.float32)
   for t in range(length):
    value=np.float32(0.)
    for n in range(states):
     state[n]=ac[b,t,d,n]*state[n]+udt[b,t,d]*B[b,t,n]
     value+=state[n]*C[b,t,n]
    out[b,t,d]=value
 return out

def offload_scan(x,dt,A,B,C):
 import torch
 ac=torch.exp(dt.unsqueeze(-1)*A[None,None])
 out=recurrence(ac.cpu().numpy(),(dt*x).cpu().numpy(),B.cpu().numpy(),C.cpu().numpy())
 return torch.from_numpy(out).to(x.device)
