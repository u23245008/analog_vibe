"""Inference-only PyTorch Mamba backend for non-CUDA devices.
Equations/state names follow state-spaces/mamba v1.2.0 (Tri Dao, Albert Gu).
This implementation replaces fused CUDA scan with a stable associative scan.
All model parameters must be loaded strictly from an external checkpoint.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F

def associative_states(a,b):
 # Independent affine recurrences s[t] = a[t]*s[t-1]+b[t], s[-1]=0.
 n=a.shape[1]
 if n==1:return a,b
 pairs=n//2;ao=a[:,1:2*pairs:2];bo=b[:,1:2*pairs:2]
 bo.add_(ao*b[:,:2*pairs:2]);ao.mul_(a[:,:2*pairs:2])
 associative_states(ao,bo)
 if n>2:
  b[:,2::2].add_(a[:,2::2]*b[:,1:n-1:2]);a[:,2::2].mul_(a[:,1:n-1:2])
 return a,b

def scan(x,dt,A,B,C,chunk=512):
 # Layout B,L,D, with input-dependent B,C of layout B,L,N.
 carry=x.new_zeros(x.shape[0],x.shape[2],A.shape[1]);outputs=[]
 for start in range(0,x.shape[1],chunk):
  u=x[:,start:start+chunk];d=dt[:,start:start+chunk]
  ac=torch.exp(d.unsqueeze(-1)*A[None,None])
  bc=d.unsqueeze(-1)*u.unsqueeze(-1)*B[:,start:start+chunk,None,:]
  ac,bc=associative_states(ac,bc)
  states=bc+ac*carry[:,None];carry=states[:,-1]
  outputs.append((states*C[:,start:start+chunk,None,:]).sum(-1))
 return torch.cat(outputs,dim=1)

def log_scan(x,dt,A,B,C,chunk=32):
 carry=x.new_zeros(x.shape[0],x.shape[2],A.shape[1]);outputs=[]
 for start in range(0,x.shape[1],chunk):
  u=x[:,start:start+chunk];d=dt[:,start:start+chunk]
  p=(d.unsqueeze(-1)*A[None,None]).cumsum(1)
  b=d.unsqueeze(-1)*u.unsqueeze(-1)*B[:,start:start+chunk,None,:]
  positive=torch.where(b>0,b.abs().clamp_min(1e-38).log()-p,-torch.inf)
  negative=torch.where(b<0,b.abs().clamp_min(1e-38).log()-p,-torch.inf)
  states=(p+positive.logcumsumexp(1)).exp()-(p+negative.logcumsumexp(1)).exp()+p.exp()*carry[:,None]
  carry=states[:,-1];outputs.append((states*C[:,start:start+chunk,None,:]).sum(-1))
 return torch.cat(outputs,dim=1)

class RMSNorm(nn.Module):
 def __init__(self,dim,eps=1e-5,**kwargs):super().__init__();self.weight=nn.Parameter(torch.ones(dim));self.eps=eps
 def forward(self,x):return (x.float()*torch.rsqrt(x.float().square().mean(-1,keepdim=True)+self.eps)).to(x.dtype)*self.weight

class Mamba(nn.Module):
 def __init__(self,d_model,d_state=16,d_conv=4,expand=2,layer_idx=None,**kwargs):
  super().__init__();self.d_inner=int(expand*d_model);self.d_state=d_state;self.dt_rank=math.ceil(d_model/16);self.layer_idx=layer_idx
  self.in_proj=nn.Linear(d_model,2*self.d_inner,bias=False)
  self.conv1d=nn.Conv1d(self.d_inner,self.d_inner,d_conv,groups=self.d_inner,padding=d_conv-1,bias=True)
  self.x_proj=nn.Linear(self.d_inner,self.dt_rank+2*d_state,bias=False)
  self.dt_proj=nn.Linear(self.dt_rank,self.d_inner,bias=True)
  self.A_log=nn.Parameter(torch.zeros(self.d_inner,d_state));self.D=nn.Parameter(torch.ones(self.d_inner));self.out_proj=nn.Linear(self.d_inner,d_model,bias=False)
 def forward(self,h):
  x,z=self.in_proj(h).chunk(2,-1);x=F.silu(self.conv1d(x.transpose(1,2))[...,:h.shape[1]].transpose(1,2))
  dt,B,C=torch.split(self.x_proj(x),[self.dt_rank,self.d_state,self.d_state],dim=-1)
  dt=F.softplus(self.dt_proj(dt));A=-self.A_log.float().exp()
  from .cpu_scan import offload_scan
  y=offload_scan(x,dt,A,B,C);y=(y+x*self.D)*F.silu(z)
  return self.out_proj(y)

class Block(nn.Module):
 def __init__(self,dim,mixer_cls,norm_cls=nn.LayerNorm,fused_add_norm=False,residual_in_fp32=False):
  super().__init__();assert not fused_add_norm;self.mixer=mixer_cls(dim);self.norm=norm_cls(dim);self.residual_in_fp32=residual_in_fp32
 def forward(self,h,residual=None):
  residual=h if residual is None else h+residual;h=self.norm(residual.to(self.norm.weight.dtype))
  if self.residual_in_fp32:residual=residual.float()
  return self.mixer(h),residual

def _init_weights(module,**kwargs):
 # Only used while instantiating the inference structure. Strict checkpoint load follows.
 pass

def verify_scan():
 torch.manual_seed(17);x=torch.randn(2,73,5);dt=torch.rand_like(x)*.2;A=-torch.rand(5,3)*20;B=torch.randn(2,73,3);C=torch.randn_like(B)
 expected=[];s=torch.zeros(2,5,3)
 for t in range(x.shape[1]):
  s=s*torch.exp(dt[:,t,:,None]*A)+dt[:,t,:,None]*x[:,t,:,None]*B[:,t,None,:];expected.append((s*C[:,t,None,:]).sum(-1))
 expected=torch.stack(expected,dim=1);actual=scan(x,dt,A,B,C)
 torch.testing.assert_close(actual,expected,rtol=2e-5,atol=2e-6)
 return float((actual-expected).abs().max())
