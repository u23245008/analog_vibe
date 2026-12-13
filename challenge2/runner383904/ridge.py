"""Small full-band complex spectral calibrator after a deep restoration system."""
import numpy as np
from scipy.signal import stft,istft
from scipy.ndimage import uniform_filter
def transform(x):return stft(np.asarray(x,dtype=float),nperseg=512,noverlap=384)[2]
def features(x,b,n):
 X,B,N=[transform(a) for a in [x,b,n]];power=abs(B)**2;norm=np.sqrt(np.mean(b*b)+1e-20);eps=norm*1e-3+1e-8;mb,mx,mn=[abs(a) for a in [B,X,N]]
 smooth=lambda a:uniform_filter(a,size=(3,5),mode='nearest')
 coh=lambda A,Z:np.clip(smooth((A*Z.conj()).real)/(np.sqrt(smooth(abs(A)**2)*smooth(abs(Z)**2))+eps**2),-1,1)
 log=np.log(mb/norm+1e-4);freq=np.broadcast_to(np.linspace(0,1,257)[:,None],B.shape)
 flux=np.clip(log-np.roll(log,1,axis=1),-2,2);flux[:,0]=0
 F=np.stack([np.ones_like(mb),np.clip(np.log((mx+eps)/(mb+eps)),-2,3)/3,np.clip(log,-8,1)/8,np.clip(np.log((mn+eps)/(mb+eps)),-1,1),coh(X,B),coh(N,B),flux/2,freq,freq**2,np.clip(np.log((abs(X-B)+eps)/(mb+eps)),-4,4)/4,np.clip((N*B.conj()).imag/(mn*mb+eps**2),-1,1)],axis=-1)
 return B,F,eps
def apply(x,b,n,model):
 B,F,eps=features(x,b,n)
 y=render(b,B,F,model)
 if 'input_snr_gate' in model:
  from .confidence import strength
  gate=strength(x,b,1.,model['input_snr_gate']);power=np.mean(b*b)+1e-20;y=np.asarray(b,dtype=float)+gate*(y-b);y*=np.sqrt(power/(np.mean(y*y)+1e-20));y=np.clip(y,-.999969,.999969)
 return y
def render(b,B,F,model):
 a=F@np.array(model['coefficients']);g=np.clip(a[...,0]*model['strength'],-.04,.04);p=np.clip(a[...,1]*model['strength']*model.get('phase_fraction',1.),-.02,.02)
 if model.get('coherence_protection_power',0.)>0:
  gate=np.clip(1-np.maximum(F[...,4],0),0,1)**float(model['coherence_protection_power']);g*=gate;p*=gate
 if model.get('attenuation_only',False):g=np.minimum(g,0);p=np.zeros_like(p)
 D=B*(np.exp(g+1j*p)-1);_,d=istft(D,nperseg=512,noverlap=384);d=d[:len(b)];power=np.mean(b*b)+1e-20;d*=min(1.,.025*np.sqrt(power/(np.mean(d*d)+1e-20)));y=b+d;y*=np.sqrt(power/(np.mean(y*y)+1e-20))
 return np.clip(y,-.999969,.999969)
