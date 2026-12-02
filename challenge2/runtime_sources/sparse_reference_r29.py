"""Noise-only coherence regression when split-reference estimation is unavailable."""
import sys
import common_blue_r17 as q
from common_blue_r17 import R,N,enc
import numpy as np,json
from scipy.ndimage import gaussian_filter

def estimate(x,g,refs):
 X,G=enc(x),enc(g);parts=[];supports=[]
 for raw,voice,lag,quality in refs:
  lo=max(0,lag);hi=min(N,N+lag);sb=max(0,-lag);a=np.zeros(N);v=np.zeros(N);s=np.zeros(N);a[lo:hi]=raw[sb:sb+hi-lo];v[lo:hi]=voice[sb:sb+hi-lo];s[lo:hi]=1;d=enc(a-v);support=np.clip(abs(enc(s)[0]),0,1)[None,:];parts.append(d);supports.append(support)
  if len(parts)>=3:break
 if not parts:return None
 smooth=lambda a:gaussian_filter(a,(1.5,6.));noise=np.zeros_like(X);confidence=np.zeros_like(abs(X));normal=np.zeros_like(abs(X))
 for D,S in zip(parts,supports):
  C=X*D.conj();cross=smooth(C.real)+1j*smooth(C.imag);pd=smooth(abs(D)**2);px=smooth(abs(X)**2);coh=np.clip(abs(cross)**2/(px*pd+1e-20),0,1);gate=np.clip((coh-.15)/.5,0,1)**2*S;H=cross/(pd+1e-20);n=H*D;w=coh*S;noise+=w*gate*n;confidence+=w*gate;normal+=w
 noise/=normal+1e-15;confidence/=normal+1e-15;noise*=np.minimum(1.,1.25*abs(X-G)/(abs(noise)+1e-15));trusted=float(np.sum(confidence*abs(noise)**2)/(np.sum(abs(noise)**2)+1e-20))
 if trusted<.25 or float(confidence.mean())<.025:return None
 return {'noise':noise,'confidence':confidence,'references':len(parts),'trusted':trusted,'mean_confidence':float(confidence.mean())}

estimate.description='Sparse independent Train-Noisy residual references; Noisy complex coherence regression, bounded subtraction, excludes trusted multi-reference route'

if __name__=='__main__':
 existing=set(json.loads((R/'runs/r18_expand_front100/inference_complete.json').read_text())['eligible_files']);q.main(estimator=estimate,prefix='r29_sparse',root_name='research_r29',diagnostic_name='sparse_diagnostics.json',probe_path=R/'research_r18/expanded_probe.json',top_threshold=.45,reference_threshold=.45,excluded_files=existing)
