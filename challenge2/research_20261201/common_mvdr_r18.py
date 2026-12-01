"""Multi-reference distortionless common-noise extraction across different speakers.
The passed common source is background noise; private Train voices are suppressed
by loaded multichannel covariance, not by a hard speech-frequency bandwidth cut.
"""
import sys
from common_blue_r17 import R,N,enc,main
import numpy as np
from scipy.ndimage import gaussian_filter
def spatial_mean(A,V,S):
 k,f,t=A.shape;v=V.transpose(1,0,2);C=np.einsum('fkt,flt->fkl',v,v.conj())/t;power=np.maximum(np.trace(C,axis1=1,axis2=2).real/k,1e-12);eye=np.eye(k)[None];one=np.ones((f,k,1));selected=None
 for loading in [.05,.2,1.,4.]:
  cov=C+loading*power[:,None,None]*eye+1e-14*eye;sol=np.linalg.solve(cov,one)[...,0];den=sol.sum(axis=1).real;w=sol/den[:,None];assert float(np.max(abs(w.conj().sum(axis=1)-1)))<1e-6
  if selected is None:selected=w
  else:
   bad=np.sum(abs(selected)**2,axis=1)>3/k;selected[bad]=w[bad]
 w=selected.T[:,:,None];den=np.sum(w.conj()*S,axis=0);num=np.sum(w.conj()*A,axis=0);safe=abs(den)>.15;M=np.where(safe,num/np.where(safe,den,1),np.sum(A*S,axis=0)/(np.sum(S,axis=0)+1e-20));neff=abs(den)**2/(np.sum(abs(w)**2*S*S,axis=0)+1e-20);return M,neff
def estimate_mvdr(x,g,refs):
 u=x-g;A=[];V=[];S=[]
 for raw,voice,lag,quality in refs:
  lo=max(0,lag);hi=min(N,N+lag);sb=max(0,-lag);q=raw[sb:sb+hi-lo];target=u[lo:hi];dot=float(np.dot(q,target));corr=dot/np.sqrt(np.dot(q,q)*np.dot(target,target)+1e-20);scale=dot/(np.dot(target,target)+1e-20)
  if abs(corr)<.15 or abs(scale)<1e-6:continue
  a=np.zeros(N);v=np.zeros(N);support=np.zeros(N);a[lo:hi]=q/scale;v[lo:hi]=voice[sb:sb+hi-lo]/scale;support[lo:hi]=1;A.append(enc(a));V.append(enc(v));S.append(np.clip(abs(enc(support)[0]),0,1)[None])
 if len(A)<6:return None
 A=np.stack(A);V=np.stack(V);S=np.stack(S);groups=[np.arange(0,len(A),2),np.arange(1,len(A),2)];halves=[spatial_mean(A[idx],V[idx],S[idx]) for idx in groups];(m1,n1),(m2,n2)=halves;M,neff=spatial_mean(A,V,S);smooth=lambda v:gaussian_filter(v,(1.,3.));cross=m1*m2.conj();common=np.maximum(smooth(cross.real),0);uncertainty=.25*smooth(abs(m1-m2)**2);coherence=np.clip(abs(smooth(cross.real)+1j*smooth(cross.imag))**2/(smooth(abs(m1)**2)*smooth(abs(m2)**2)+1e-20),0,1);confidence=common/(common+2*uncertainty+1e-20)*coherence*np.clip((np.minimum(n1,n2)-1)/1.5,0,1)
 X,G=enc(x),enc(g);speech_gate=common/(common+smooth(abs(G)**2)+1e-20);fit=.05+.95*speech_gate**2;C=X*M.conj();den=smooth(fit*abs(M)**2)+smooth(fit*uncertainty)+1e-20;H=(smooth(fit*C.real)+1j*smooth(fit*C.imag))/den;H=np.clip(abs(H),10**(-1.5/20),10**(1.5/20))*np.exp(1j*np.clip(np.angle(H),-np.pi/12,np.pi/12));noise=H*M*confidence;noise*=np.minimum(1.,1.75*abs(X-G)/(abs(noise)+1e-15));trusted=float(np.sum(confidence*common)/(np.sum(common)+1e-20))
 if trusted<.18 or confidence.mean()<.025:return None
 return {'X':X,'G':G,'noise':noise,'confidence':confidence,'references':len(A),'trusted':trusted,'mean_confidence':float(confidence.mean())}
estimate_mvdr.description='Different-speaker multichannel MVDR common-noise extraction; loaded private-speech covariance; split-reference uncertainty; bounded Noisy-only transfer'
if __name__=='__main__':main(estimate_mvdr,prefix='r18_mvdr',root_name='research_r18',diagnostic_name='common_mvdr_diagnostics.json')
