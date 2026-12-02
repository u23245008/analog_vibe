"""Independent-reference instrumental calibration of frozen-model noise residuals.
Cross-group raw/residual spectra estimate the residual attenuation without using
query speech targets. Corrected residual means reduce private reference voices.
"""
import sys
from common_blue_r17 import R,N,enc,main
import numpy as np
from scipy.ndimage import gaussian_filter
def estimate_instrumental(x,g,refs):
 u=x-g;A=[];V=[];S=[]
 for raw,voice,lag,quality in refs:
  lo=max(0,lag);hi=min(N,N+lag);sb=max(0,-lag);q=raw[sb:sb+hi-lo];target=u[lo:hi];dot=float(np.dot(q,target));corr=dot/np.sqrt(np.dot(q,q)*np.dot(target,target)+1e-20);scale=dot/(np.dot(target,target)+1e-20)
  if abs(corr)<.15 or abs(scale)<1e-6:continue
  a=np.zeros(N);v=np.zeros(N);support=np.zeros(N);a[lo:hi]=q/scale;v[lo:hi]=voice[sb:sb+hi-lo]/scale;support[lo:hi]=1.;A.append(enc(a));V.append(enc(v));S.append(np.clip(abs(enc(support)[0]),0,1)[None])
 if len(A)<4:return None
 A=np.stack(A);V=np.stack(V);S=np.stack(S);D=A-V;smooth=lambda v:gaussian_filter(v,(1.,6.));pn=gaussian_filter(abs(D)**2,(0,1.,3.));pv=gaussian_filter(abs(V)**2,(0,1.,3.));W=S/(pv+.1*pn+1e-14);means=[];residuals=[];effective=[]
 for idx in [np.arange(0,len(A),2),np.arange(1,len(A),2)]:
  w=W[idx];w/=np.maximum(np.max(w,axis=0,keepdims=True),1e-20);w=np.minimum(w,.5*np.sum(w,axis=0,keepdims=True)+1e-15);sw=w.sum(axis=0);means.append((w*A[idx]).sum(axis=0)/(sw+1e-20));residuals.append((w*D[idx]).sum(axis=0)/(sw+1e-20));effective.append(sw*sw/((w*w).sum(axis=0)+1e-20))
 a1,a2=means;d1,d2=residuals;cross=d1*d2.conj();C=smooth(cross.real)+1j*smooth(cross.imag);den=abs(C)**2+.05*smooth(abs(d1)**2)*smooth(abs(d2)**2)+1e-20;c1=a1*d2.conj();c2=a2*d1.conj();H1=(smooth(c1.real)+1j*smooth(c1.imag))*C.conj()/den;H2=(smooth(c2.real)+1j*smooth(c2.imag))*C/den
 def bounded(h):return np.clip(abs(h),.5,3.)*np.exp(1j*np.clip(np.angle(h),-np.pi/6,np.pi/6))
 m1=bounded(H1)*d1;m2=bounded(H2)*d2;M=.5*(m1+m2);cross=m1*m2.conj();common=np.maximum(smooth(cross.real),0);uncertainty=.25*smooth(abs(m1-m2)**2);coherence=np.clip(abs(smooth(cross.real)+1j*smooth(cross.imag))**2/(smooth(abs(m1)**2)*smooth(abs(m2)**2)+1e-20),0,1);confidence=common/(common+2*uncertainty+1e-20)*coherence*np.clip((np.minimum(*effective)-1)/1.5,0,1)
 X,G=enc(x),enc(g);speech_gate=common/(common+smooth(abs(G)**2)+1e-20);fit=.05+.95*speech_gate**2;C=X*M.conj();den=smooth(fit*abs(M)**2)+smooth(fit*uncertainty)+1e-20;H=(smooth(fit*C.real)+1j*smooth(fit*C.imag))/den;H=np.clip(abs(H),10**(-1.5/20),10**(1.5/20))*np.exp(1j*np.clip(np.angle(H),-np.pi/12,np.pi/12));noise=H*M*confidence;noise*=np.minimum(1.,1.75*abs(X-G)/(abs(noise)+1e-15));trusted=float(np.sum(confidence*common)/(np.sum(common)+1e-20))
 if trusted<.18 or confidence.mean()<.025:return None
 assert np.isfinite(noise).all();return {'X':X,'G':G,'noise':noise,'raw_template':H*M,'confidence':confidence,'references':len(A),'trusted':trusted,'mean_confidence':float(confidence.mean())}
estimate_instrumental.description='Independent-reference instrumental cross-spectrum calibration of noise residuals; separate raw and frozen speech estimates; minimum four independent references; bounded phase/gain'
if __name__=='__main__':main(estimate_instrumental,prefix='r20_instrumental',root_name='research_r20',diagnostic_name='instrumental_diagnostics.json',probe_path=R/'research_r18/expanded_probe.json',top_threshold=.6,reference_threshold=.35)
