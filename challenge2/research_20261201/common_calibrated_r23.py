"""Noisy-only absolute common-noise gain plus a local bounded Wiener transfer.
Corrects reference scale using cross-group signal power, not supplied Clean.
"""
import sys
from common_blue_r17 import R,estimate,main
import numpy as np
from scipy.ndimage import gaussian_filter
def estimate_calibrated(x,g,refs):
 r=estimate(x,g,refs,minimum_references=4,return_untrusted=True)
 if r is None:return None
 X,G,M=r['X'],r['G'],r['common_mean'];p=r['common_power'];u=r['uncertainty'];coh=r['reference_coherence'];smooth=lambda v:gaussian_filter(v,(1.,3.));weight=.05+.95*(p/(p+smooth(abs(G)**2)+1e-20))**2;cross=X*M.conj();gain=float(np.clip(np.sum(weight*cross.real)/(np.sum(weight*p)+1e-20),.25,1.5));den=smooth(weight*abs(M)**2)+smooth(weight*u)+1e-20;H=(smooth(weight*cross.real)+1j*smooth(weight*cross.imag))/den;H=np.clip(abs(H),gain*10**(-1.5/20),gain*10**(1.5/20))*np.exp(1j*np.clip(np.angle(H),-np.pi/12,np.pi/12));confidence=p/(p+u+1e-20)*np.sqrt(coh)*r['effective_reference_gate']*np.clip((coh-.1)/.3,0,1);noise=H*M*confidence;noise*=np.minimum(1.,1.75*abs(X-G)/(abs(noise)+1e-15));trusted=float(np.sum(confidence*p)/(np.sum(p)+1e-20))
 if trusted<.18 or confidence.mean()<.025:return None
 r.update(noise=noise,raw_template=H*M,confidence=confidence,trusted=trusted,mean_confidence=float(confidence.mean()),Noisy_only_absolute_noise_gain=gain);return r
estimate_calibrated.description='Split-reference Wiener confidence with Noisy-only absolute noise gain (.25..1.5) from cross-group common power, plus +/-1.5dB local transfer and conservative phase bound; no true reference fitting'
if __name__=='__main__':main(estimate_calibrated,prefix='r23_calibrated',root_name='research_r23',diagnostic_name='calibrated_diagnostics.json',probe_path=R/'research_r18/expanded_probe.json',top_threshold=.6,reference_threshold=.35)
