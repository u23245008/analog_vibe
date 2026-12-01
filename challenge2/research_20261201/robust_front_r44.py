"""Robust complex Huber pooling of independent Noisy references, 64ms analysis."""
import sys
import common_blue_r17 as q
from common_blue_r17 import R
import inspect,json
import numpy as np
from scipy.signal import stft,istft

if __name__=='__main__':
 q.enc=lambda x:stft(x,nperseg=1024,noverlap=896)[2];q.dec=lambda z:istft(z,nperseg=1024,noverlap=896)[1][:48000]
 source=inspect.getsource(q.estimate);needle='means.append((w*A[group]).sum(axis=0)/(sw+1e-20));effective.append(sw*sw/((w*w).sum(axis=0)+1e-20))';assert source.count(needle)==1
 replacement='''base_weights=w.copy();mu=(w*A[group]).sum(axis=0)/(sw+1e-20)
  for iteration in range(4):
   residual=abs(A[group]-mu);scale=np.sqrt((base_weights*residual**2).sum(axis=0)/(base_weights.sum(axis=0)+1e-20));w=base_weights*np.minimum(1.,1.25*scale[None,:]/(residual+1e-15));sw=w.sum(axis=0);mu=(w*A[group]).sum(axis=0)/(sw+1e-20)
  means.append(mu);effective.append(sw*sw/((w*w).sum(axis=0)+1e-20))'''
 namespace=dict(q.__dict__);exec(compile(source.replace(needle,replacement),__file__,'exec'),namespace);estimate=namespace['estimate'];estimate.description='64ms split independent-reference complex Huber pooling; four IRLS updates with fixed inverse-private-voice weights; Noisy-only bounded transfer and uncertainty shrinkage'
 q.main(estimator=estimate,prefix='r44_huber',root_name='research_r44',diagnostic_name='huber_diagnostics.json',probe_path=R/'research_r18/expanded_probe.json',top_threshold=.6,reference_threshold=.35)
 for suffix in ['front75','front100','front115','delta25','delta50','delta75']:
  p=R/'runs'/('r44_huber_'+suffix)/'inference_complete.json';m=json.loads(p.read_text());m.update({'analysis_fft':1024,'analysis_hop':128,'huber_iterations':4,'huber_scale_factor':1.25,'reference_speech_source':'Original frozen Train-Noisy-only bank for controlled pooling comparison'});p.write_text(json.dumps(m,indent=2))
