"""Noisy-only relative reference-channel calibration before common-noise pooling."""
import sys
import common_blue_r17 as q
from common_blue_r17 import R
import inspect,json
import numpy as np
from scipy.signal import stft,istft

if __name__=='__main__':
 q.enc=lambda x:stft(x,nperseg=1024,noverlap=896)[2];q.dec=lambda z:istft(z,nperseg=1024,noverlap=896)[1][:48000];source=inspect.getsource(q.estimate);needle='means=[];effective=[]';assert source.count(needle)==1
 replacement='''Xq,Gq=enc(x),enc(g);Uq=Xq-Gq;nu=smooth(abs(Uq)**2);sp=smooth(abs(Gq)**2);fit=(nu/(nu+sp+1e-20))**2;crossq=(S*fit[None,:,:]*A*Uq.conj()[None,:,:]).sum(axis=2);eu=(S*fit[None,:,:]*abs(Uq)[None,:,:]**2).sum(axis=2);ea=(S*fit[None,:,:]*abs(A)**2).sum(axis=2);h=crossq/(eu+1e-20);med=np.median(h.real,axis=0)+1j*np.median(h.imag,axis=0);relative=h*med.conj()[None,:]/(abs(med)[None,:]**2+1e-20);coh=np.clip(abs(crossq)**2/(eu*ea+1e-20),0,1);gate=np.clip((coh-.3)/.5,0,1)**2;relative=np.clip(abs(relative),.7,1.4)*np.exp(1j*np.clip(np.angle(relative),-np.pi/12,np.pi/12));steering=1+gate*(relative-1);A=A/steering[:,:,None];V=V/steering[:,:,None];pn=gaussian_filter(abs(A-V)**2,(0,1.,3.));pv=gaussian_filter(abs(V)**2,(0,1.,3.));weights=S/(pv+.1*pn+1e-14)
 means=[];effective=[]'''
 namespace=dict(q.__dict__);exec(compile(source.replace(needle,replacement),__file__,'exec'),namespace);estimate=namespace['estimate'];estimate.description='64ms common-noise estimation with Noisy-residual-derived relative reference-channel gain/phase calibration; amplitude .7..1.4 and phase +/-15deg, coherence confidence, no reference target'
 q.main(estimator=estimate,prefix='r45_steering',root_name='research_r45',diagnostic_name='steering_diagnostics.json',probe_path=R/'research_r18/expanded_probe.json',top_threshold=.6,reference_threshold=.35)
 for suffix in ['front75','front100','front115','delta25','delta50','delta75']:
  p=R/'runs'/('r45_steering_'+suffix)/'inference_complete.json';m=json.loads(p.read_text());m.update({'analysis_fft':1024,'analysis_hop':128,'relative_gain_bounds':[.7,1.4],'relative_phase_limit_degrees':15,'calibration_source':'Observed Noisy and frozen Noisy-only speech estimate','query_filename_or_noise_label_used_for_rule':False});p.write_text(json.dumps(m,indent=2))
