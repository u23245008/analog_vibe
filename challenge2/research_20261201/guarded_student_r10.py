"""Bound student-induced phase/magnitude changes using Noisy-derived disagreement only."""
import sys
from pathlib import Path
import sys,json
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import numpy as np,soundfile as sf
from scipy.signal import stft,istft
from scipy.ndimage import gaussian_filter
parents=['r9_consensus_decoupled_a25_p100','r10_student_consensus'];meta=[json.loads((R/'runs'/p/'inference_complete.json').read_text()) for p in parents];names=sorted(meta[0]['input_files']);assert len(names)==164 and all(m['complete'] and not m['provided_clean_used_in_inference'] and set(m['input_files'])==set(names) for m in meta)
modes=['coherence','phasebound','both'];tag=lambda mode:'r10_guarded_'+mode
for mode in modes:
 folder=R/'runs'/tag(mode);folder.mkdir(exist_ok=True);assert not (folder/'inference_complete.json').exists()
for name in names:
 waves=[sf.read(R/'runs'/p/name,dtype='float64') for p in parents];b,sr=waves[0];e,esr=waves[1];assert sr==esr==16000 and b.shape==e.shape==(48000,);B,E=[stft(x,nperseg=400,noverlap=300)[2] for x in [b,e]];power=lambda z:gaussian_filter(abs(z)**2,(1.,4.));cross=B*E.conj();cross=gaussian_filter(cross.real,(1.,4.))+1j*gaussian_filter(cross.imag,(1.,4.));coherence=np.clip(abs(cross)**2/(power(B)*power(E)+1e-20),0,1);confidence=.1+.9*coherence**2;angle=np.angle(E*B.conj())
 for mode in modes:
  trust=confidence if mode in ['coherence','both'] else np.ones_like(confidence);phase_change=np.clip(angle,-np.pi/9,np.pi/9) if mode in ['phasebound','both'] else angle;alpha=.1*trust;magnitude=np.sqrt((1-alpha)*abs(B)**2+alpha*abs(E)**2);Z=magnitude*np.exp(1j*(np.angle(B)+trust*phase_change));y=istft(Z,nperseg=400,noverlap=300)[1][:len(b)];y*=np.sqrt((np.mean(b*b)+1e-20)/(np.mean(y*y)+1e-20));y*=min(1.,.999/max(float(abs(y).max()),1e-12));assert np.isfinite(y).all() and y.shape==b.shape;sf.write(R/'runs'/tag(mode)/name,y,sr,subtype='PCM_16')
for mode in modes:
 (R/'runs'/tag(mode)/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':parents,'fixed_global_recipe':True,'reference_gain_or_time_fitted':False,'mode':mode,'coherence_confidence':'.1+.9*local_coherence_squared','magnitude_expert_share_before_confidence':.1,'phase_delta_bound_degrees':20 if mode in ['phasebound','both'] else None,'Noisy_derived_baseline_rms_preserved':True},indent=2));print(tag(mode),flush=True)
