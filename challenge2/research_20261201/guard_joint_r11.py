"""Constrain final spectral changes relative to the original Noisy-derived baseline."""
import sys
from pathlib import Path
import sys,json
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import numpy as np,soundfile as sf
from scipy.signal import stft,istft
parents=['r9_consensus_decoupled_a25_p100','r11_joint_r11'];ms=[json.loads((R/'runs'/p/'inference_complete.json').read_text()) for p in parents];names=sorted(ms[0]['input_files']);assert len(names)==164 and all(m['complete'] and not m['provided_clean_used_in_inference'] and set(m['input_files'])==set(names) for m in ms);out=R/'runs/r11_joint_guarded';out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
for name in names:
 waves=[sf.read(R/'runs'/p/name,dtype='float64') for p in parents];b,sr=waves[0];e,esr=waves[1];assert sr==esr==16000 and b.shape==e.shape==(48000,);B,E=[stft(x,nperseg=400,noverlap=300)[2] for x in [b,e]];magnitude=abs(B)*np.clip(abs(E)/(abs(B)+1e-15),10**(-1/20),10**(1/20));phase=np.angle(B)+np.clip(np.angle(E*B.conj()),-np.pi/9,np.pi/9);y=istft(magnitude*np.exp(1j*phase),nperseg=400,noverlap=300)[1][:len(b)];y*=np.sqrt((np.mean(b*b)+1e-20)/(np.mean(y*y)+1e-20));y*=min(1.,.999/max(float(abs(y).max()),1e-12));assert np.isfinite(y).all() and y.shape==b.shape;sf.write(out/name,y,sr,subtype='PCM_16')
(out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':parents,'phase_delta_limit_degrees':20,'magnitude_delta_limit_db':1,'Noisy_derived_baseline_rms_preserved':True,'reference_gain_or_time_fitted':False,'fixed_global_recipe':True},indent=2));print(out.name,flush=True)
