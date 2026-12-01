"""Smooth three-band expert fusion; fixed recipes, no reference access.
All bands remain nonzero. Only the expert share changes with frequency.
"""
import sys
from pathlib import Path
import sys,json
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import numpy as np,soundfile as sf
from scipy.signal import stft,istft
parents=['r5_final_merge_envelope100','r6_gap_predictor'];ms=[json.loads((R/'runs'/n/'inference_complete.json').read_text()) for n in parents];names=sorted(ms[0]['input_files']);assert len(names)==164 and all(m['complete'] and m['provided_clean_used_in_inference'] is False and set(m['input_files'])==set(names) for m in ms)
recipes=[(.1,.25,.5),(.5,.25,.1),(.1,.5,.1),(.25,.5,.25),(.25,.1,.5),(.5,.1,.25),(.35,.35,.35),(.5,.5,.25),(.25,.5,.5)]
def tag(r):return 'r6_band_'+'_'.join(str(int(v*100)) for v in r)
f=np.arange(201)[:,None]*40.;low=1/(1+(f/700)**4);high=(f/3000)**4/(1+(f/3000)**4);mid=np.maximum(1-low-high,0.);den=low+mid+high
for r in recipes:
 d=R/'runs'/tag(r);d.mkdir(exist_ok=True);assert not (d/'inference_complete.json').exists()
for name in names:
 b,sr=sf.read(R/'runs'/parents[0]/name,dtype='float64');e,esr=sf.read(R/'runs'/parents[1]/name,dtype='float64');assert sr==esr==16000 and b.shape==e.shape
 rms=lambda x:np.sqrt(np.mean(x*x)+1e-20)
 e*=rms(b)/rms(e);B,E=[stft(x,nperseg=400,noverlap=300)[2] for x in [b,e]]
 for r in recipes:
  alpha=(r[0]*low+r[1]*mid+r[2]*high)/den;mag=np.sqrt((1-alpha)*abs(B)**2+alpha*abs(E)**2);y=istft(mag*np.exp(1j*np.angle(B)),nperseg=400,noverlap=300)[1][:len(b)];y*=rms(b)/rms(y);y*=min(1.,.999/max(float(abs(y).max()),1e-12));assert y.shape==b.shape and np.isfinite(y).all();sf.write(R/'runs'/tag(r)/name,y,sr,subtype='PCM_16')
for r in recipes:
 (R/'runs'/tag(r)/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':parents,'method':'Smooth low/mid/high frequency-dependent power fusion','expert_weights_low_mid_high':r,'crossover_hz':[700,3000],'phase':'baseline','hard_bandwidth_truncation':False,'Noisy_derived_baseline_rms_preserved':True,'fixed_global_recipe':True,'reference_gain_or_time_fitted':False},indent=2));print(tag(r),flush=True)
