"""Keep the successful restoration unchanged; strengthen noise-only reductions.
All statistics and levels come exclusively from eligible Noisy-derived WAVs.
"""
import sys
from pathlib import Path
import sys,json
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import numpy as np,soundfile as sf
from scipy.signal import stft,istft
from scipy.ndimage import gaussian_filter
parents=['r5_final_merge_envelope100','r6_gap_predictor'];metas=[json.loads((R/'runs'/n/'inference_complete.json').read_text()) for n in parents];names=sorted(metas[0]['input_files']);assert len(names)==164 and all(m['complete'] and m['provided_clean_used_in_inference'] is False and set(m['input_files'])==set(names) for m in metas)
recipes=[(down,sigma) for down in [.4,.6,.8] for sigma in [0.,.5]]
def tag(r):return f'r6_free_down{int(r[0]*100)}_smooth{int(r[1]*10)}'
for r in recipes:
 d=R/'runs'/tag(r);d.mkdir(exist_ok=True);assert not (d/'inference_complete.json').exists()
for n in names:
 b,sr=sf.read(R/'runs'/parents[0]/n,dtype='float64');e,esr=sf.read(R/'runs'/parents[1]/n,dtype='float64');assert sr==esr==16000 and b.shape==e.shape
 rms=lambda z:np.sqrt(np.mean(z*z)+1e-20)
 e*=rms(b)/rms(e);B,E=[stft(z,nperseg=400,noverlap=300)[2] for z in [b,e]];A=abs(B);EM=abs(E)
 for r in recipes:
  down,sigma=r;alpha=np.where(EM<A,down,.25);mag=np.sqrt((1-alpha)*A*A+alpha*EM*EM);lr=np.log(mag+1e-9)-np.log(A+1e-9)
  negative=np.maximum(np.minimum(lr,0.),-6*np.log(10)/20)
  if sigma:negative=gaussian_filter(negative,(sigma,sigma))
  Z=B*np.exp(negative+np.maximum(lr,0.));y=istft(Z,nperseg=400,noverlap=300)[1][:len(b)];y*=rms(b)/rms(y);y*=min(1.,.999/max(float(abs(y).max()),1e-12));assert y.shape==b.shape and np.isfinite(y).all();sf.write(R/'runs'/tag(r)/n,y,sr,subtype='PCM_16')
for r in recipes:
 (R/'runs'/tag(r)/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':parents,'method':'Asymmetric power fusion retaining successful positive restoration; bounded negative-only smoothing','reduction_expert_alpha':r[0],'restoration_expert_alpha':.25,'negative_log_gain_smoothing':r[1],'maximum_extra_attenuation_db':6,'phase':'baseline','Noisy_derived_baseline_rms_preserved':True,'fixed_global_recipe':True,'reference_gain_or_time_fitted':False},indent=2));print(tag(r),flush=True)
