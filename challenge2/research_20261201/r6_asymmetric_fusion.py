"""Noisy-supported asymmetric spectral fusion for residual noise control.
Global rules, no reference audio, metric files, or per-file oracle routing.
"""
import sys
from pathlib import Path
import sys,json,argparse
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import numpy as np,soundfile as sf
from scipy.signal import stft,istft
from scipy.ndimage import gaussian_filter
def main():
 p=argparse.ArgumentParser();p.add_argument('--noisy',type=Path,required=True);a=p.parse_args();assert a.noisy.name=='noisy'
 parents=['r5_final_merge_envelope100','r6_gap_predictor'];meta=[json.loads((R/'runs'/n/'inference_complete.json').read_text()) for n in parents];names=sorted(meta[0]['input_files']);assert len(names)==164 and all(m['complete'] and m['provided_clean_used_in_inference'] is False and set(m['input_files'])==set(names) for m in meta)
 recipes=[(mode,upper) for mode in ['asymmetric','noise_supported','restore_gated'] for upper in [.5,.75,.9]]
 def tag(r):return f'r6_asym_{r[0]}{int(r[1]*100)}'
 for r in recipes:
  d=R/'runs'/tag(r);d.mkdir(exist_ok=True);assert not (d/'inference_complete.json').exists()
 for name in names:
  b,sr=sf.read(R/'runs'/parents[0]/name,dtype='float64');e,esr=sf.read(R/'runs'/parents[1]/name,dtype='float64');n,nsr=sf.read(a.noisy/name,dtype='float64');assert sr==esr==nsr==16000 and b.shape==e.shape==n.shape
  rms=lambda z:np.sqrt(np.mean(z*z)+1e-20)
  e*=rms(b)/rms(e)
  B,E,N=[stft(z,nperseg=400,noverlap=300)[2] for z in [b,e,n]];A=abs(B);EM=abs(E)
  # Only the input observation and frozen estimate determine speech support.
  input_gain=np.clip(np.dot(n,e)/(np.dot(e,e)+1e-12),.5,2.)
  signal=gaussian_filter(abs(input_gain*E)**2,(1.,2.));total=gaussian_filter(abs(N)**2,(1.,2.))
  support=np.clip((signal/(total+1e-12)-.05)/.45,0.,1.)
  lower=EM<A
  for r in recipes:
   mode,upper=r
   suppress=upper if mode=='asymmetric' else .25+(upper-.25)*(1-support)
   restore=.25*support if mode=='restore_gated' else .25
   alpha=np.where(lower,suppress,restore)
   target=np.sqrt((1-alpha)*A*A+alpha*EM*EM)
   lr=np.log(target+1e-9)-np.log(A+1e-9)
   # Bound and smooth changes to avoid isolated musical tones.
   lr=gaussian_filter(np.clip(lr,-3*np.log(10)/20,3*np.log(10)/20),(.5,.5))
   y=istft(B*np.exp(lr),nperseg=400,noverlap=300)[1][:len(b)];y*=rms(b)/rms(y);y*=min(1.,.999/max(float(abs(y).max()),1e-12))
   assert y.shape==b.shape and np.isfinite(y).all();sf.write(R/'runs'/tag(r)/name,y,sr,subtype='PCM_16')
 for r in recipes:
  (R/'runs'/tag(r)/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':parents,'method':'Bounded asymmetric model-power fusion with Noisy-only speech support','mode':r[0],'maximum_suppression_expert_alpha':r[1],'restoration_expert_alpha':.25,'delta_db_bound':3,'log_gain_smoothing_bins_frames':[.5,.5],'fixed_global_recipe':True,'Noisy_derived_baseline_rms_preserved':True,'reference_gain_or_time_fitted':False},indent=2));print(tag(r),flush=True)
if __name__=='__main__':main()
