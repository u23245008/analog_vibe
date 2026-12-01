"""Broad, nonzero high shelves and expert-protected high-band attenuation.
No hard bandwidth truncation; all levels/statistics are Noisy-derived.
"""
import sys
from pathlib import Path
import sys,json
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import numpy as np,soundfile as sf
from scipy.signal import stft,istft
from scipy.ndimage import gaussian_filter
def main():
 parents=['r4_review_context_delta_envelope100','r4_loco_tta'];ms=[json.loads((R/'runs'/n/'inference_complete.json').read_text()) for n in parents]
 names=sorted(ms[0]['input_files']);assert len(names)==164 and all(m['complete'] and m['provided_clean_used_in_inference'] is False and set(m['input_files'])==set(names) for m in ms)
 recipes=[(pivot,db,mode) for pivot in [3000,4000,5000] for db in [3.,6.] for mode in ['shelf','protected']]
 def tag(r):return f'r5_high_{r[2]}_{r[0]}_{int(r[1])}'
 recipes=[r for r in recipes if not (R/'runs'/tag(r)/'inference_complete.json').exists()]
 for r in recipes:(R/'runs'/tag(r)).mkdir(exist_ok=True)
 for name in names:
  b,sr=sf.read(R/'runs'/parents[0]/name,dtype='float32');e,esr=sf.read(R/'runs'/parents[1]/name,dtype='float32');assert sr==esr==16000 and b.shape==e.shape
  B,E=[stft(x,nperseg=400,noverlap=300)[2] for x in [b,e]];freq=np.arange(201)[:,None]*40.
  power=lambda x:gaussian_filter(np.abs(x)**2,(1.5,2.))
  excess=np.clip(1.-power(E)/(power(B)+1e-12),0.,1.)
  low=.5/(1.+(freq/350.)**4)
  for r in recipes:
   pivot,db,mode=r;high=(freq/pivot)**4/(1.+(freq/pivot)**4)
   profile=low-db*high*(excess if mode=='protected' else 1.)
   y=istft(B*10**(profile/20.),nperseg=400,noverlap=300)[1][:len(b)]
   y*=np.sqrt((np.mean(b.astype(np.float64)**2)+1e-20)/(np.mean(y.astype(np.float64)**2)+1e-20));y*=min(1.,.999/max(float(np.abs(y).max()),1e-12))
   assert y.shape==b.shape and np.isfinite(y).all();sf.write(R/'runs'/tag(r)/name,y,sr,subtype='PCM_16')
 for r in recipes:
  (R/'runs'/tag(r)/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':parents,'pivot_hz':r[0],'maximum_high_attenuation_db':r[1],'mode':r[2],'low_shelf_db':.5,'Noisy_derived_baseline_rms_preserved':True,'hard_bandwidth_truncation':False,'fixed_global_recipe':True,'reference_gain_or_time_fitted':False,'listening_approval_required_for_adoption':True},indent=2));print(tag(r),flush=True)
if __name__=='__main__':main()
