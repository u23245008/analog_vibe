"""Bounded spectral dynamic-range expansion using output statistics only."""
import sys
from pathlib import Path
import sys,json,argparse
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import numpy as np,soundfile as sf
from scipy.signal import stft,istft
from scipy.ndimage import gaussian_filter
def main():
 p=argparse.ArgumentParser();p.add_argument('--base',default='r4_review_context_delta_envelope100');p.add_argument('--tag',default='r5_expand');a=p.parse_args()
 assert all(Path(n).name==n for n in [a.base,a.tag])
 meta=json.loads((R/'runs'/a.base/'inference_complete.json').read_text());assert meta['complete'] and meta['provided_clean_used_in_inference'] is False;names=sorted(meta['input_files']);assert len(names)==164
 recipes=[(mode,s) for mode in ['file','frame','band'] for s in [.02,.05,.1,.2]]
 def tag(r):return f'{a.tag}_{r[0]}{int(r[1]*100)}'
 recipes=[r for r in recipes if not (R/'runs'/tag(r)/'inference_complete.json').exists()]
 for r in recipes:(R/'runs'/tag(r)).mkdir(exist_ok=True)
 for name in names:
  b,sr=sf.read(R/'runs'/a.base/name,dtype='float32');assert sr==16000
  B=stft(b,nperseg=400,noverlap=300)[2];m=np.abs(B)
  refs={'file':np.max(m),'frame':np.max(m,axis=0,keepdims=True),'band':np.quantile(m,.95,axis=1,keepdims=True)}
  for r in recipes:
   mode,s=r;gain=np.exp(gaussian_filter(np.clip(s*np.log((m+1e-10)/(refs[mode]+1e-10)),np.log(.5),0.),(.5,.5)))
   y=istft(B*gain,nperseg=400,noverlap=300)[1][:len(b)]
   y*=np.sqrt((np.mean(b.astype(np.float64)**2)+1e-20)/(np.mean(y.astype(np.float64)**2)+1e-20));y*=min(1.,.999/max(float(np.abs(y).max()),1e-12))
   assert y.shape==b.shape and np.isfinite(y).all();sf.write(R/'runs'/tag(r)/name,y,sr,subtype='PCM_16')
 for r in recipes:
  (R/'runs'/tag(r)/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':[a.base],'mode':r[0],'strength':r[1],'gain_limits':[.5,1.],'Noisy_derived_baseline_rms_preserved':True,'fixed_global_recipe':True,'reference_gain_or_time_fitted':False},indent=2));print(tag(r),flush=True)
if __name__=='__main__':main()
