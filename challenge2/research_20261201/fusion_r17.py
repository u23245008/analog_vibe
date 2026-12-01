"""Fixed global magnitude/phase fusion, bit-exact baseline fallback if estimates agree."""
import sys
from pathlib import Path
import sys,json,argparse,shutil
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import numpy as np,soundfile as sf
from scipy.signal import stft,istft
def main():
 p=argparse.ArgumentParser();p.add_argument('--expert',required=True);p.add_argument('--base',default='r11_joint_r11');p.add_argument('--tag',required=True);p.add_argument('--magnitudes',nargs='+',type=float,default=[.1,.25,.5]);p.add_argument('--phases',nargs='+',type=float,default=[.5,1.]);a=p.parse_args();assert all(Path(n).name==n for n in [a.base,a.expert,a.tag]);ms=[json.loads((R/'runs'/n/'inference_complete.json').read_text()) for n in [a.base,a.expert]];assert all(m['complete'] and not m['provided_clean_used_in_inference'] for m in ms);names=sorted(ms[0]['input_files']);assert set(names)==set(ms[1]['input_files']);recipes=[(x,y) for x in a.magnitudes for y in a.phases];assert all(0<=v<=1 for r in recipes for v in r)
 for x,y in recipes:(R/'runs'/f'{a.tag}_a{round(x*100)}_p{round(y*100)}').mkdir(exist_ok=True);assert not (R/'runs'/f'{a.tag}_a{round(x*100)}_p{round(y*100)}'/'inference_complete.json').exists()
 for name in names:
  b,sr=sf.read(R/'runs'/a.base/name,dtype='float32');e,esr=sf.read(R/'runs'/a.expert/name,dtype='float32');assert sr==esr==16000 and b.shape==e.shape
  if np.array_equal(b,e):
   for x,y in recipes:shutil.copyfile(R/'runs'/a.base/name,R/'runs'/f'{a.tag}_a{round(x*100)}_p{round(y*100)}'/name)
   continue
  B,E=[stft(v,nperseg=400,noverlap=300)[2] for v in [b,e]]
  for x,y in recipes:
   mag=np.sqrt((1-x)*abs(B)**2+x*abs(E)**2);phase=np.angle((1-y)*B+y*E);v=istft(mag*np.exp(1j*phase),nperseg=400,noverlap=300)[1][:len(b)];v*=np.sqrt((np.mean(b.astype('float64')**2)+1e-20)/(np.mean(v.astype('float64')**2)+1e-20));v*=min(1.,.999/max(float(abs(v).max()),1e-12));assert np.isfinite(v).all();sf.write(R/'runs'/f'{a.tag}_a{round(x*100)}_p{round(y*100)}'/name,v,sr,subtype='PCM_16')
 for x,y in recipes:
  tag=f'{a.tag}_a{round(x*100)}_p{round(y*100)}';(R/'runs'/tag/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':[a.base,a.expert],'magnitude_expert_alpha':x,'complex_phase_expert_beta':y,'reference_gain_or_time_fitted':False,'fixed_global_recipe':True,'Noisy_derived_baseline_rms_preserved':True,'identical_estimate_fallback':'Exact baseline bytes'},indent=2));print(tag,flush=True)
if __name__=='__main__':main()
