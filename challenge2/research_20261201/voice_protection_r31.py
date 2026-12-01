"""Noisy-only speech dominance protects clear speech from extra processing."""
import sys
from pathlib import Path
import sys,json,shutil
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import numpy as np,soundfile as sf
from scipy.signal import stft,istft
from scipy.ndimage import gaussian_filter

def main():
 base='r11_joint_r11';expert='r26_complement_a25_p100';guide='r9_gap_exact';parents=[base,expert,guide];ms=[json.loads((R/'runs'/n/'inference_complete.json').read_text()) for n in parents];assert all(m['complete'] and not m['provided_clean_used_in_inference'] for m in ms);names=sorted(ms[0]['input_files']);assert all(set(m['input_files'])==set(names) for m in ms);data=Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root']);recipes=[(f,p) for f in [.25,.5,.75] for p in [.5,1.]]
 def tag(f,p):return f'r31_voice_f{round(f*100)}_p{round(p*100)}'
 for f,p in recipes:
  out=R/'runs'/tag(f,p);out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
 for name in names:
  b,sr=sf.read(R/'runs'/base/name,dtype='float64');e,esr=sf.read(R/'runs'/expert/name,dtype='float64');assert sr==esr==16000 and b.shape==e.shape==(48000,)
  if np.array_equal(b,e):
   for f,p in recipes:shutil.copyfile(R/'runs'/base/name,R/'runs'/tag(f,p)/name)
   continue
  x,xsr=sf.read(data/'validation/noisy'/name,dtype='float64');g,gsr=sf.read(R/'runs'/guide/name,dtype='float64');assert xsr==gsr==sr and x.shape==g.shape==b.shape;B,E,X,G=[stft(v,nperseg=400,noverlap=300)[2] for v in [b,e,x,g]];smooth=lambda a:gaussian_filter(a,(1.,4.));noise=smooth(abs(X-G)**2);speech=smooth(abs(G)**2);background=np.clip(noise/(noise+speech+1e-20),0,1)
  for floor,power in recipes:
   w=floor+(1-floor)*background**power;mag=np.sqrt((1-w)*abs(B)**2+w*abs(E)**2);phase=np.angle((1-w)*B+w*E);y=istft(mag*np.exp(1j*phase),nperseg=400,noverlap=300)[1][:48000];y*=np.sqrt((np.mean(b*b)+1e-20)/(np.mean(y*y)+1e-20));y*=min(1.,.999/max(float(abs(y).max()),1e-12));assert np.isfinite(y).all();sf.write(R/'runs'/tag(floor,power)/name,y,16000,subtype='PCM_16')
 for f,p in recipes:
  (R/'runs'/tag(f,p)/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':parents,'method':'Noisy-only speech dominance gate bounds additional processing on clear speech, preserves strong processing in noise-dominated bins','expert_weight_floor':f,'background_ratio_exponent':p,'fixed_global_recipe':True,'reference_gain_or_time_fitted':False,'Noisy_derived_baseline_rms_preserved':True,'hard_band_cut':False},indent=2));print(tag(f,p),flush=True)
if __name__=='__main__':main()
