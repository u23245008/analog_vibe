"""Bounded physical residual phase recovery; magnitude and voice level preserved."""
import sys
from pathlib import Path
import sys,json,shutil
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import numpy as np,soundfile as sf
from scipy.signal import stft,istft
from scipy.ndimage import gaussian_filter

def main():
 base='r26_complement_a25_p100';front='r18_expand_front100';ms=[json.loads((R/'runs'/n/'inference_complete.json').read_text()) for n in [base,front]];assert all(m['complete'] and not m['provided_clean_used_in_inference'] for m in ms);names=sorted(ms[0]['input_files']);assert set(names)==set(ms[1]['input_files']);eligible=set(ms[1]['eligible_files']);strengths=[.25,.5,1.]
 for s in strengths:
  out=R/'runs'/f'r32_physical_phase{round(s*100)}';out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
 for name in names:
  if name not in eligible:
   for s in strengths:shutil.copyfile(R/'runs'/base/name,R/'runs'/f'r32_physical_phase{round(s*100)}'/name)
   continue
  b,sr=sf.read(R/'runs'/base/name,dtype='float64');z,zsr=sf.read(R/'runs'/front/name,dtype='float64');assert sr==zsr==16000 and b.shape==z.shape==(48000,);B,Z=[stft(v,nperseg=512,noverlap=384)[2] for v in [b,z]];smooth=lambda a:gaussian_filter(a,(1.,3.));cross=B*Z.conj();coh=np.clip(abs(smooth(cross.real)+1j*smooth(cross.imag))**2/(smooth(abs(B)**2)*smooth(abs(Z)**2)+1e-20),0,1);speech=smooth(abs(B)**2)/(smooth(abs(B)**2)+smooth(abs(Z-B)**2)+1e-20);gate=coh**2*speech;delta=np.clip(np.angle(Z*B.conj()),-np.pi/9,np.pi/9)
  for s in strengths:
   Y=abs(B)*np.exp(1j*(np.angle(B)+s*gate*delta));y=istft(Y,nperseg=512,noverlap=384)[1][:48000];y*=np.sqrt((np.mean(b*b)+1e-20)/(np.mean(y*y)+1e-20));y*=min(1.,.999/max(float(abs(y).max()),1e-12));assert np.isfinite(y).all();sf.write(R/'runs'/f'r32_physical_phase{round(s*100)}'/name,y,16000,subtype='PCM_16')
 for s in strengths:
  tag=f'r32_physical_phase{round(s*100)}';(R/'runs'/tag/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':[base,front],'method':'Phase-only bounded correction towards physical Noisy minus independently estimated common noise; magnitude preserved, coherence and speech-presence gate','strength':s,'maximum_phase_change_degrees':20*s,'reference_gain_or_time_fitted':False,'fixed_global_recipe':True,'Noisy_derived_baseline_rms_preserved':True,'hard_band_cut':False},indent=2));print(tag,flush=True)
if __name__=='__main__':main()
