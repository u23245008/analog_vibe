"""Bounded cross-model residual cleanup; Noisy and completed estimates only."""
import sys
from pathlib import Path
import sys,json,argparse
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import numpy as np,soundfile as sf
from scipy.signal import stft,istft
from scipy.ndimage import uniform_filter

def main():
 p=argparse.ArgumentParser();p.add_argument('--expert',default='r15_sb_ode8');a=p.parse_args();assert Path(a.expert).name==a.expert
 base='r11_joint_r11';parents=[base,a.expert];meta=[json.loads((R/'runs'/n/'inference_complete.json').read_text()) for n in parents];names=sorted(meta[0]['input_files']);assert len(names)==164 and all(m['complete'] and not m['provided_clean_used_in_inference'] and set(m['input_files'])==set(names) for m in meta)
 data=Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root'])/'validation/noisy';recipes=[(s,p) for s in [.25,.5,1.] for p in [0.,.25]];tag=a.expert+'_consensus'
 def smooth(x):return uniform_filter(x,size=(3,5),mode='nearest')
 for strength,phase in recipes:
  out=R/'runs'/f'{tag}_s{int(strength*100)}_p{int(phase*100)}';out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
 for name in names:
  x,sr=sf.read(data/name,dtype='float32');b,bsr=sf.read(R/'runs'/base/name,dtype='float32');e,esr=sf.read(R/'runs'/a.expert/name,dtype='float32');assert sr==bsr==esr==16000 and x.shape==b.shape==e.shape==(48000,)
  X,B,E=[stft(v,nperseg=400,noverlap=300)[2] for v in [x,b,e]];bp=smooth(abs(B)**2);ep=smooth(abs(E)**2);rp=smooth(abs(X-B)**2);cross=B*np.conj(E);coherence=np.clip(abs(smooth(cross.real)+1j*smooth(cross.imag))/np.sqrt(bp*ep+1e-20),0,1);speech=bp/(bp+rp+1e-20)
  # Reduce only where the independent enhancer also estimates less energy.
  ratio=np.clip(np.sqrt(ep/(bp+1e-20)),10**(-1.5/20),1);gate=(1-speech)*coherence**2;delta=np.clip(np.angle(E*np.conj(B)),-np.pi/9,np.pi/9)
  for strength,phase in recipes:
   gain=np.exp(strength*gate*np.log(ratio));z=abs(B)*gain*np.exp(1j*(np.angle(B)+phase*coherence**2*speech*delta));y=istft(z,nperseg=400,noverlap=300)[1][:48000];y*=np.sqrt((np.mean(b.astype('float64')**2)+1e-20)/(np.mean(y.astype('float64')**2)+1e-20));y*=min(1.,.999/max(float(abs(y).max()),1e-12));assert np.isfinite(y).all();sf.write(R/'runs'/f'{tag}_s{int(strength*100)}_p{int(phase*100)}'/name,y,sr,subtype='PCM_16')
 for strength,phase in recipes:
  name=f'{tag}_s{int(strength*100)}_p{int(phase*100)}';(R/'runs'/name/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':parents,'strength':strength,'phase_strength':phase,'fixed_global_recipe':True,'reference_gain_or_time_fitted':False,'Noisy_derived_baseline_rms_preserved':True,'method':'Cross-model coherent attenuation; floor -1.5dB, phase changes at most 5 degrees, no hard band cut'},indent=2));print(name,flush=True)
if __name__=='__main__':main()
