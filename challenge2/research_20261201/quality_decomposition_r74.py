"""Remove long-term coloration from a Noisy-only learned quality correction."""
import sys
from pathlib import Path
import json,numpy as np,soundfile as sf
from scipy.signal import stft,istft
from scipy.ndimage import gaussian_filter,gaussian_filter1d
R=Path(__file__).resolve().parent
def main():
 base='r72_joint_wave_q50_level50';parents=[base,'r59_conservative_75','r65_bandnet'];ms=[json.loads((R/'runs'/p/'inference_complete.json').read_text()) for p in parents];names=sorted(ms[0]['input_files']);assert len(names)==164 and all(m['complete'] and not m['provided_clean_used_in_inference'] and set(m['input_files'])==set(names) for m in ms);recipes=[(kind,s) for kind in ['dynamic','broad','atten_dynamic'] for s in [.5,1.,2.]]
 def tag(k,s):return f'r74_{k}_{round(s*100)}'
 for k,s in recipes:
  out=R/'runs'/tag(k,s);out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
 for n in names:
  waves=[sf.read(R/'runs'/p/n,dtype='float64') for p in parents];assert all(sr==16000 and x.shape==(48000,) for x,sr in waves);b,o,c=[x for x,sr in waves];B,O,C=[stft(x,nperseg=512,noverlap=384)[2] for x in [b,o,c]];lr=gaussian_filter(np.log(abs(C)+1e-8)-np.log(abs(O)+1e-8),(.5,1.));weight=abs(O)**2;trend=(weight*lr).sum(axis=1)/(weight.sum(axis=1)+1e-20);trend=gaussian_filter1d(trend,3.);dynamic=lr-trend[:,None];broad=gaussian_filter(lr,(6.,1.));rms=lambda x:np.sqrt(np.mean(x*x)+1e-20)
  for kind,s in recipes:
   d=dynamic if kind=='dynamic' else (broad if kind=='broad' else np.minimum(dynamic,0));bound=np.log(10)/20;Y=B*np.exp(np.clip(s*d,-bound,bound));y=istft(Y,nperseg=512,noverlap=384)[1][:48000];y*=rms(b)/rms(y);y*=min(1.,.999/max(float(abs(y).max()),1e-12));assert np.isfinite(y).all();sf.write(R/'runs'/tag(kind,s)/n,y,16000,subtype='PCM_16')
 for kind,s in recipes:
  name=tag(kind,s);(R/'runs'/name/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':parents,'method':'Decompose learned Noisy-only gain into long-term coloration and local dynamics; preserve baseline phase and RMS','kind':kind,'strength':s,'maximum_gain_change_db':1.,'fixed_global_recipe':True,'reference_gain_or_time_fitted':False,'hard_output_band_cut':False},indent=2));print(name,flush=True)
 root=R/'research_r74';root.mkdir(exist_ok=True);(root/'outputs_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used':False,'candidates':[tag(*r) for r in recipes]}))
if __name__=='__main__':main()
