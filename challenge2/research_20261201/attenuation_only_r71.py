"""Apply bounded learned correction mainly in Noisy-estimated background bins."""
import sys
from pathlib import Path
import json
import numpy as np,soundfile as sf
from scipy.signal import stft,istft
from scipy.ndimage import gaussian_filter
R=Path(__file__).resolve().parent
def main():
 base='r59_conservative_75';parents=[base,'r65_bandnet','r9_gap_exact','r11_student_native'];ms=[json.loads((R/'runs'/p/'inference_complete.json').read_text()) for p in parents];names=sorted(ms[0]['input_files']);assert len(names)==164 and all(m['complete'] and not m['provided_clean_used_in_inference'] and set(m['input_files'])==set(names) for m in ms);data=Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root'])/'validation/noisy';recipes=[(p,f,l) for p in [1,2] for f in [1.,3.] for l in [False,True]]
 def tag(p,f,l):return f'r71_atten_p{p}_k{int(f)}'+('_level50' if l else '')
 for p,f,l in recipes:
  out=R/'runs'/tag(p,f,l);out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
 for n in names:
  waves=[sf.read(R/'runs'/p/n,dtype='float64') for p in parents];x,sr=sf.read(data/n,dtype='float64');assert sr==16000 and x.shape==(48000,) and all(rs==sr and v.shape==x.shape for v,rs in waves);b,c,g,native=[v for v,rs in waves];B,C,G,X=[stft(v,nperseg=512,noverlap=384)[2] for v in [b,c,g,x]];smooth=lambda v:gaussian_filter(v,(1.,3.));noise=smooth(abs(X-G)**2);speech=smooth(abs(B)**2);background=np.clip(noise/(noise+speech+1e-20),0,1);lr=gaussian_filter(np.log(abs(C)+1e-8)-np.log(abs(B)+1e-8),(.5,.5));lr=np.minimum(np.clip(lr,-np.log(10)/20,np.log(10)/20),0.);rms=lambda v:np.sqrt(np.mean(v*v)+1e-20);native_gain=min(max(float(rms(native)/rms(b)),1.),10**(.5/20))
  for power,floor,level in recipes:
   weight=floor*background**power;y=istft(B*np.exp(weight*lr),nperseg=512,noverlap=384)[1][:48000];y*=rms(b)/rms(y)
   if level:y*=native_gain
   y*=min(1.,.999/max(float(abs(y).max()),1e-12));assert np.isfinite(y).all() and y.shape==b.shape;sf.write(R/'runs'/tag(power,floor,level)/n,y,16000,subtype='PCM_16')
 for p,f,l in recipes:
  name=tag(p,f,l);(R/'runs'/name/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'provided_clean_used_in_training':False,'input_files':names,'parents':parents,'method':'Apply only negative learned gains, weighted by Noisy-based background power; protect speech-dominated bins and retain baseline phase','background_ratio_exponent':p,'maximum_pre_level_spectral_attenuation_db':f,'native_Noisy_model_level_restore_maximum_db':.5 if l else 0.,'true_reference_level_or_statistics_used_for_parameters':False,'reference_gain_or_time_fitted':False,'fixed_global_recipe':True,'hard_output_band_cut':False},indent=2));print(name,flush=True)
 root=R/'research_r71';root.mkdir(exist_ok=True);(root/'outputs_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used':False,'candidates':[tag(*r) for r in recipes]}))
if __name__=='__main__':main()
