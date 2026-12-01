"""Noisy-derived level restoration and bounded public-model fusion.
Does not access scoring files, labels, references or dataset manifests.
"""
import sys
from pathlib import Path
import sys,argparse,json
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import numpy as np,soundfile as sf
from scipy.signal import stft,istft
from scipy.ndimage import gaussian_filter
def main():
 p=argparse.ArgumentParser();p.add_argument('--expert',required=True);p.add_argument('--base',default='r5_final_merge_envelope100');a=p.parse_args()
 parents=[a.base,a.expert];m=[json.loads((R/'runs'/n/'inference_complete.json').read_text()) for n in parents];names=sorted(m[0]['input_files'])
 assert len(names)==164 and all(v['complete'] and v['provided_clean_used_in_inference'] is False and set(v['input_files'])==set(names) for v in m)
 recipes=[('calibrated',1.)]+[(mode,s) for mode in ['wave','magnitude','envelope','suppress'] for s in [.1,.25,.5]]
 def tag(r):return a.expert+'_'+r[0]+str(int(r[1]*100))
 for r in recipes:
  out=R/'runs'/tag(r);out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
 diagnostics=[]
 for n in names:
  b,sr=sf.read(R/'runs'/a.base/n,dtype='float64');e,esr=sf.read(R/'runs'/a.expert/n,dtype='float64');assert sr==esr==16000 and b.shape==e.shape
  rms=lambda z:np.sqrt(np.mean(z*z)+1e-20)
  gain=rms(b)/rms(e);e=e*gain;diagnostics.append({'file':n,'gain':gain})
  B=stft(b,nperseg=400,noverlap=300)[2];E=stft(e,nperseg=400,noverlap=300)[2];A=abs(B)
  lr=gaussian_filter(np.log(abs(E)+1e-8)-np.log(A+1e-8),(1.,1.));lr=np.clip(lr,-np.log(10)*3/20,np.log(10)*3/20)
  for r in recipes:
   mode,s=r
   if mode=='calibrated':y=e.copy()
   elif mode=='wave':y=(1-s)*b+s*e
   else:
    if mode=='magnitude':Z=np.sqrt((1-s)*A*A+s*abs(E)**2)*np.exp(1j*np.angle(B))
    elif mode=='envelope':Z=B*np.exp(s*lr)
    else:Z=B*np.exp(s*np.minimum(lr,0.))
    y=istft(Z,nperseg=400,noverlap=300)[1][:len(b)]
   y*=rms(b)/rms(y);y*=min(1.,.999/max(float(abs(y).max()),1e-12));assert y.shape==b.shape and np.isfinite(y).all();sf.write(R/'runs'/tag(r)/n,y,sr,subtype='PCM_16')
 for r in recipes:
  out=R/'runs'/tag(r);(out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':parents,'method':'Noisy-derived baseline RMS calibration then bounded global fusion','mode':r[0],'strength':r[1],'envelope_delta_bound_db':3,'fixed_global_recipe':True,'Noisy_derived_baseline_rms_preserved':True,'reference_gain_or_time_fitted':False},indent=2));(out/'level_diagnostics.json').write_text(json.dumps(diagnostics));print(tag(r),flush=True)
if __name__=='__main__':main()
