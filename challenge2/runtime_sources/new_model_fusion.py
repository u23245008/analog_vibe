"""Fixed global cross-model fusions, generated without references or metric access."""
import sys
from pathlib import Path
import sys
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import argparse,json,time
import numpy as np,soundfile as sf
from scipy.signal import stft,istft
from scipy.ndimage import gaussian_filter

def main():
 p=argparse.ArgumentParser();p.add_argument('--expert',required=True);p.add_argument('--base',default='pcs_25_dpdf_mix10');a=p.parse_args()
 parents=[R/'runs'/x for x in [a.base,a.expert]];metas=[json.loads((f/'inference_complete.json').read_text()) for f in parents]
 assert all(m['complete'] and m['provided_clean_used_in_inference'] is False for m in metas)
 names=sorted(metas[0]['input_files']);assert len(names)==164 and set(names)==set(metas[1]['input_files'])
 recipes=[('wave',.25),('wave',.5),('rms',.25),('rms',.5),('basephase',.25),('basephase',.5),('smooth',.5),('smooth',1.)]
 for mode,alpha in recipes:
  tag=f'new_{a.expert}_{mode}{int(alpha*100)}';out=R/'runs'/tag
  if (out/'inference_complete.json').exists():continue
  out.mkdir(exist_ok=True)
  for name in names:
   x,sr=sf.read(parents[0]/name,dtype='float32');y,ysr=sf.read(parents[1]/name,dtype='float32');assert sr==ysr==16000 and x.shape==y.shape
   if mode=='wave':v=(1-alpha)*x+alpha*y
   else:
    _,_,X=stft(x,nperseg=400,noverlap=300);_,_,Y=stft(y,nperseg=400,noverlap=300)
    xm=np.abs(X);ym=np.abs(Y)
    if mode=='smooth':
     # Moderate, smoothed spectral-envelope correction: do not copy vocoder phase.
     logratio=gaussian_filter(np.log(ym+1e-7)-np.log(xm+1e-7),sigma=(2.,1.))
     gain=np.clip(np.exp(alpha*logratio),.6,1.25);Z=X*gain
    else:
     mag=((1-alpha)*xm**2+alpha*ym**2)**.5
     phase=np.angle(X if mode=='basephase' else (1-alpha)*X+alpha*Y)
     Z=mag*np.exp(1j*phase)
    _,v=istft(Z,nperseg=400,noverlap=300);v=v[:len(x)]
   assert v.shape==x.shape and np.isfinite(v).all();sf.write(out/name,np.clip(v,-1,1-1/32768),sr,subtype='PCM_16')
  (out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':[a.base,a.expert],'mode':mode,'alpha':alpha,'fixed_global_recipe':True,'reference_gain_or_time_fitted':False},indent=2))
  print(tag,flush=True)
if __name__=='__main__':main()
