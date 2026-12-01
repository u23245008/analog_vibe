"""Conservative phase-preserving magnitude fusion; no references or scores read."""
import sys
from pathlib import Path
import argparse,json
import numpy as np,soundfile as sf
from scipy.signal import stft,istft
from scipy.ndimage import gaussian_filter
R=Path(__file__).resolve().parent

def main():
 p=argparse.ArgumentParser();p.add_argument('--expert',required=True);p.add_argument('--base',default='pcs_25_dpdf_mix10');p.add_argument('--tag',default='refine');p.add_argument('--preserve-rms',action='store_true');a=p.parse_args();base=a.base
 assert all(Path(n).name==n for n in [a.expert,base,a.tag])
 parents=[R/'runs'/x for x in [base,a.expert]];meta=[json.loads((f/'inference_complete.json').read_text()) for f in parents];names=sorted(meta[0]['input_files'])
 assert len(names)==164 and all(m['complete'] and m['provided_clean_used_in_inference'] is False and set(m['input_files'])==set(names) for m in meta)
 for power in [-1.,0.,.5,1.]:
  for alpha in [.15,.3]:
   tag=f'{a.tag}_{a.expert}_p{str(power).replace(".","d").replace("-","m")}_a{int(alpha*100)}';out=R/'runs'/tag
   if (out/'inference_complete.json').exists():continue
   out.mkdir(exist_ok=True)
   for name in names:
    x,sr=sf.read(parents[0]/name,dtype='float32');y,ys=sf.read(parents[1]/name,dtype='float32');assert sr==ys==16000 and x.shape==y.shape
    _,_,X=stft(x,nperseg=400,noverlap=300);_,_,Y=stft(y,nperseg=400,noverlap=300);xm=np.abs(X)+1e-7;ym=np.abs(Y)+1e-7
    if power==0:mag=np.exp((1-alpha)*np.log(xm)+alpha*np.log(ym))
    else:mag=((1-alpha)*xm**power+alpha*ym**power)**(1/power)
    gain=np.clip(np.exp(gaussian_filter(np.log(mag/xm),(.5,.5))),.75,1.25)
    _,z=istft(X*gain,nperseg=400,noverlap=300);z=z[:len(x)]
    if a.preserve_rms:z*=np.sqrt((np.mean(x.astype(np.float64)**2)+1e-20)/(np.mean(z.astype(np.float64)**2)+1e-20));z*=min(1.,.999/max(float(np.abs(z).max()),1e-12))
    assert np.isfinite(z).all();sf.write(out/name,np.clip(z,-1,1-1/32768),sr,subtype='PCM_16')
   (out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'base':base,'expert':a.expert,'power':power,'alpha':alpha,'gain_limits':[.75,1.25],'log_gain_smoothing':[.5,.5],'phase':'baseline','global_fixed_rule':True,'reference_based_parameters':False,'Noisy_derived_baseline_rms_preserved':bool(a.preserve_rms)},indent=2));print(tag,flush=True)
if __name__=='__main__':main()
