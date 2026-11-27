import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
"""Noisy-supported phase restoration; references are never opened here."""
import json,argparse
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import stft,istft
R=Path(__file__).resolve().parents[1]/'runs'
def main():
 p=argparse.ArgumentParser();p.add_argument('--noisy',type=Path,required=True);p.add_argument('--base',required=True);a=p.parse_args();assert a.noisy.name=='noisy'
 parent=R/a.base;meta=json.loads((parent/'inference_complete.json').read_text());assert meta['complete'] and meta['provided_clean_used_in_inference'] is False
 names=meta['input_files'];assert len(names)==164
 designs=[(p,g) for p in [0.,.25,.5] for g in [.9,1.]]+[(0.,1.1)]
 for phase,gamma in designs:
  if phase==0 and gamma==1:continue
  tag=f'phase{int(phase*100)}_gain{int(gamma*100)}_{a.base}';out=R/tag;out.mkdir(exist_ok=True)
  for name in names:
   y,sr=sf.read(a.noisy/name,dtype='float32');s,rs=sf.read(parent/name,dtype='float32');assert sr==rs==16000 and y.shape==s.shape
   _,_,Y=stft(y,fs=sr,nperseg=400,noverlap=300);_,_,S=stft(s,fs=sr,nperseg=400,noverlap=300)
   gain=np.clip(np.abs(S)/(np.abs(Y)+1e-9),1e-5,1.5)
   support=np.clip((gain-.25)/.5,0,1);pw=phase*support
   uy=Y/(np.abs(Y)+1e-12);us=S/(np.abs(S)+1e-12);u=(1-pw)*us+pw*uy
   mag=np.abs(S)*np.clip(gain,1e-3,1.)**(gamma-1)
   Z=mag*u/(np.abs(u)+1e-12);_,z=istft(Z,fs=sr,nperseg=400,noverlap=300);z=z[:len(y)]
   assert z.shape==y.shape and np.isfinite(z).all();sf.write(out/name,np.clip(z,-1,1-1/32768),sr,subtype='PCM_16')
  (out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parent':a.base,'phase_restore':phase,'mask_exponent':gamma,'weights_fixed_globally':True},indent=2));print(tag,flush=True)
if __name__=='__main__':main()
