"""Noisy-feature gated fusion; never selects using per-file evaluation scores."""
import sys
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import json
import numpy as np,soundfile as sf
from scipy.signal import stft,istft
R=Path(__file__).resolve().parent;BASE='pcs_25_new_cleanmel_L_map_basephase25'

def main():
 src=R/'runs/r2_shared_mp';m=json.loads((src/'inference_complete.json').read_text());assert m['complete'] and m['provided_clean_used_in_inference'] is False;names=m['input_files'];assert len(names)==164;diag=json.loads((R/'runs/r2_shared_noise_input/noisy_only_diagnostics.json').read_text());eligible={x['file'] for x in diag if x['applied']};designs=[('wave',.25),('wave',.5),('wave',1.),('basephase',.25),('basephase',.5)]
 for mode,alpha in designs:
  tag=f'r2_shared_mp_{mode}{int(alpha*100)}';out=R/'runs'/tag;out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
  for n in names:
   b,sr=sf.read(R/'runs'/BASE/n,dtype='float32');e,esr=sf.read(src/n,dtype='float32');assert sr==esr==16000 and b.shape==e.shape
   if n not in eligible:z=b
   elif mode=='wave':z=(1-alpha)*b+alpha*e
   else:
    _,_,B=stft(b,nperseg=400,noverlap=300);_,_,E=stft(e,nperseg=400,noverlap=300);mag=np.sqrt((1-alpha)*np.abs(B)**2+alpha*np.abs(E)**2);_,z=istft(mag*np.exp(1j*np.angle(B)),nperseg=400,noverlap=300);z=z[:len(b)]
   assert z.shape==b.shape and np.isfinite(z).all();sf.write(out/n,np.clip(z,-1,1-1/32768),sr,subtype='PCM_16')
  (out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':[BASE,'r2_shared_mp'],'mode':mode,'alpha':alpha,'selection':'Noisy-only matching with at least2 other recordings and residual correlation >=0.55','eligible_count':len(eligible),'evaluation_based_per_file_selection':False},indent=2));print(tag,flush=True)
if __name__=='__main__':main()
