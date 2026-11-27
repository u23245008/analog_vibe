import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
"""PCS-inspired fixed spectral contrast; saved model outputs only, no references.
Reference: RoyChao19477/SEMamba models/pcs400.py; Chao et al., SLT 2024.
Unlike peak-normalizing official PCS, retain the processed voice RMS when feasible.
"""
import argparse,json
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import stft,istft,windows
R=Path(__file__).resolve().parents[1]/'runs'
def main():
 p=argparse.ArgumentParser();p.add_argument('--base',required=True);p.add_argument('--strengths',type=float,nargs='+',default=[.25,.5,.75,1.]);a=p.parse_args()
 parent=R/a.base;m=json.loads((parent/'inference_complete.json').read_text());assert m['complete'] and m['provided_clean_used_in_inference'] is False
 names=m['input_files'];assert len(names)==164
 weight=np.ones(201)
 for lo,hi,v in [(3,5,1.070175439),(5,8,1.182456140),(8,10,1.287719298),(10,110,1.4),(110,130,1.322807018),(130,160,1.238596491),(160,190,1.161403509),(190,201,1.077192982)]:weight[lo:hi]=v
 window=windows.hamming(400);scale=window.sum()
 for strength in a.strengths:
  assert 0<=strength<=1
  tag=f'pcs_{int(strength*100)}_{a.base}';out=R/tag;out.mkdir(exist_ok=True)
  for name in names:
   x,sr=sf.read(parent/name,dtype='float32');assert sr==16000
   _,_,S=stft(x,fs=sr,window=window,nperseg=400,noverlap=300,boundary='zeros');S=S*scale
   mag=np.expm1(np.log1p(np.abs(S))*(1+strength*(weight[:,None]-1)))
   _,y=istft(mag*np.exp(1j*np.angle(S))/scale,fs=sr,window=window,nperseg=400,noverlap=300);y=y[:len(x)]
   y*=np.sqrt((np.dot(x,x)+1e-15)/(np.dot(y,y)+1e-15));peak=np.max(np.abs(y));y*=min(1.,.999/max(peak,1e-10))
   assert y.shape==x.shape and np.isfinite(y).all();sf.write(out/name,y,sr,subtype='PCM_16')
  (out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parent':a.base,'contrast_strength':strength,'rms_preservation':True,'per_file_oracle_selection':False},indent=2))
  print(tag,flush=True)
if __name__=='__main__':main()
