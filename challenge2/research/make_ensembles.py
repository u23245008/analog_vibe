import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
"""Predeclared global ensembles. Reads only saved eligible model outputs."""
from pathlib import Path
import argparse,json
import numpy as np
import soundfile as sf
from scipy.signal import stft,istft
R=Path(__file__).resolve().parents[1]/'runs'
def main():
 p=argparse.ArgumentParser();p.add_argument('--extra',choices=['mp','frcrn','moss48'],required=True);p.add_argument('--base',default='blend_moss_50');a=p.parse_args()
 parents=[a.base,a.extra]
 metas=[json.loads((R/x/'inference_complete.json').read_text()) for x in parents]
 for m in metas:assert m['complete'] and m['provided_clean_used_in_inference'] is False
 names=metas[0]['input_files'];assert len(names)==164 and set(names)==set(metas[1]['input_files'])
 configs=[{'alpha':v,'mode':'wave'} for v in ([.1,.25,.5] if a.extra!='mp' else [.25,.5,.75])]+[{'alpha':.5,'mode':'spectral_rms'}]
 for c in configs:
  tag=f"ens_{a.extra}_{int(c['alpha']*100)}_{c['mode']}"+(f"_from_{a.base}" if a.base!='blend_moss_50' else '');folder=R/tag;folder.mkdir(exist_ok=True)
  (folder/'design.json').write_text(json.dumps({'parents':parents,**c,'weights_fixed_globally':True}))
  for name in names:
   b,sr=sf.read(R/parents[0]/name,dtype='float32');e,er=sf.read(R/parents[1]/name,dtype='float32');assert sr==er==16000 and b.shape==e.shape
   w=c['alpha'];y=(1-w)*b+w*e
   if c['mode']=='spectral_rms':
    _,_,B=stft(b,fs=sr,nperseg=400,noverlap=300);_,_,E=stft(e,fs=sr,nperseg=400,noverlap=300)
    C=(1-w)*B+w*E;mag=np.sqrt((1-w)*np.abs(B)**2+w*np.abs(E)**2)
    _,y=istft(mag*np.exp(1j*np.angle(C)),fs=sr,nperseg=400,noverlap=300);y=y[:len(b)]
   assert y.shape==b.shape and np.isfinite(y).all();sf.write(folder/name,np.clip(y,-1,1-1/32768),sr,subtype='PCM_16')
  (folder/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':parents,**c,'per_file_oracle_selection':False},indent=2))
  print(tag,flush=True)
if __name__=='__main__':main()
