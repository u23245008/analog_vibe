import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
"""Independent conservative uncertainty postfilter from eligible model outputs.
Uses inter-model spectral disagreement; no Clean or real evaluation scores.
"""
from pathlib import Path
import argparse,json
import numpy as np
import soundfile as sf
from scipy.signal import stft,istft
from scipy.ndimage import gaussian_filter
R=Path(__file__).resolve().parents[1]/'runs'
def main():
 p=argparse.ArgumentParser();p.add_argument('--base',default='pcs_25_dpdf_mix10');a=p.parse_args()
 parents=[a.base,'zip','moss','mp','semamba_vd_fused'];metas=[json.loads((R/x/'inference_complete.json').read_text()) for x in parents]
 names=metas[0]['input_files'];assert len(names)==164
 for m in metas:assert m['complete'] and m['provided_clean_used_in_inference'] is False and set(m['input_files'])==set(names)
 strengths=[.2,.5,.8];outputs=[R/f'consensus_{int(v*100)}_{a.base}' for v in strengths]
 for out in outputs:out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
 for name in names:
  waves=[];spec=[]
  for parent in parents:
   x,sr=sf.read(R/parent/name,dtype='float32');assert sr==16000;waves.append(x);spec.append(stft(x,fs=sr,nperseg=400,noverlap=300)[2])
  experts=np.stack(spec[1:]);mean=experts.mean(0);power=np.mean(np.abs(experts)**2,axis=0)
  disagreement=np.maximum(power-np.abs(mean)**2,0)/(power+1e-12);disagreement=gaussian_filter(disagreement,(1.,1.))
  # Protect strong speech structure in each frame; never fill removed bins from Noisy.
  magnitude=np.abs(spec[0]);strong=np.clip(magnitude/(np.quantile(magnitude,.8,axis=0,keepdims=True)+1e-9),0,1)
  for strength,out in zip(strengths,outputs):
   gain=np.maximum(np.exp(-strength*disagreement*(1-.75*strong)),.75)
   _,y=istft(spec[0]*gain,fs=sr,nperseg=400,noverlap=300);y=y[:len(waves[0])]
   assert y.shape==waves[0].shape and np.isfinite(y).all();sf.write(out/name,np.clip(y,-1,1-1/32768),sr,subtype='PCM_16')
 for strength,out in zip(strengths,outputs):
  (out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':parents,'strength':strength,'min_spectral_gain':.75,'reference_based_parameters':False},indent=2));print(out.name,flush=True)
if __name__=='__main__':main()
