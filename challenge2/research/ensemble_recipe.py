import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
"""Render an auditable, globally fixed ensemble recipe, without dataset access."""
from pathlib import Path
import argparse,json
import numpy as np
import soundfile as sf
from scipy.signal import stft,istft
ROOT=Path(__file__).resolve().parents[1]
def main():
 p=argparse.ArgumentParser();p.add_argument('recipe',type=Path);a=p.parse_args();recipes=json.loads(a.recipe.read_text(encoding='utf-8'))
 for spec in recipes:
  out=ROOT/'runs'/spec['name'];assert out.parent==ROOT/'runs';assert not (out/'inference_complete.json').exists(),'Do not overwrite completed experiments'
  parents=[ROOT/'runs'/x for x in spec['parents']];weights=np.asarray(spec['weights'],dtype=float);assert len(weights)==len(parents) and min(weights)>=0 and abs(sum(weights)-1)<1e-6
  metas=[json.loads((folder/'inference_complete.json').read_text()) for folder in parents]
  for m in metas:assert m['complete'] and m['provided_clean_used_in_inference'] is False
  names=metas[0]['input_files'];assert len(names)==164 and all(set(m['input_files'])==set(names) for m in metas)
  out.mkdir(exist_ok=True);(out/'design.json').write_text(json.dumps(spec,indent=2))
  for name in names:
   waves=[]
   for folder in parents:
    x,sr=sf.read(folder/name,dtype='float32');assert sr==16000 and x.ndim==1;waves.append(x)
   assert all(x.shape==waves[0].shape for x in waves)
   y=sum(w*x for w,x in zip(weights,waves));power=spec.get('spectral_power',None)
   if power is not None:
    spectra=[stft(x,fs=sr,nperseg=400,noverlap=300)[2] for x in waves]
    C=sum(w*z for w,z in zip(weights,spectra))
    if power==0:mag=np.exp(sum(w*np.log(np.abs(z)+1e-10) for w,z in zip(weights,spectra)))
    else:mag=sum(w*np.abs(z)**power for w,z in zip(weights,spectra))**(1/power)
    _,y=istft(mag*np.exp(1j*np.angle(C)),fs=sr,nperseg=400,noverlap=300);y=y[:len(waves[0])]
   assert np.isfinite(y).all() and y.shape==waves[0].shape;sf.write(out/name,np.clip(y,-1,1-1/32768),sr,subtype='PCM_16')
  (out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'recipe':spec,'per_file_oracle_selection':False},indent=2));print(spec['name'],flush=True)
if __name__=='__main__':main()
