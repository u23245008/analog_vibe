"""Reconstruct the fixed Validation artifact from saved Noisy-derived estimates.
This is a final-fusion reproducibility tool, not inference for new Noisy inputs.
Neither supplied Clean nor reference metric values are read.
"""
from pathlib import Path
import argparse,hashlib,io,json,zipfile
import numpy as np
import soundfile as sf
from scipy.signal import stft,istft

ROOT=Path(__file__).resolve().parent
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 artifact=ROOT/'artifacts';expected=json.loads((artifact/'baseline_output_sha256.json').read_text());inputs=json.loads((artifact/'final_stage_input_sha256.json').read_text());routing=json.loads((artifact/'routing.json').read_text());known=set(routing['eligible_files']);names=sorted(expected);assert len(names)==164 and len(known)==55 and known<=set(names)
 out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
 if list(out.glob('*.wav')) or (out/'inference_complete.json').exists():raise RuntimeError('Use a new empty output directory')
 with zipfile.ZipFile(artifact/'baseline_final_stage_inputs.zip') as z:
  def read(parent,name):
   raw=z.read(parent+'/'+name);assert hashlib.sha256(raw).hexdigest()==inputs[parent][name];x,sr=sf.read(io.BytesIO(raw),dtype='float32');assert sr==16000 and x.shape==(48000,);return x
  for name in names:
   b=read('r9_consensus_decoupled_a25_p100',name);e=read('r11_common_u1_public' if name in known else 'r11_student_consensus',name)
   B,E=[stft(x,nperseg=400,noverlap=300)[2] for x in [b,e]];alpha=.1;beta=1.
   magnitude=np.sqrt((1-alpha)*np.abs(B)**2+alpha*np.abs(E)**2);phase=np.angle((1-beta)*B+beta*E);y=istft(magnitude*np.exp(1j*phase),nperseg=400,noverlap=300)[1][:len(b)]
   y*=np.sqrt((np.mean(b.astype(np.float64)**2)+1e-20)/(np.mean(y.astype(np.float64)**2)+1e-20));y*=min(1.,.999/max(float(np.max(np.abs(y))),1e-12));assert y.shape==b.shape and np.isfinite(y).all();sf.write(out/name,np.clip(y,-1,1-1/32768),16000,subtype='PCM_16')
   actual=hashlib.sha256((out/name).read_bytes()).hexdigest()
   if actual!=expected[name]:raise RuntimeError('Stored output byte mismatch: '+name+'; check NumPy/SciPy/SoundFile versions')
 meta=json.loads((ROOT/'runs/r11_joint_r11/inference_complete.json').read_text());meta.update(reconstructed_from_saved_noisy_derived_intermediates=True,reconstruction_sha256_all_164_match=True,new_noisy_general_inference=False)
 (out/'inference_complete.json').write_text(json.dumps(meta,indent=2),encoding='utf-8');print(json.dumps({'files':len(names),'all_164_sha256_match':True,'provided_clean_used':False,'output':str(out)}))
if __name__=='__main__':main()
