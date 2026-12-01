"""Rebuild saved Validation outputs from Noisy-derived intermediate estimates.
This is artifact reconstruction, not inference on arbitrary new Noisy inputs.
No provided Clean audio or reference scores are read.
"""
from pathlib import Path
import argparse, hashlib, io, json, zipfile
import numpy as np
import soundfile as sf
ROOT=Path(__file__).resolve().parent
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
 artifact=ROOT/'artifacts';candidate='r99_native_ceiling150'
 expected=json.loads((artifact/(candidate+'_sha256.json')).read_text())
 inputs=json.loads((artifact/'final_stage_input_sha256.json').read_text())
 assert len(expected)==164 and all(set(h)==set(expected) for h in inputs.values())
 out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
 if list(out.glob('*.wav')):raise RuntimeError('Use an empty output directory')
 parents=['r97_cleanup_q250_refreshed_p100','r73_view_delta_envelope50','r11_student_native']
 with zipfile.ZipFile(artifact/'final_stage_inputs.zip') as z:
  def read(parent,name):
   raw=z.read(parent+'/'+name);assert hashlib.sha256(raw).hexdigest()==inputs[parent][name]
   x,sr=sf.read(io.BytesIO(raw),dtype='float64');assert sr==16000 and x.shape==(48000,)
   return x
  for n,h in sorted(expected.items()):
   x,b,v=[read(parent,n) for parent in parents]
   rms=lambda a:np.sqrt(np.mean(a*a)+1e-20)
   ratio=max(float(rms(v)/rms(b)),1.);old=min(ratio,10**(.5/20))
   gain=min(ratio,10**(1.5/20))/old;y=x*gain
   y*=min(1.,.999/max(float(abs(y).max()),1e-12));assert np.isfinite(y).all()
   sf.write(out/n,y,16000,subtype='PCM_16')
   if hashlib.sha256((out/n).read_bytes()).hexdigest()!=h:raise RuntimeError('Output hash mismatch: '+n)
 result={'files':len(expected),'all_sha256_match':True,'provided_clean_used':False,'new_input_inference':False}
 (out/'reconstruction_check.json').write_text(json.dumps(result,indent=2))
 print(json.dumps(result))
if __name__=='__main__':main()
