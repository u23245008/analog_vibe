"""Global Noisy-only subtraction strength boundary test; no reference audio."""
import sys
from pathlib import Path
import sys,json
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import numpy as np,soundfile as sf
DATA=Path('C:/Users/solar/학교/2026-2 수업자료/신호및시스템/실습/상하이조 프로젝트/2차/deep_learning_noise_reduction_challenge')

def main():
 source=R/'runs/r18_expand_front100';meta=json.loads((source/'inference_complete.json').read_text());assert meta['complete'] and not meta['provided_clean_used_in_inference'];names=meta['input_files'];eligible=set(meta['eligible_files'])
 for strength in [135,150]:
  tag=f'r24_expand_front{strength}';out=R/'runs'/tag;out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
  for name in names:
   x,sr=sf.read(DATA/'validation/noisy'/name,dtype='float64');v,vsr=sf.read(source/name,dtype='float64');assert sr==vsr==16000 and x.shape==v.shape==(48000,)
   y=x+(strength/100)*(v-x) if name in eligible else x;assert np.isfinite(y).all();sf.write(out/name,y,sr,subtype='FLOAT')
  m=dict(meta);m.update({'parents':['r18_expand_front100'],'global_subtraction_strength':strength/100,'kind':'Noisy-only preconditioning intermediate, not final denoised output'});(out/'inference_complete.json').write_text(json.dumps(m,indent=2));print(tag,flush=True)
if __name__=='__main__':main()
