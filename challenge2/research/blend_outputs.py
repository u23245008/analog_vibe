import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
"""Fixed waveform ensembles of eligible outputs; never opens dataset references."""
import json
from pathlib import Path
import numpy as np
import soundfile as sf

ROOT=Path(__file__).resolve().parents[1]
def main():
 runs=ROOT/'runs';parents=[runs/'zip',runs/'moss']
 markers=[json.loads((p/'inference_complete.json').read_text()) for p in parents]
 for m in markers:assert m['complete'] and m['provided_clean_used_in_inference'] is False
 names=markers[0]['input_files'];assert len(names)==164 and set(names)==set(markers[1]['input_files'])
 # These three global mixture weights are fixed before inspecting their scores.
 for alpha in [.25,.5,.75]:
  output=runs/f'blend_moss_{int(alpha*100)}';output.mkdir(exist_ok=True)
  for name in names:
   z,sr=sf.read(parents[0]/name,dtype='float32');m,msr=sf.read(parents[1]/name,dtype='float32')
   assert sr==msr==16000 and z.shape==m.shape and np.isfinite(z).all() and np.isfinite(m).all()
   y=(1-alpha)*z+alpha*m;sf.write(output/name,np.clip(y,-1,1-1/32768),sr,subtype='PCM_16')
  marker={'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'model':'fixed_waveform_ensemble','moss_weight':alpha,'parents':['zip','moss'],'per_file_oracle_selection':False}
  (output/'inference_complete.json').write_text(json.dumps(marker,indent=2))
  print(str(output),flush=True)
if __name__=='__main__':main()
