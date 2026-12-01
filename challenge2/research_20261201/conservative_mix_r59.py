"""Same conservative blend for every input; never reads per-file scores."""
import sys
from pathlib import Path
import json
import numpy as np,soundfile as sf
R=Path(__file__).resolve().parent
parents=['r40_loco_delta_envelope50','r58_joint_wave_a50_p100'];ms=[json.loads((R/'runs'/p/'inference_complete.json').read_text()) for p in parents];names=sorted(ms[0]['input_files']);assert len(names)==164 and all(m['complete'] and not m['provided_clean_used_in_inference'] and set(m['input_files'])==set(names) for m in ms);strengths=[.25,.5,.75]
for a in strengths:
 out=R/'runs'/f'r59_conservative_{int(a*100)}';out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
for n in names:
 b,sr=sf.read(R/'runs'/parents[0]/n,dtype='float64');c,csr=sf.read(R/'runs'/parents[1]/n,dtype='float64');assert sr==csr==16000 and b.shape==c.shape==(48000,)
 for a in strengths:
  y=b+a*(c-b);y*=np.sqrt((np.mean(b*b)+1e-20)/(np.mean(y*y)+1e-20));y*=min(1.,.999/max(float(abs(y).max()),1e-12));assert np.isfinite(y).all();sf.write(R/'runs'/f'r59_conservative_{int(a*100)}'/n,y,16000,subtype='PCM_16')
for a in strengths:
 tag=f'r59_conservative_{int(a*100)}';(R/'runs'/tag/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':parents,'new_candidate_fraction':a,'same_weight_every_file':True,'reference_gain_or_time_fitted':False,'Noisy_derived_baseline_rms_preserved':True,'per_file_score_or_metadata_selection':False,'human_preferred_baseline':parents[0]},indent=2));print(tag,flush=True)
