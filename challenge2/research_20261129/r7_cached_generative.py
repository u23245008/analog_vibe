"""Reuse completed Noisy-only GAP generative branch as a magnitude expert.
The waveform's phase is not assumed accurate; baseline-phase tests are separate.
"""
import sys
from pathlib import Path
import sys,json,subprocess
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import numpy as np,soundfile as sf
origin='r6_gap_full_half';base='r6_band_50_25_10';tag='r7_gap_generative';cache=R/'noisy_only_cache'/origin/'generative'
m=json.loads((cache/'complete.json').read_text());p=json.loads((R/'runs'/origin/'inference_complete.json').read_text());b=json.loads((R/'runs'/base/'inference_complete.json').read_text());assert all(v['complete'] and v['provided_clean_used_in_inference'] is False for v in [m,p,b]);names=sorted(m['input_files']);assert len(names)==164 and set(names)==set(b['input_files'])
out=R/'runs'/tag;out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
for n in names:
 g,sr=sf.read(cache/n,dtype='float64');x,rsr=sf.read(R/'runs'/base/n,dtype='float64');assert sr==rsr==16000 and g.shape==x.shape==(48000,)
 g*=np.sqrt((np.mean(x*x)+1e-20)/(np.mean(g*g)+1e-20));g*=min(1.,.999/max(float(abs(g).max()),1e-12));assert np.isfinite(g).all();sf.write(out/n,g,sr,subtype='PCM_16')
(out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':[origin,base],'method':'Cached public GAP DeWavLM/adapter/vocoder branch before its PostNet','Noisy_derived_baseline_rms_preserved':True,'reference_gain_or_time_fitted':False,'cache':str(cache.relative_to(R))},indent=2))
C=Path(sys.executable);S=Path(sys.executable)
subprocess.run([str(C),'r6_calibrate_and_fuse.py','--base',base,'--expert',tag],check=True)
tags=[tag,tag+'_calibrated100']+[tag+'_'+mode+str(a) for mode in ['wave','magnitude','envelope','suppress'] for a in [10,25,50]]
subprocess.run([str(S),'score_round.py',*tags,'--workers','3'],check=True)
