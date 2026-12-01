"""Runtime tuning on one Noisy-derived example, no scoring/reference data."""
import sys
from infer_gap_r6 import R,W,bridge,strict_constructor
import torch,numpy as np,soundfile as sf,json,time
from torchaudio.functional import resample
bridge()
from models.postnet.tfgrid_cws import TFGridNet
strict_constructor(TFGridNet);model=TFGridNet.from_pretrained(W/'PostNet.pt').eval()
n='speaker007_utt01_seg0001_noisy.wav'
b,sr=sf.read(R/'runs/r5_final_merge_envelope100'/n,dtype='float32');g,gsr=sf.read(R/'noisy_only_cache/r6_gap_full_half/generative'/n,dtype='float32');assert sr==gsr==16000
x=torch.from_numpy(np.stack([b,g])[None]);x=resample(x,16000,48000)
rows=[]
with torch.inference_mode():
 for threads in [1,4,8]:
  torch.set_num_threads(threads);t=time.time();y=model(x,sr_in=48000);rows.append({'threads':threads,'seconds':time.time()-t,'finite':bool(torch.isfinite(y).all())});print(json.dumps(rows[-1]),flush=True)
(R/'post_runtime_benchmark_r6.json').write_text(json.dumps({'provided_clean_used':False,'example_kind':'Two Noisy-derived model outputs','timings_under_concurrent_research_load':rows},indent=2))
