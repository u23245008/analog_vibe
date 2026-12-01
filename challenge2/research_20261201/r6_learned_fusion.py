"""Noisy-only public PostNet fusion using cached public generative features.
Stream outputs while an independent Noisy-only generator runs; mark complete
only after all inputs and their provenance are complete. No scoring imports.
"""
import sys
from infer_gap_r6 import R,W,bridge,strict_constructor
import torch,numpy as np,soundfile as sf,json,time,argparse
from torchaudio.functional import resample
def main():
 p=argparse.ArgumentParser();p.add_argument('--device',default='cpu');p.add_argument('--threads',type=int,default=2);p.add_argument('--resume',action='store_true');a=p.parse_args();bridge();torch.set_num_threads(a.threads)
 from models.postnet.tfgrid_cws import TFGridNet
 strict_constructor(TFGridNet);model=TFGridNet.from_pretrained(W/'PostNet.pt').to(a.device).eval()
 base='r5_final_merge_envelope100';generator='r6_gap_full_half';meta=json.loads((R/'runs'/base/'inference_complete.json').read_text());assert meta['complete'] and meta['provided_clean_used_in_inference'] is False
 names=sorted(meta['input_files']);assert len(names)==164
 recipes=[('r6_gap_post_preferred',0.)]
 for tag,_ in recipes:
  out=R/'runs'/tag;out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
 cache=R/'noisy_only_cache'/generator/'generative';started=time.time();resumed=[]
 def wait_read(path):
  deadline=time.time()+300
  while time.time()<deadline:
   if path.exists():
    try:
     x,sr=sf.read(path,dtype='float32')
     if sr==16000 and x.shape==(48000,) and np.isfinite(x).all():return x
    except (RuntimeError,OSError):pass
   time.sleep(.5)
  raise TimeoutError(str(path))
 with torch.inference_mode():
  for i,n in enumerate(names):
   if a.resume and all((R/'runs'/tag/n).exists() and sf.info(R/'runs'/tag/n).frames==48000 and sf.info(R/'runs'/tag/n).samplerate==16000 for tag,_ in recipes):
    resumed.append(n);continue
   g=wait_read(cache/n);b=wait_read(R/'runs'/base/n);e=wait_read(R/'runs/r6_gap_predictor'/n)
   rms=lambda v:np.sqrt(np.mean(v.astype('float64')**2)+1e-20)
   # Match channel levels using completed estimates only, never reference audio.
   genlevel=rms(g);target=rms(b);G=torch.from_numpy(g[None]).to(a.device);G=resample(G,16000,48000)
   for tag,s in recipes:
    pred=(1-s)*b+s*e;pred=(pred*(genlevel/rms(pred))).astype('float32');B=resample(torch.from_numpy(pred[None]).to(a.device),16000,48000)
    y=resample(model(torch.stack([B,G],dim=1),sr_in=48000),48000,16000)[0].cpu().numpy();assert y.shape==b.shape and np.isfinite(y).all()
    y*=target/rms(y);y*=min(1.,.999/max(float(abs(y).max()),1e-12));sf.write(R/'runs'/tag/n,y,16000,subtype='PCM_16')
   if i==0 or (i+1)%10==0:print(json.dumps({'done':i+1,'seconds_including_generator_wait':time.time()-started}),flush=True)
 deadline=time.time()+180
 while not (cache/'complete.json').exists() or not (R/'runs'/generator/'inference_complete.json').exists():
  assert time.time()<deadline,'Generator provenance not complete';time.sleep(.5)
 provenance=json.loads((R/'runs'/generator/'inference_complete.json').read_text());assert provenance['complete'] and provenance['provided_clean_used_in_inference'] is False
 predmeta=json.loads((R/'runs/r6_gap_predictor/inference_complete.json').read_text());assert predmeta['complete'] and predmeta['provided_clean_used_in_inference'] is False
 for tag,s in recipes:
  (R/'runs'/tag/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':[base,generator,'r6_gap_predictor'],'method':'Public GAP PostNet with Noisy-derived human-preferred predictor channel substituted','predictor_blend_with_gap':s,'generative_branch_cache':str(cache.relative_to(R)),'per_channel_level_matching':'Noisy-derived generated waveform RMS','Noisy_derived_baseline_rms_preserved':True,'strict_state_load':True,'source_url':'https://github.com/Xiaobin-Rong/gap-urgenet','fixed_global_recipe':True,'reference_gain_or_time_fitted':False,'device':a.device,'threads':a.threads,'resumed_previously_completed_CPU_2_thread_files':resumed,'resumed_files_use_identical_fixed_filter_not_metric_based_routing':True},indent=2));print(tag,flush=True)
if __name__=='__main__':main()
