"""Public fusion head on duplicated Noisy-derived estimate; CPU, independent of XPU."""
import sys
from infer_gap_r6 import R,W,bridge,strict_constructor
from infer_student_r8 import install_exact_istft_length
import json,time,hashlib
import torch,numpy as np,soundfile as sf
from scipy.signal import resample_poly
def main():
 pilot=json.loads((R/'research_r64/Noisy_only_pilot.json').read_text());assert pilot['complete'] and not pilot['provided_clean_used'] and 'duplicate' in pilot['eligible_for_full_test'];base='r59_conservative_75';other=base;ms=[json.loads((R/'runs'/p/'inference_complete.json').read_text()) for p in [base,other]];names=sorted(ms[0]['input_files']);assert len(names)==164 and all(m['complete'] and not m['provided_clean_used_in_inference'] and set(m['input_files'])==set(names) for m in ms);out=R/'runs/r66_neural_duplicate';out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists();bridge();torch.set_num_threads(2)
 from models.postnet.tfgrid_cws import TFGridNet
 install_exact_istft_length(TFGridNet);strict_constructor(TFGridNet);model=TFGridNet.from_pretrained(W/'PostNet.pt').eval().requires_grad_(False);started=time.time()
 with torch.inference_mode():
  for i,n in enumerate(names):
   b,sr=sf.read(R/'runs'/base/n,dtype='float32');g,gsr=sf.read(R/'runs'/other/n,dtype='float32');assert sr==gsr==16000 and b.shape==g.shape==(48000,);x=resample_poly(np.stack([b,g]),3,1,axis=-1);y=model(torch.from_numpy(x[None]),sr_in=48000)[0].numpy();y=resample_poly(y,1,3);assert y.shape==b.shape and np.isfinite(y).all();y*=np.sqrt((np.mean(b.astype('float64')**2)+1e-20)/(np.mean(y.astype('float64')**2)+1e-20));y*=min(1.,.999/max(float(abs(y).max()),1e-12));sf.write(out/n,y,16000,subtype='PCM_16')
   if (i+1)%8==0 or i+1==164:print(json.dumps({'candidate':'r66_neural_duplicate','done':i+1,'seconds':time.time()-started}),flush=True)
 (out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':[base,other],'model':'Pinned public GAP PostNet with exact internal 48kHz iSTFT length, strict state load','input_source':'The same preferred Noisy-derived estimate duplicated into two channels; no supplied labels or generated new speech','precision':'CPU FP32','cpu_threads':2,'fixed_global_recipe':True,'reference_gain_or_time_fitted':False,'Noisy_derived_baseline_rms_preserved':True,'checkpoint_sha256':hashlib.file_digest((W/'PostNet.pt').open('rb'),'sha256').hexdigest(),'seconds':time.time()-started},indent=2))
if __name__=='__main__':main()
