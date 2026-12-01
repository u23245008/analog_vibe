"""CPU stability pilot of a public neural fusion head on Train-Noisy estimates."""
import sys
from infer_gap_r6 import R,W,bridge,strict_constructor
from infer_student_r8 import install_exact_istft_length
import json,time,hashlib
import numpy as np,torch
from scipy.signal import resample_poly
def main():
 tm=json.loads((R/'noisy_adaptation_r60/teacher_manifest.json').read_text());assert tm['complete'] and not tm['provided_clean_used'] and not tm['validation_audio_used_in_learning'];name=next(v['file'] for v in tm['rows'] if v['conditioned_teacher_applied']);p=R/'noisy_adaptation_r60/targets'/(R/name).with_suffix('.npz').name;z=np.load(p);b=z['conditioned_target'];g=z['anchor_speech'];z.close();assert b.shape==g.shape==(48000,);bridge();torch.set_num_threads(4)
 from models.postnet.tfgrid_cws import TFGridNet
 install_exact_istft_length(TFGridNet);strict_constructor(TFGridNet);model=TFGridNet.from_pretrained(W/'PostNet.pt').eval().requires_grad_(False);rows=[]
 with torch.inference_mode():
  for kind,second in [('duplicate',b),('complement',g)]:
   x=resample_poly(np.stack([b,second]),3,1,axis=-1);started=time.time();y=model(torch.from_numpy(x[None]),sr_in=48000)[0].numpy();y=resample_poly(y,1,3);assert y.shape==b.shape and np.isfinite(y).all();y*=np.sqrt((np.mean(b.astype('float64')**2)+1e-20)/(np.mean(y.astype('float64')**2)+1e-20));corr=float(np.dot(y,b)/np.sqrt(np.dot(y,y)*np.dot(b,b)+1e-20));relative=float(np.sqrt(np.mean((y-b)**2)/(np.mean(b*b)+1e-20)));rows.append({'mode':kind,'Noisy_estimate_direct_correlation':corr,'Noisy_estimate_relative_rms_change':relative,'finite':True,'seconds':time.time()-started});print(json.dumps(rows[-1]),flush=True)
 root=R/'research_r64';root.mkdir(exist_ok=True);(root/'Noisy_only_pilot.json').write_text(json.dumps({'complete':True,'provided_clean_used':False,'validation_audio_used':False,'input_file':name,'source':'Existing Train-Noisy-derived estimates, not supplied labels','model':'Pinned public GAP PostNet, strict state load, exact iSTFT length at 48kHz','checkpoint_sha256':hashlib.file_digest((W/'PostNet.pt').open('rb'),'sha256').hexdigest(),'rows':rows,'eligible_for_full_test':[v['mode'] for v in rows if v['Noisy_estimate_direct_correlation']>=.99],'quality_or_PESQ_improvement_established':False},indent=2))
if __name__=='__main__':main()
