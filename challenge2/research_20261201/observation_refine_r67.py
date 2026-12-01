"""Re-enhance a data-consistent mixture of existing estimates and original Noisy."""
import sys
from infer_gap_r6 import R,W,bridge,strict_constructor
from infer_student_r8 import install_exact_istft_length
from pathlib import Path
import json,time,hashlib,torch,numpy as np,soundfile as sf
def main():
 base='r59_conservative_75';m=json.loads((R/'runs'/base/'inference_complete.json').read_text());assert m['complete'] and not m['provided_clean_used_in_inference'];names=sorted(m['input_files']);assert len(names)==164;data=Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root'])/'validation/noisy';out=R/'runs/r67_observation_refine10';out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists();bridge();torch.set_num_threads(4)
 from models.predictor.tfgridnet import TFGridNet
 install_exact_istft_length(TFGridNet);strict_constructor(TFGridNet);model=TFGridNet.from_pretrained(W/'Predictor.pt').to('xpu').eval().requires_grad_(False);started=time.time()
 with torch.inference_mode():
  for start in range(0,164,4):
   group=names[start:start+4];inputs=[];anchors=[]
   for n in group:
    x,sr=sf.read(data/n,dtype='float32');b,bsr=sf.read(R/'runs'/base/n,dtype='float32');assert sr==bsr==16000 and x.shape==b.shape==(48000,);inputs.append(.9*b+.1*x);anchors.append(b)
   with torch.autocast('xpu',dtype=torch.bfloat16):pred=model(torch.from_numpy(np.stack(inputs)).to('xpu'),sr=16000)
   for n,y,b in zip(group,pred.float().cpu().numpy(),anchors):
    assert y.shape==b.shape and np.isfinite(y).all();y*=np.sqrt((np.mean(b.astype('float64')**2)+1e-20)/(np.mean(y.astype('float64')**2)+1e-20));y*=min(1.,.999/max(float(abs(y).max()),1e-12));sf.write(out/n,y,16000,subtype='PCM_16')
   if (start+len(group))%16==0 or start+len(group)==164:print(json.dumps({'candidate':'r67_observation_refine10','done':start+len(group),'seconds':time.time()-started}),flush=True)
 (out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':[base],'method':'Re-enhance preferred estimate mixed with 10% original Noisy to retain observed speech clues; one identical global recipe for all inputs','original_Noisy_fraction':.1,'fixed_global_recipe':True,'query_filename_or_category_used_for_parameters':False,'Noisy_derived_baseline_rms_preserved':True,'reference_gain_or_time_fitted':False,'new_speech_generated':False,'checkpoint_sha256':hashlib.file_digest((W/'Predictor.pt').open('rb'),'sha256').hexdigest(),'seconds':time.time()-started},indent=2))
if __name__=='__main__':
 from xpu_lease import exclusive_xpu
 with exclusive_xpu():main()
