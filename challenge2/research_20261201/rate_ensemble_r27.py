"""Invertible time-rate inference variation of existing Noisy; no new voice or GT."""
import sys
from infer_gap_r6 import R,W,bridge,strict_constructor
from infer_student_r8 import install_exact_istft_length
from pathlib import Path
import json,time,hashlib
import numpy as np,soundfile as sf,torch
from scipy.signal import resample_poly

def main():
 base='r26_complement_a25_p100';meta=json.loads((R/'runs'/base/'inference_complete.json').read_text());assert meta['complete'] and not meta['provided_clean_used_in_inference'];data=Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root']);names=sorted(meta['input_files']);tag='r27_gap_rate110';out=R/'runs'/tag;out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists();bridge();torch.set_num_threads(4)
 from models.predictor.tfgridnet import TFGridNet
 install_exact_istft_length(TFGridNet);strict_constructor(TFGridNet);model=TFGridNet.from_pretrained(W/'Predictor.pt').to('xpu').eval().requires_grad_(False);start=time.time()
 with torch.inference_mode():
  for offset in range(0,len(names),4):
   group=names[offset:offset+4];waves=[sf.read(data/'validation/noisy'/n,dtype='float32') for n in group];assert all(sr==16000 and x.shape==(48000,) for x,sr in waves);warped=np.stack([resample_poly(x,11,10) for x,sr in waves]);assert warped.shape==(len(group),52800)
   with torch.autocast('xpu',dtype=torch.bfloat16):pred=model(torch.from_numpy(warped).to('xpu'),sr=16000)
   for name,y in zip(group,pred.float().cpu().numpy()):
    y=resample_poly(y,10,11);b,sr=sf.read(R/'runs'/base/name,dtype='float32');assert y.shape==b.shape==(48000,);y*=np.sqrt((np.mean(b.astype('float64')**2)+1e-20)/(np.mean(y.astype('float64')**2)+1e-20));y*=min(1.,.999/max(float(abs(y).max()),1e-12));assert np.isfinite(y).all();sf.write(out/name,y,sr,subtype='PCM_16')
   if (offset+len(group))%16==0 or offset+len(group)==len(names):print(json.dumps({'candidate':tag,'done':offset+len(group),'seconds':time.time()-start}),flush=True)
 (out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':[base],'checkpoint_sha256':hashlib.file_digest((W/'Predictor.pt').open('rb'),'sha256').hexdigest(),'strict_state_load':True,'precision':'BF16 forward FP32 weights','method':'Resample existing Noisy by 11/10, neural enhancement, inverse 10/11, no GT alignment or fitting','new_speech_generated':False,'Noisy_derived_baseline_rms_preserved':True,'fixed_global_recipe':True,'reference_gain_or_time_fitted':False,'seconds':time.time()-start},indent=2))
if __name__=='__main__':main()
