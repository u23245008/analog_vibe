"""Reverse-time denoising view for Noisy inputs without a confident noise match.
Reverse the existing input, restore it, then reverse the output back exactly.
No new speaker, transcript, clean waveform, or reference score is generated.
"""
import sys
from infer_gap_r6 import R,W,bridge,strict_constructor
from infer_student_r8 import install_exact_istft_length
from pathlib import Path
import torch,numpy as np,soundfile as sf,json,hashlib,time,shutil
def main():
 base='r73_view_delta_envelope50';bm=json.loads((R/'runs'/base/'inference_complete.json').read_text());fm=json.loads((R/'runs/r82_diverse_front100/inference_complete.json').read_text());assert all(m['complete'] and not m['provided_clean_used_in_inference'] for m in [bm,fm]);names=sorted(bm['input_files']);assert len(names)==164 and set(fm['input_files'])==set(names);eligible=sorted(set(names)-set(fm['eligible_files']));data=Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root'])/'validation/noisy';out=R/'runs/r86_unmatched_reverse';out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists();bridge();torch.set_num_threads(4)
 from models.predictor.tfgridnet import TFGridNet
 install_exact_istft_length(TFGridNet);strict_constructor(TFGridNet);model=TFGridNet.from_pretrained(W/'Predictor.pt').to('xpu').eval().requires_grad_(False);started=time.time()
 for n in set(names)-set(eligible):shutil.copyfile(R/'runs'/base/n,out/n)
 with torch.inference_mode():
  for start in range(0,len(eligible),4):
   group=eligible[start:start+4];waves=[sf.read(data/n,dtype='float32') for n in group];assert all(sr==16000 and x.shape==(48000,) for x,sr in waves);inputs=np.stack([x[::-1].copy() for x,sr in waves])
   with torch.autocast('xpu',dtype=torch.bfloat16):pred=model(torch.from_numpy(inputs).to('xpu'),sr=16000)
   for n,y in zip(group,pred.float().cpu().numpy()):
    y=y[::-1].copy();b,sr=sf.read(R/'runs'/base/n,dtype='float32');assert sr==16000 and y.shape==b.shape and np.isfinite(y).all();y*=np.sqrt((np.mean(b.astype('float64')**2)+1e-20)/(np.mean(y.astype('float64')**2)+1e-20));y*=min(1.,.999/max(float(abs(y).max()),1e-12));sf.write(out/n,y,16000,subtype='PCM_16')
   if (start+len(group))%16==0 or start+len(group)==len(eligible):print(json.dumps({'reverse_view':start+len(group),'eligible':len(eligible),'seconds':time.time()-started}),flush=True)
 (out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'eligible_files':eligible,'parents':[base,'r82_diverse_front100'],'method':'Public GAP on reversed existing Noisy, then exact inverse time reversal; only when original Noisy lacks a confident independent-reference match','checkpoint_sha256':hashlib.file_digest((W/'Predictor.pt').open('rb'),'sha256').hexdigest(),'strict_state_load':True,'precision':'BF16','new_speech_generated':False,'noise_category_filename_or_true_reference_metric_used_for_routing':False,'fixed_global_recipe':True,'reference_gain_or_time_fitted':False,'Noisy_derived_baseline_rms_preserved':True,'seconds':time.time()-started},indent=2))
if __name__=='__main__':
 from xpu_lease import exclusive_xpu
 with exclusive_xpu():main()
