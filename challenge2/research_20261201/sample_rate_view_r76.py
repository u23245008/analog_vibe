"""Proper 32kHz model-rate view; preserve speech timing and output format."""
import sys
from infer_gap_r6 import R,W,bridge,strict_constructor
from infer_student_r8 import install_exact_istft_length
import torch,numpy as np,soundfile as sf,json,time,hashlib
from scipy.signal import resample_poly
def main():
 front='r38_resolution_front115';base='r72_joint_wave_q50_level50';ms=[json.loads((R/'runs'/n/'inference_complete.json').read_text()) for n in [front,base]];names=sorted(ms[0]['input_files']);assert len(names)==164 and all(m['complete'] and not m['provided_clean_used_in_inference'] and set(m['input_files'])==set(names) for m in ms);out=R/'runs/r76_model_rate32k';out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists();bridge();torch.set_num_threads(4)
 from models.predictor.tfgridnet import TFGridNet
 install_exact_istft_length(TFGridNet);strict_constructor(TFGridNet);model=TFGridNet.from_pretrained(W/'Predictor.pt').to('xpu').eval().requires_grad_(False);started=time.time()
 with torch.inference_mode():
  for start in range(0,164,2):
   group=names[start:start+2]
   if all((out/n).exists() and sf.info(out/n).frames==48000 and sf.info(out/n).samplerate==16000 and sf.info(out/n).channels==1 and sf.info(out/n).subtype=='PCM_16' for n in group):continue
   waves=[sf.read(R/'runs'/front/n,dtype='float32') for n in group];assert all(sr==16000 and x.shape==(48000,) for x,sr in waves);inputs=np.stack([resample_poly(x,2,1) for x,sr in waves]);assert inputs.shape==(len(group),96000)
   with torch.autocast('xpu',dtype=torch.bfloat16):pred=model(torch.from_numpy(inputs).to('xpu'),sr=32000)
   for n,y in zip(group,pred.float().cpu().numpy()):
    y=resample_poly(y,1,2);b,sr=sf.read(R/'runs'/base/n,dtype='float32');assert y.shape==b.shape==(48000,) and sr==16000 and np.isfinite(y).all();y*=np.sqrt((np.mean(b.astype('float64')**2)+1e-20)/(np.mean(y.astype('float64')**2)+1e-20));y*=min(1.,.999/max(float(abs(y).max()),1e-12));sf.write(out/n,y,16000,subtype='PCM_16')
   if (start+len(group))%16==0 or start+len(group)==164:print(json.dumps({'candidate':'r76_model_rate32k','done':start+len(group),'seconds':time.time()-started}),flush=True)
 (out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':[front,base],'method':'Resample existing 16kHz Noisy to 32kHz, call sample-rate-aware frozen model with sr=32000, resample restored output to 16kHz; duration and pitch retained','model_sample_rate':32000,'input_and_output_sample_rate':16000,'fixed_global_recipe':True,'Noisy_derived_baseline_rms_preserved':True,'reference_gain_or_time_fitted':False,'new_speech_generated':False,'checkpoint_sha256':hashlib.file_digest((W/'Predictor.pt').open('rb'),'sha256').hexdigest(),'seconds':time.time()-started},indent=2))
if __name__=='__main__':
 from xpu_lease import exclusive_xpu
 with exclusive_xpu():main()
