"""Full-hop reflection context, one fixed rule for every Noisy input."""
import sys
from infer_gap_r6 import R,W,bridge,strict_constructor
from infer_student_r8 import install_exact_istft_length
import torch,numpy as np,soundfile as sf,json,time,hashlib
def main():
 front='r38_resolution_front115';base='r59_conservative_75';fm=json.loads((R/'runs'/front/'inference_complete.json').read_text());bm=json.loads((R/'runs'/base/'inference_complete.json').read_text());assert fm['complete'] and bm['complete'] and not fm['provided_clean_used_in_inference'] and not bm['provided_clean_used_in_inference'];names=sorted(bm['input_files']);assert set(names)==set(fm['input_files']) and len(names)==164;out=R/'runs/r61_context4096';out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists();bridge();torch.set_num_threads(4)
 from models.predictor.tfgridnet import TFGridNet
 install_exact_istft_length(TFGridNet);strict_constructor(TFGridNet);model=TFGridNet.from_pretrained(W/'Predictor.pt').to('xpu').eval().requires_grad_(False);padding=4096;started=time.time()
 with torch.inference_mode():
  for start in range(0,len(names),4):
   group=names[start:start+4];waves=[sf.read(R/'runs'/front/n,dtype='float32') for n in group];assert all(sr==16000 and x.shape==(48000,) for x,sr in waves);inputs=np.stack([np.pad(x,(padding,padding),mode='reflect') for x,sr in waves])
   with torch.autocast('xpu',dtype=torch.bfloat16):pred=model(torch.from_numpy(inputs).to('xpu'),sr=16000)
   for n,y in zip(group,pred.float().cpu().numpy()):
    y=y[padding:padding+48000];b,sr=sf.read(R/'runs'/base/n,dtype='float32');assert y.shape==b.shape and np.isfinite(y).all();y*=np.sqrt((np.mean(b.astype('float64')**2)+1e-20)/(np.mean(y.astype('float64')**2)+1e-20));y*=min(1.,.999/max(float(abs(y).max()),1e-12));sf.write(out/n,y,sr,subtype='PCM_16')
   if (start+len(group))%16==0 or start+len(group)==164:print(json.dumps({'candidate':'r61_context4096','done':start+len(group),'seconds':time.time()-started}),flush=True)
 (out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':[front,base],'method':'256ms reflection context on each side, full multiple of neural STFT hop to preserve frame grid; neural restoration then exact center crop','padding_each_side':padding,'context_source':'Only the same existing Noisy waveform; no neighbor, filename, reference waveform or synthesized speaker','fixed_global_recipe':True,'Noisy_derived_baseline_rms_preserved':True,'reference_gain_or_time_fitted':False,'new_speech_generated':False,'checkpoint_sha256':hashlib.file_digest((W/'Predictor.pt').open('rb'),'sha256').hexdigest(),'seconds':time.time()-started},indent=2))
if __name__=='__main__':
 from xpu_lease import exclusive_xpu
 with exclusive_xpu():main()
