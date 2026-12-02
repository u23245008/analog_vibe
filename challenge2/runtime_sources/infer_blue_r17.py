"""Neural refinement of new split-reference Noisy frontends; no evaluator imports."""
import sys
from infer_gap_r6 import R,W,bridge,strict_constructor
from infer_student_r8 import install_exact_istft_length
from pathlib import Path
import argparse,json,hashlib,time,shutil
import numpy as np,soundfile as sf,torch

def main():
 p=argparse.ArgumentParser();p.add_argument('--strength',choices=['75','100','115','135','150'],default='100');p.add_argument('--model',choices=['public','student'],default='public');p.add_argument('--front');p.add_argument('--base',default='r11_joint_r11');p.add_argument('--tag');p.add_argument('--batch-size',type=int,default=4);a=p.parse_args();assert 1<=a.batch_size<=4;front=a.front or 'r17_blue_front'+a.strength;base=a.base;fm=json.loads((R/'runs'/front/'inference_complete.json').read_text());bm=json.loads((R/'runs'/base/'inference_complete.json').read_text());assert all(m['complete'] and not m['provided_clean_used_in_inference'] for m in [fm,bm]);names=sorted(fm['input_files']);assert set(names)==set(bm['input_files']);eligible=sorted(fm['eligible_files']);tag=a.tag or 'r17_blue_'+a.model+a.strength;assert all(Path(s).name==s for s in [tag,front,base]);out=R/'runs'/tag;out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists();bridge();torch.set_num_threads(4)
 from models.predictor.tfgridnet import TFGridNet
 install_exact_istft_length(TFGridNet);strict_constructor(TFGridNet);model=TFGridNet.from_pretrained(W/'Predictor.pt');weight=W/'Predictor.pt'
 if a.model=='student':
  root=R/'noisy_adaptation_r11';m=json.loads((root/'training_manifest.json').read_text());assert not m['provided_clean_used'] and not m['validation_audio_used'];weight=root/'checkpoints'/m['selected_checkpoint'];c=torch.load(weight,map_location='cpu',weights_only=True,mmap=True);model.load_state_dict(c['model'],strict=True);del c
 model.to('xpu').eval().requires_grad_(False)
 for name in set(names)-set(eligible):shutil.copyfile(R/'runs'/base/name,out/name)
 start=time.time()
 with torch.inference_mode():
  for offset in range(0,len(eligible),a.batch_size):
   group=eligible[offset:offset+a.batch_size];waves=[sf.read(R/'runs'/front/name,dtype='float32') for name in group];anchors=[sf.read(R/'runs'/base/name,dtype='float32') for name in group];assert all(sr==16000 and x.shape==(48000,) for x,sr in waves+anchors)
   with torch.autocast('xpu',dtype=torch.bfloat16):pred=model(torch.from_numpy(np.stack([x for x,sr in waves])).to('xpu'),sr=16000)
   for name,y,(b,sr) in zip(group,pred.float().cpu().numpy(),anchors):
    assert np.isfinite(y).all() and y.shape==b.shape;y*=np.sqrt((np.mean(b.astype('float64')**2)+1e-20)/(np.mean(y.astype('float64')**2)+1e-20));y*=min(1.,.999/max(float(abs(y).max()),1e-12));sf.write(out/name,y,sr,subtype='PCM_16')
   if (offset+len(group))%16==0 or offset+len(group)==len(eligible):print(json.dumps({'candidate':tag,'done':offset+len(group),'eligible':len(eligible),'seconds':time.time()-start}),flush=True)
 (out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'eligible_files':eligible,'parents':[front,base],'model':a.model,'checkpoint_sha256':hashlib.file_digest(weight.open('rb'),'sha256').hexdigest(),'strict_state_load':True,'precision':'BF16 inference, FP32 stored weights','batch_size':a.batch_size,'reference_gain_or_time_fitted':False,'Noisy_derived_baseline_rms_preserved':True,'fixed_global_recipe':True,'unmatched_fallback':'Exact Noisy-derived current baseline','seconds':time.time()-start},indent=2))
if __name__=='__main__':
 from xpu_lease import exclusive_xpu
 with exclusive_xpu():main()
