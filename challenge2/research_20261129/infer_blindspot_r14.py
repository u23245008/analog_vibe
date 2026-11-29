"""Strict inference of completed Noisy-only semantic adaptation; no scorer imports."""
import sys
from ssl_teacher_r13 import R,W,bridge,load_predictor
from pathlib import Path
import json,time,hashlib,torch,numpy as np,soundfile as sf

def main():
 root=R/'noisy_adaptation_r14';m=json.loads((root/'training_manifest.json').read_text());assert m['complete'] and not m['provided_clean_used'] and not m['validation_audio_used'] and not m['reference_metric_labels_used'];weight=root/'checkpoints'/m['selected_checkpoint'];bridge();torch.set_num_threads(4);model=load_predictor(weight).eval().requires_grad_(False);data=Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root'])/'validation/noisy';base='r11_joint_r11';bm=json.loads((R/'runs'/base/'inference_complete.json').read_text());names=sorted(p.name for p in data.glob('*.wav'));assert bm['complete'] and not bm['provided_clean_used_in_inference'] and len(names)==164 and set(bm['input_files'])==set(names);outs=[R/'runs/r14_student_direct',R/'runs/r14_student_native']
 for out in outs:out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
 started=time.time()
 with torch.inference_mode():
  for offset in range(0,len(names),4):
   group=names[offset:offset+4];waves=[sf.read(data/n,dtype='float32') for n in group];anchors=[sf.read(R/'runs'/base/n,dtype='float32') for n in group];assert all(sr==16000 and x.shape==(48000,) for x,sr in waves+anchors)
   with torch.autocast('xpu',dtype=torch.bfloat16):prediction=model(torch.from_numpy(np.stack([x for x,sr in waves])).to('xpu'),sr=16000)
   for name,y,(anchor,sr) in zip(group,prediction.float().cpu().numpy(),anchors):
    assert y.shape==anchor.shape and np.isfinite(y).all();native=y.copy();native*=min(1.,.999/max(float(abs(native).max()),1e-12));y*=np.sqrt((np.mean(anchor.astype('float64')**2)+1e-20)/(np.mean(y.astype('float64')**2)+1e-20));y*=min(1.,.999/max(float(abs(y).max()),1e-12));sf.write(outs[0]/name,y,sr,subtype='PCM_16');sf.write(outs[1]/name,native,sr,subtype='PCM_16')
   print(json.dumps({'candidate':'r14_student_direct','done':offset+len(group),'seconds':time.time()-started}),flush=True)
 common={'complete':True,'provided_clean_used_in_inference':False,'provided_clean_used_in_training':False,'input_files':names,'model':'Own guarded masked-Noisy adaptation of public GAP using Train Noisy only','checkpoint_sha256':hashlib.sha256(weight.read_bytes()).hexdigest(),'training_manifest_sha256':hashlib.sha256((root/'training_manifest.json').read_bytes()).hexdigest(),'strict_state_load':True,'inference_precision':'BF16 autocast with FP32 stored weights','batch_size':4,'reference_gain_or_time_fitted':False,'seconds':time.time()-started}
 for out in outs:(out/'inference_complete.json').write_text(json.dumps({**common,'parents':[base] if out==outs[0] else [],'parents_use':'Noisy-derived level anchor only' if out==outs[0] else 'None','native_model_level':out==outs[1],'Noisy_derived_baseline_rms_preserved':out==outs[0]},indent=2))
if __name__=='__main__':main()
