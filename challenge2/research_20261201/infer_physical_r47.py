"""Inference of completed Train-Noisy-only physical-target model; scoring separate."""
import sys
def main():
 from ssl_teacher_r13 import R,bridge,load_predictor
 from pathlib import Path
 import json,time,hashlib,torch,numpy as np,soundfile as sf
 root=R/'noisy_adaptation_r47';m=json.loads((root/'training_manifest.json').read_text());audit=json.loads((root/'parameter_provenance_audit.json').read_text());assert m['complete'] and audit['passed'] and not m['provided_clean_used'] and not m['validation_audio_used'];weight=root/'checkpoints'/m['selected_checkpoint'];bridge();torch.set_num_threads(4);model=load_predictor(weight).eval().requires_grad_(False);data=Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root'])/'validation/noisy';names=sorted(p.name for p in data.glob('*.wav'));base='r38_resolution_fusion_a10_p50';bm=json.loads((R/'runs'/base/'inference_complete.json').read_text());assert bm['complete'] and not bm['provided_clean_used_in_inference'] and set(bm['input_files'])==set(names);outs=[R/'runs/r47_student_direct',R/'runs/r47_student_native']
 for out in outs:out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
 start=time.time()
 with torch.inference_mode():
  for offset in range(0,len(names),4):
   group=names[offset:offset+4];waves=[sf.read(data/n,dtype='float32') for n in group];anchors=[sf.read(R/'runs'/base/n,dtype='float32') for n in group];assert all(sr==16000 and x.shape==(48000,) for x,sr in waves+anchors)
   with torch.autocast('xpu',dtype=torch.bfloat16):pred=model(torch.from_numpy(np.stack([x for x,sr in waves])).to('xpu'),sr=16000)
   for name,y,(b,sr) in zip(group,pred.float().cpu().numpy(),anchors):
    assert y.shape==b.shape and np.isfinite(y).all();native=y.copy();native*=min(1.,.999/max(float(abs(native).max()),1e-12));y*=np.sqrt((np.mean(b.astype('float64')**2)+1e-20)/(np.mean(y.astype('float64')**2)+1e-20));y*=min(1.,.999/max(float(abs(y).max()),1e-12));sf.write(outs[0]/name,y,sr,subtype='PCM_16');sf.write(outs[1]/name,native,sr,subtype='PCM_16')
   if (offset+len(group))%16==0 or offset+len(group)==len(names):print(json.dumps({'candidate':'r47_student_direct','done':offset+len(group),'seconds':time.time()-start}),flush=True)
 for out in outs:(out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'provided_clean_used_in_training':False,'validation_audio_used_in_training':False,'input_files':names,'model':'Own Train-Noisy-only uncertainty-masked physical-target adaptation of public GAP','checkpoint_sha256':hashlib.file_digest(weight.open('rb'),'sha256').hexdigest(),'strict_state_load':True,'precision':'BF16 inference with FP32 stored weights','parents':[base] if out==outs[0] else [],'reference_gain_or_time_fitted':False,'Noisy_derived_baseline_rms_preserved':out==outs[0],'native_model_level':out==outs[1],'seconds':time.time()-start},indent=2))
if __name__=='__main__':
 from xpu_lease import exclusive_xpu
 with exclusive_xpu():main()

