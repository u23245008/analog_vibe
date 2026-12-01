"""Independent model-only held-out Train-Noisy benchmark, no reference audio reads.
Selects extra clips by metadata/hash before scoring, disjoint from pseudo targets.
"""
import sys
from ssl_teacher_r13 import R,bridge,load_predictor
from pathlib import Path
import torch,numpy as np,soundfile as sf,json,hashlib,time
def main():
 root=R/'noisy_adaptation_r19/heldout';root.mkdir(exist_ok=True);split=json.loads((R/'noisy_adaptation_r11/split.json').read_text());teacher=json.loads((R/'noisy_adaptation_r19/teacher_manifest.json').read_text());used={r['file'] for r in teacher['rows']};allnames=sorted(split['category_by_file']);selected=[];group={}
 for speaker in split['withheld_speakers']:
  pool=sorted([n for n in allnames if n.startswith(speaker+'_') and n not in used],key=lambda n:hashlib.sha256(('r19extra'+n).encode()).hexdigest());assert len(pool)>=12
  for n in pool[:12]:selected.append(n);group[n]='withheld_speaker'
 for cat in split['withheld_noise_categories']:
  pool=sorted([n for n in allnames if split['category_by_file'][n]==cat and n not in used and n.split('_')[0] not in split['withheld_speakers']],key=lambda n:hashlib.sha256(('r19extra'+n).encode()).hexdigest());assert len(pool)>=8
  for n in pool[:8]:selected.append(n);group[n]='withheld_noise_category'
 assert len(selected)==48 and len(set(selected))==48 and not set(selected)&used and not set(selected)&set(split['noise_train']);(root/'selection.json').write_text(json.dumps({'files':sorted(selected),'groups':group,'provided_clean_used_for_selection':False,'excluded_all_teacher_inputs':True,'no_reference_metric_used_for_selection':True,'scope':'Model-only additional-training holdout; external pretraining uncontrolled, not a hidden-test proof'},indent=2));data=Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root'])/'train/noisy';m=json.loads((R/'noisy_adaptation_r19/training_manifest.json').read_text());assert m['complete'] and not m['provided_clean_used'];weights={'initial_r11':R/'noisy_adaptation_r11/checkpoints/ema_step0192.pt','updated_r19':R/'noisy_adaptation_r19/checkpoints'/m['selected_checkpoint']};bridge();torch.set_num_threads(4)
 for label,weight in weights.items():
  out=root/label;out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists();model=load_predictor(weight).eval().requires_grad_(False);names=sorted(selected);start=time.time()
  with torch.inference_mode():
   for offset in range(0,len(names),4):
    batch=names[offset:offset+4];waves=[sf.read(data/n,dtype='float32') for n in batch];assert all(sr==16000 and x.shape==(48000,) for x,sr in waves)
    with torch.autocast('xpu',dtype=torch.bfloat16):pred=model(torch.from_numpy(np.stack([x for x,sr in waves])).to('xpu'),sr=16000)
    for name,y in zip(batch,pred.float().cpu().numpy()):
     assert np.isfinite(y).all() and y.shape==(48000,);y*=min(1.,.999/max(float(abs(y).max()),1e-12));sf.write(out/name,y,16000,subtype='PCM_16')
    if (offset+len(batch))%16==0:print(json.dumps({'heldout_model':label,'done':offset+len(batch),'seconds':time.time()-start}),flush=True)
  (out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'native_model_level':True,'reference_gain_or_time_fitted':False,'checkpoint_sha256':hashlib.file_digest(weight.open('rb'),'sha256').hexdigest()},indent=2));del model;torch.xpu.empty_cache()
 (root/'all_outputs_complete.json').write_text(json.dumps({'complete':True,'models':list(weights),'files_each':48,'provided_clean_used':False}))
if __name__=='__main__':main()
