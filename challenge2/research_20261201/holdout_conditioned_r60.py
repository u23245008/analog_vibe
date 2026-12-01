"""Compare completed raw models on 48 excluded Noisy clips; never reads labels."""
import sys
from pathlib import Path
import json,time,hashlib

def main():
 from ssl_teacher_r13 import R,bridge,load_predictor
 from infer_gap_r6 import W,strict_constructor
 from infer_student_r8 import install_exact_istft_length
 import torch,numpy as np,soundfile as sf
 root=R/'noisy_adaptation_r60/heldout';root.mkdir(exist_ok=True)
 manifest=json.loads((R/'noisy_adaptation_r60/training_manifest.json').read_text());assert manifest['complete'] and not manifest['provided_clean_used'] and not manifest['validation_audio_used']
 selection=json.loads((R/'noisy_adaptation_r19/heldout/selection.json').read_text());names=sorted(selection['files']);assert len(names)==48
 teacher=json.loads((R/'noisy_adaptation_r60/teacher_manifest.json').read_text());used={row['file'] for row in teacher['rows']};assert not used.intersection(names)
 split=json.loads((R/'noisy_adaptation_r11/split.json').read_text());assert not set(names).intersection(split['noise_train'])
 (root/'selection.json').write_text(json.dumps({**selection,'excluded_all_r60_target_inputs':True,'scope':'Raw model additional-learning holdout only; public pretraining uncontrolled; does not validate the complete reference-assisted pipeline'},indent=2))
 data=Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root'])/'train/noisy';bridge();torch.set_num_threads(4)
 from models.predictor.tfgridnet import TFGridNet
 install_exact_istft_length(TFGridNet);TFGridNet._r13_exact_length=True;strict_constructor(TFGridNet)
 import shutil
 initial=R/'noisy_adaptation_r19/heldout/initial_r11';im=json.loads((initial/'inference_complete.json').read_text());assert im['checkpoint_sha256']==manifest['source_checkpoint_sha256'] and set(im['input_files'])==set(names) and not im['provided_clean_used_in_inference'];init_out=root/'initial_r11';init_out.mkdir(exist_ok=True)
 for n in names:shutil.copyfile(initial/n,init_out/n)
 (init_out/'inference_complete.json').write_text(json.dumps(im,indent=2));weights={'updated_r60':R/'noisy_adaptation_r60/checkpoints'/manifest['selected_checkpoint']}
 for label,weight in weights.items():
  out=root/label;out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
  if label=='initial_public':model=TFGridNet.from_pretrained(weight).to('xpu').eval().requires_grad_(False)
  else:model=load_predictor(weight).eval().requires_grad_(False)
  start=time.time()
  with torch.inference_mode():
   for offset in range(0,48,4):
    group=names[offset:offset+4];waves=[sf.read(data/n,dtype='float32') for n in group];assert all(sr==16000 and x.shape==(48000,) for x,sr in waves)
    with torch.autocast('xpu',dtype=torch.bfloat16):pred=model(torch.from_numpy(np.stack([x for x,sr in waves])).to('xpu'),sr=16000)
    for name,y in zip(group,pred.float().cpu().numpy()):
     assert y.shape==(48000,) and np.isfinite(y).all();y*=min(1.,.999/max(float(abs(y).max()),1e-12));sf.write(out/name,y,16000,subtype='PCM_16')
    if (offset+len(group))%16==0:print(json.dumps({'holdout':label,'done':offset+len(group),'seconds':time.time()-start}),flush=True)
  (out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'native_model_level':True,'reference_gain_or_time_fitted':False,'checkpoint_sha256':hashlib.file_digest(weight.open('rb'),'sha256').hexdigest()},indent=2));del model;torch.xpu.empty_cache()
 (root/'all_outputs_complete.json').write_text(json.dumps({'complete':True,'models':['initial_r11']+list(weights),'files_each':48,'provided_clean_used':False}))

if __name__=='__main__':
 from xpu_lease import exclusive_xpu
 with exclusive_xpu():main()
