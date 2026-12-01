"""Parameter/provenance audit; compares model weights, never audio references."""
import sys
from infer_gap_r6 import R,W
import json,torch,hashlib
root=R/'noisy_adaptation_r8';m=json.loads((root/'training_manifest.json').read_text());assert m['complete'] and m['provided_clean_used'] is False and m['validation_audio_used'] is False
base=torch.load(W/'Predictor.pt',map_location='cpu',weights_only=True,mmap=True);base=base['generator'] if 'generator' in base else base['model']
p=root/'checkpoints'/m['selected_checkpoint'];child=torch.load(p,map_location='cpu',weights_only=True,mmap=True)['model'];assert set(base)==set(child)
changed=[k for k in base if not torch.equal(base[k],child[k])];learned=set(m['trainable_names']);assert changed and set(changed)<=learned
teacher=json.loads((R/'noisy_adaptation_r7/teacher_manifest.json').read_text());assert teacher['complete'] and teacher['provided_clean_used'] is False and teacher['validation_audio_used'] is False
assert m['teacher_manifest_sha256']==hashlib.sha256((R/'noisy_adaptation_r7/teacher_manifest.json').read_bytes()).hexdigest()
j={'passed':True,'provided_clean_audio_used':False,'validation_audio_used_for_training':False,'trainable_parameters':m['trainable_parameters'],'changed_tensors':changed,'all_other_weights_bitwise_unchanged':True,'teacher_checkpoint_hashes':teacher['checkpoint_hashes'],'checkpoint_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'source_hashes':{n:hashlib.sha256((R/n).read_bytes()).hexdigest() for n in ['prepare_teacher_r7.py','train_noisy_r8.py','infer_student_r8.py','finish_student_r8.py']}}
(root/'parameter_provenance_audit.json').write_text(json.dumps(j,indent=2));print(json.dumps({k:v for k,v in j.items() if k not in ['changed_tensors','source_hashes','teacher_checkpoint_hashes']}))

