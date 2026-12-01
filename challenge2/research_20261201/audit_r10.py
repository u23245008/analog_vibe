"""Weight and data-flow audit, never reference audio."""
import sys
from infer_gap_r6 import R,W
import torch,json,hashlib,argparse

def main():
 p=argparse.ArgumentParser();p.add_argument('--training-root',default='noisy_adaptation_r10');a=p.parse_args();root=R/a.training_root;m=json.loads((root/'training_manifest.json').read_text());s=json.loads((R/'noisy_adaptation_r10/split.json').read_text());assert m['complete'] and s['complete'] and not m['provided_clean_used'] and not m['validation_audio_used'] and not m['new_speech_generated'];assert not set(m['speech_train'])&set(m['speech_proxy']) and not set(m['noise_train'])&set(m['noise_unseen_proxy']);assert all(s['cluster_by_file'][n] not in s['withheld_noise_clusters'] and n.split('_')[0] not in s['withheld_speakers'] for n in m['noise_train']+m['speech_train'])
 initial=torch.load(W/'Predictor.pt',map_location='cpu',weights_only=True,mmap=True);initial=initial.get('generator',initial.get('model'));weight=root/'checkpoints'/m['selected_checkpoint'];ck=torch.load(weight,map_location='cpu',weights_only=True,mmap=True);assert not ck['provided_clean_used'] and not ck['validation_audio_used'];state=ck['model'];assert set(initial)==set(state);changed=[k for k in initial if not torch.equal(initial[k],state[k])];assert changed and set(changed)<=set(m['trainable_names'])
 sources=['prepare_r10.py','train_r10.py','infer_r10.py','audit_r10.py','smoke_r10.py'];j={'passed':True,'provided_clean_used':False,'validation_audio_used_in_training':False,'new_speech_generated':False,'trainable_parameters':m['trainable_parameters'],'changed_tensors':changed,'withheld_noise_clusters_excluded_from_training':True,'withheld_speakers_excluded_from_training':True,'checkpoint_sha256':hashlib.sha256(weight.read_bytes()).hexdigest(),'source_hashes':{n:hashlib.sha256((R/n).read_bytes()).hexdigest() for n in sources}}
 (root/'parameter_provenance_audit.json').write_text(json.dumps(j,indent=2));print(json.dumps({k:v for k,v in j.items() if k not in ['changed_tensors','source_hashes']}))
if __name__=='__main__':main()
