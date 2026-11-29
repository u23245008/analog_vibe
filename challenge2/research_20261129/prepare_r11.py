"""Prepare stricter category-held-out Train-Noisy adaptation, metadata only.
No Clean waveform or course answer code. Metadata Clean paths are discarded.
"""
import sys
from pathlib import Path
import json,csv,hashlib,collections,shutil
import numpy as np
R=Path(__file__).resolve().parent

def main():
 root=R/'noisy_adaptation_r11';root.mkdir(exist_ok=True);assert not (root/'split.json').exists();data=Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root']);teacher=R/'noisy_adaptation_r7';tm=json.loads((teacher/'teacher_manifest.json').read_text());bank=R/'noisy_only_cache/train_noise_bank_r9';bm=json.loads((bank/'complete.json').read_text());assert tm['complete'] and bm['complete'] and not tm['provided_clean_used'] and not bm['provided_clean_used']
 with (data/'train/samples.csv').open(encoding='utf-8-sig') as f:rows=[{k:v for k,v in row.items() if k!='clean_path'} for row in csv.DictReader(f)]
 mapping={Path(row['noisy_path']).name:row for row in rows};assert len(mapping)==1296 and set(mapping)==set(bm['input_files']);counts=collections.Counter(row['noise_category'] for row in rows);available=sorted(k for k,v in counts.items() if 25<=v<=220);rng=np.random.default_rng(411);held_categories=sorted(rng.choice(available,3,replace=False).tolist());held_speakers=['speaker017','speaker030'];category={n:r['noise_category'] for n,r in mapping.items()};code={n:r['noise_collection']+'::'+r['noise_code'] for n,r in mapping.items()}
 speech_train=[n for n in tm['input_files'] if category[n] not in held_categories and n.split('_')[0] not in held_speakers];speech_proxy=sorted([n for n in tm['input_files'] if n not in speech_train],key=lambda n:hashlib.sha256(('r11proxy'+n).encode()).hexdigest())[:24];noise_train=sorted(n for n in mapping if category[n] not in held_categories and n.split('_')[0] not in held_speakers);unseen=sorted(n for n in mapping if category[n] in held_categories);assert len(speech_train)>=80 and len(speech_proxy)>=16 and len(noise_train)>=500 and len(unseen)>=50
 j={'complete':True,'provided_clean_used':False,'validation_audio_used':False,'new_speech_generated':False,'audio_sources':'Existing Train Noisy and frozen-model estimates only','seed':411,'teacher_root':'noisy_adaptation_r7','teacher_dir':tm['pseudo_sources_dir'],'teacher_manifest_sha256':hashlib.sha256((teacher/'teacher_manifest.json').read_bytes()).hexdigest(),'noise_bank_root':'noisy_only_cache/train_noise_bank_r9','noise_bank_manifest_sha256':hashlib.sha256((bank/'complete.json').read_bytes()).hexdigest(),'speech_train':speech_train,'speech_proxy':speech_proxy,'noise_train':noise_train,'noise_unseen_proxy':unseen,'withheld_noise_clusters':[],'withheld_noise_categories':held_categories,'withheld_speakers':held_speakers,'category_by_file':category,'noise_identity_by_file':code,'split_limitation':'Complete categories excluded from this additional learning only; external pretraining is uncontrolled and this is not hidden-test proof'}
 (root/'split.json').write_text(json.dumps(j,indent=2));shutil.copyfile(R/'noisy_adaptation_r10/precision_smoke.json',root/'precision_smoke.json');print(json.dumps({'withheld_categories':held_categories,**{k:len(j[k]) for k in ['speech_train','speech_proxy','noise_train','noise_unseen_proxy']}}))
if __name__=='__main__':main()
