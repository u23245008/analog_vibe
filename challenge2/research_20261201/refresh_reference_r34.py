"""Refresh Noisy-only Train speech estimates; never import a scorer or Clean audio."""
import sys
from infer_gap_r6 import R,W,bridge,strict_constructor
from infer_student_r8 import install_exact_istft_length
from pathlib import Path
import argparse,json,time,hashlib
import torch,numpy as np,soundfile as sf

def select(scope):
 if scope=='train141':
  split=json.loads((R/'noisy_adaptation_r11/split.json').read_text());assert not split['provided_clean_used'] and not split['validation_audio_used'];return sorted(set(split['speech_train']+split['speech_proxy'])),[]
 probe=json.loads((R/'research_r18/expanded_probe.json').read_text());assert probe['complete'] and not probe['provided_clean_used'];old=set(json.loads((R/'runs/r18_expand_front100/inference_complete.json').read_text())['eligible_files']);refs=set();queries=[]
 for row in probe['rows']:
  if scope=='sparse' and row['file'] in old:continue
  if scope=='trusted' and row['file'] not in old:continue
  limit=3 if scope=='sparse' else 12 if scope=='trusted' else 32;threshold=.45 if scope=='sparse' else .35;top=.45 if scope=='sparse' else .6;matches=row['matches']
  if not matches or abs(matches[0]['correlation'])<top:continue
  group=[];speakers=set()
  for m in matches:
   name=m['reference'];speaker=name.split('_')[0]
   if abs(m['correlation'])<threshold or speaker in speakers:continue
   group.append(name);speakers.add(speaker)
   if len(group)>=limit:break
  refs.update(group);queries.append(row['file'])
 return sorted(refs),queries

def main():
 p=argparse.ArgumentParser();p.add_argument('--scope',choices=['sparse','trusted','expanded','train141'],required=True);p.add_argument('--plan-only',action='store_true');a=p.parse_args();names,queries=select(a.scope);root=R/'noisy_only_cache/train_gap_native_r34';voices=root/'voices';voices.mkdir(parents=True,exist_ok=True);data=Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root']);weight=W/'Predictor.pt';sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();checkpoint=sha(weight);records=json.loads((root/'sources.json').read_text()) if (root/'sources.json').exists() else {};pending=[]
 for name in names:
  assert Path(name).name==name;source=data/'train/noisy'/name;entry=records.get(name)
  if entry and (voices/name).exists():assert entry['source_noisy_sha256']==sha(source) and entry['voice_sha256']==sha(voices/name) and entry['checkpoint_sha256']==checkpoint
  else:pending.append(name)
 print(json.dumps({'scope':a.scope,'train_noisy_refs':len(names),'pending':len(pending),'noisy_queries':len(queries),'provided_clean_used':False}),flush=True)
 if a.plan_only:return
 start=time.time();bridge();torch.set_num_threads(4)
 from models.predictor.tfgridnet import TFGridNet
 install_exact_istft_length(TFGridNet);strict_constructor(TFGridNet);model=TFGridNet.from_pretrained(weight).to('xpu').eval().requires_grad_(False)
 with torch.inference_mode():
  for offset in range(0,len(pending),4):
   group=pending[offset:offset+4];waves=[sf.read(data/'train/noisy'/n,dtype='float32') for n in group];assert all(sr==16000 and x.shape==(48000,) for x,sr in waves)
   with torch.autocast('xpu',dtype=torch.bfloat16):pred=model(torch.from_numpy(np.stack([x for x,sr in waves])).to('xpu'),sr=16000)
   for name,y in zip(group,pred.float().cpu().numpy()):
    assert y.shape==(48000,) and np.isfinite(y).all();sf.write(voices/name,y,16000,subtype='FLOAT');records[name]={'source_noisy_sha256':sha(data/'train/noisy'/name),'voice_sha256':sha(voices/name),'checkpoint_sha256':checkpoint,'provided_clean_used':False,'native_model_level':True}
   (root/'sources.json').write_text(json.dumps(records,indent=2))
   if (offset+len(group))%16==0 or offset+len(group)==len(pending):print(json.dumps({'scope':a.scope,'done':offset+len(group),'pending':len(pending),'seconds':time.time()-start}),flush=True)
 assert all(n in records and (voices/n).exists() for n in names)
 (root/(a.scope+'_complete.json')).write_text(json.dumps({'complete':True,'provided_clean_used':False,'validation_audio_used_in_learning':False,'train_noisy_input_files':names,'query_selection':'Existing Noisy-only correlation shortlist, no score labels','query_noisy_cache_keys':queries,'checkpoint_sha256':checkpoint,'native_model_level':True,'new_speech_generated':False,'seconds':time.time()-start},indent=2))
if __name__=='__main__':
 from xpu_lease import exclusive_xpu
 with exclusive_xpu():main()
