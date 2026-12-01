"""Exact Noisy/A/B copies for listening. Never reads provided Clean audio."""
import sys
from pathlib import Path
import json,shutil,hashlib,sys
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import numpy as np,soundfile as sf
def main():
 a='r5_post_tilt_25_-300';b='r5_final_merge_envelope100'
 old={x['file']:x for x in json.loads((R/'runs'/a/'per_file_scores.json').read_text())}
 rows=json.loads((R/'runs'/b/'per_file_scores.json').read_text());assert len(rows)==164
 first=min(rows,key=lambda x:x['pesq_wb'])
 second=min([x for x in rows if x['file']!=first['file']],key=lambda x:x['pesq_wb']-old[x['file']]['pesq_wb'])
 median=float(np.median([x['pesq_wb'] for x in rows]))
 third=min([x for x in rows if x['file'].split('_utt')[0]!=first['file'].split('_utt')[0] and x['file']!=second['file']],key=lambda x:abs(x['pesq_wb']-median))
 data=Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root'])/'validation/noisy'
 out=R/'listening_20261128e_3pairs';out.mkdir(exist_ok=True)
 selections=[]
 for i,(row,rule) in enumerate(zip([first,second,third],['lowest new-candidate PESQ','largest PESQ decline vs preferred','closest to median new-candidate PESQ, different speaker']),1):
  name=row['file'];copies={}
  for label,folder in [('noisy',data),('preferred',R/'runs'/a),('candidate',R/'runs'/b)]:
   if label!='noisy':
    m=json.loads((folder/'inference_complete.json').read_text());assert m['complete'] and m['provided_clean_used_in_inference'] is False
   src=folder/name;dest=out/f'{i}_{label}.wav';shutil.copy2(src,dest)
   digest=hashlib.sha256(src.read_bytes()).hexdigest();assert digest==hashlib.sha256(dest.read_bytes()).hexdigest()
   info=sf.info(dest);assert (info.frames,info.samplerate,info.channels)==(48000,16000,1)
   copies[label]={'path':str(dest),'sha256':digest}
  selections.append({'clip':i,'source_file':name,'selection_rule':rule,'preferred_metrics':old[name],'candidate_metrics':row,'copies':copies})
 manifest={'preferred_candidate':a,'new_candidate':b,'provided_clean_audio_accessed':False,'audio_modified':False,'gain_normalization':False,'files':9,'selection':selections}
 (out/'selection.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
 print(json.dumps({'out':str(out),'selections':[{k:s[k] for k in ['clip','source_file','selection_rule']} for s in selections],'verified_exact_audio_copies':9}))
if __name__=='__main__':main()
