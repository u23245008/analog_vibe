"""Prepare stressful listening examples from Noisy/output only, never references."""
import sys
from pathlib import Path
import json,sys,shutil,argparse
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import numpy as np,soundfile as sf
def main():
 p=argparse.ArgumentParser();p.add_argument('--candidate',default='r5_post_tilt_25_-300');p.add_argument('--base',default='r4_review_context_delta_envelope100');p.add_argument('--tag',default='listening_20261128e');a=p.parse_args()
 base=a.base;d=Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root'])/'validation/noisy'
 b={x['file']:x for x in json.loads((R/'runs'/base/'per_file_scores.json').read_text())};rows=json.loads((R/'runs'/a.candidate/'per_file_scores.json').read_text())
 low=min(rows,key=lambda x:x['pesq_wb']);worst=min([x for x in rows if x['file']!=low['file']],key=lambda x:x['pesq_wb']-b[x['file']]['pesq_wb']);names=[low['file'],worst['file']]
 out=R/a.tag;out.mkdir(exist_ok=True)
 for label,folder in [('noisy',d),('A_baseline',R/'runs'/base),('B_candidate',R/'runs'/a.candidate)]:
  pieces=[]
  for i,n in enumerate(names):
   x,sr=sf.read(folder/n,dtype='float32');assert sr==16000 and x.ndim==1
   sf.write(out/f'{i+1}_{label}.wav',x,sr,subtype='PCM_16');pieces.append(x)
  sf.write(out/f'combined_{label}.wav',np.concatenate([pieces[0],np.zeros(6400,dtype='float32'),pieces[1]]),16000,subtype='PCM_16')
 (out/'selection.json').write_text(json.dumps({'baseline':base,'candidate':a.candidate,'rules':['lowest candidate PESQ','largest PESQ regression excluding first file'],'files':names,'provided_clean_audio_used':False,'no_gain_or_loudness_normalization':True,'combined_gap_seconds':.4,'candidate_rows':[low,worst]},indent=2))
 print(json.dumps({'out':str(out),'files':names}))
if __name__=='__main__':main()
