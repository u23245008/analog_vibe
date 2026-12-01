"""Three stress-balanced listening cases, Noisy and estimates only; no Clean audio."""
import sys
from pathlib import Path
import sys,argparse,json,hashlib
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import numpy as np,soundfile as sf
p=argparse.ArgumentParser();p.add_argument('--candidate',required=True);p.add_argument('--base',default='r11_joint_r11');p.add_argument('--tag',required=True);a=p.parse_args();assert all(Path(n).name==n for n in [a.candidate,a.base,a.tag]);folders={n:R/'runs'/n for n in [a.base,a.candidate]};scores={n:{r['file']:r for r in json.loads((folder/'per_file_scores.json').read_text())} for n,folder in folders.items()};changed=[n for n in scores[a.candidate] if hashlib.sha256((folders[a.base]/n).read_bytes()).digest()!=hashlib.sha256((folders[a.candidate]/n).read_bytes()).digest()];assert len(changed)>=3;delta=lambda n:scores[a.candidate][n]['pesq_wb']-scores[a.base][n]['pesq_wb'];chosen=[max(changed,key=delta)];chosen.append(min([n for n in scores[a.candidate] if n not in chosen],key=lambda n:scores[a.candidate][n]['pesq_wb']));chosen.append(min([n for n in scores[a.candidate] if n not in chosen],key=delta));data=Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root'])/'validation/noisy';out=R/a.tag;out.mkdir(exist_ok=True)
for label,folder in [('Noisy',data),('A_baseline',folders[a.base]),('B_candidate',folders[a.candidate])]:
 pieces=[]
 for i,name in enumerate(chosen):
  x,sr=sf.read(folder/name,dtype='float32');assert sr==16000 and x.shape==(48000,);sf.write(out/f'{i+1}_{label}.wav',x,sr,subtype='PCM_16');pieces.append(x)
 sf.write(out/f'combined_{label}.wav',np.concatenate([pieces[0],np.zeros(6400,dtype='float32'),pieces[1],np.zeros(6400,dtype='float32'),pieces[2]]),16000,subtype='PCM_16')
(out/'selection.json').write_text(json.dumps({'candidate':a.candidate,'baseline':a.base,'provided_clean_audio_used':False,'normalization_applied_for_listening':False,'rules':['Largest improvement among changed files','Lowest candidate PESQ among all validation files, including unchanged difficult inputs','Largest regression among remaining changed files'],'files':chosen,'scores':[{n:scores[n][f] for n in scores} for f in chosen]},indent=2));print(json.dumps({'out':str(out),'files':chosen}))
