import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
"""Frozen external reference-free quality gating. Never reads Clean/evaluations.
Pool/thresholds are globally fixed; only processed input audio reaches SQUIM.
SQUIM estimates are not actual reference PESQ. Independent evaluation follows.
"""
from pathlib import Path
import sys
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import json,hashlib,time
import numpy as np
import soundfile as sf
import torch,torchaudio

POOL=['pcs_25_dpdf_mix10','tta_triple_mp50_p2','semamba_vd_fused','mp','moss','zip','dpdf8']
def main():
 torch.set_num_threads(4);torch.manual_seed(0)
 metas=[json.loads((R/'runs'/p/'inference_complete.json').read_text()) for p in POOL]
 names=sorted(metas[0]['input_files']);assert len(names)==164
 for m in metas:assert m['complete'] and m['provided_clean_used_in_inference'] is False and set(m['input_files'])==set(names)
 weights=R/'external/checkpoints/SQUIM/squim_objective_dns2020.pth';model=torchaudio.models.squim_objective_base();model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True),strict=True);model.to('xpu').eval()
 cache_path=R/'noisy_only_cache/squim_experts.json';cache_path.parent.mkdir(exist_ok=True)
 designs=['hard','anchor50','soft_anchor25'];folders=[R/'runs'/('blind_'+mode) for mode in designs]
 for folder in folders:folder.mkdir(exist_ok=True);assert not (folder/'inference_complete.json').exists()
 decisions={d:[] for d in designs};counts={d:{p:0 for p in POOL} for d in designs};cache={};started=time.time()
 with torch.inference_mode():
  for i,name in enumerate(names):
   waves=[]
   for parent in POOL:
    x,sr=sf.read(R/'runs'/parent/name,dtype='float32');assert sr==16000 and x.ndim==1;waves.append(x)
   # Batched expert scoring; no reference waveform, filename features or real scores.
   tensor=torch.from_numpy(np.stack(waves)).to('xpu');pred=model(tensor)
   values=np.stack([v.cpu().numpy() for v in pred],axis=1)
   assert values.shape==(len(POOL),3) and np.isfinite(values).all();cache[name]=values.tolist()
   valid=(values[:,0]>=values[0,0]-.02)&(values[:,2]>=values[0,2]-2.);valid[0]=True
   score=np.where(valid,values[:,1],-100.);best=int(np.argmax(score))
   if score[best]<score[0]+.1:best=0
   probs=np.exp((score-score.max())/.2);probs/=probs.sum();probs*=.75;probs[0]+=.25
   hard=np.zeros(len(POOL));hard[best]=1
   anchor=hard*.5;anchor[0]+=.5
   for mode,folder,w in zip(designs,folders,[hard,anchor,probs]):
    y=sum(weight*x for weight,x in zip(w,waves));assert y.shape==waves[0].shape and np.isfinite(y).all();sf.write(folder/name,np.clip(y,-1,1-1/32768),sr,subtype='PCM_16')
    counts[mode][POOL[best]]+=1;decisions[mode].append({'file':name,'weights':[float(t) for t in w],'quality_estimates_NOT_reference_scores':values.tolist()})
   if i==0 or (i+1)%20==0:print(json.dumps({'done':i+1,'seconds':time.time()-started}),flush=True)
 cache_path.write_text(json.dumps({'pool':POOL,'source':'Frozen external SQUIM_OBJECTIVE DNS2020','provided_clean_used':False,'estimates_NOT_reference_scores':cache},indent=2))
 for mode,folder in zip(designs,folders):
  (folder/'blind_decisions.json').write_text(json.dumps({'pool':POOL,'per_file':decisions[mode],'hard_choice_counts':counts[mode]},indent=2))
  marker={'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':POOL,'mode':mode,'selection':'Frozen external SQUIM, processed waveform only','reference_based_per_file_selection':False,'estimated_stoi_drop_limit':.02,'estimated_si_sdr_drop_limit':2.,'estimated_pesq_advantage_threshold':.1,'quality_model_sha256':hashlib.sha256(weights.read_bytes()).hexdigest()}
  (folder/'inference_complete.json').write_text(json.dumps(marker,indent=2));print(json.dumps({'candidate':folder.name,'counts':counts[mode]}),flush=True)
if __name__=='__main__':main()
