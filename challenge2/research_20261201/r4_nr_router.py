"""Frozen external reference-free quality routing; no supplied Clean/scores.
SQUIM estimates are not true PESQ. Actual scoring is a later isolated process.
No provided-Clean labels train or fit the quality model or per-file choices.
"""
import sys
from pathlib import Path
import sys
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import json,time,hashlib
import numpy as np,soundfile as sf,torch,torchaudio

POOL=['pcs_10_r4_loco_decoupled_a25_p50','pcs_13_r4_tta_decoupled_a35_p50','r4_phase_loco_a0_p50','r4_multiref_r50_s25','r4_reuse_decoupled_a10_p25','r4_reuse_aligned_level']

def main():
    torch.set_num_threads(4);torch.manual_seed(0)
    meta=[json.loads((R/'runs'/n/'inference_complete.json').read_text()) for n in POOL];names=sorted(meta[0]['input_files'])
    assert len(names)==164 and all(m['complete'] and m['provided_clean_used_in_inference'] is False and set(m['input_files'])==set(names) for m in meta)
    weight=R/'external/checkpoints/SQUIM/squim_objective_dns2020.pth';model=torchaudio.models.squim_objective_base();model.load_state_dict(torch.load(weight,map_location='cpu',weights_only=True),strict=True);model.to('xpu').eval()
    modes=['hard15','anchor50','soft50'];decisions={m:[] for m in modes}
    for m in modes:
        out=R/'runs'/('r4_nr_'+m);out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
    started=time.time()
    with torch.inference_mode():
        for i,name in enumerate(names):
            waves=[sf.read(R/'runs'/n/name,dtype='float32') for n in POOL];b,sr=waves[0];assert sr==16000 and all(s==sr and y.shape==b.shape for y,s in waves)
            predictions=model(torch.from_numpy(np.stack([y for y,_ in waves])).to('xpu'))
            values=np.stack([v.cpu().numpy() for v in predictions],axis=1);assert values.shape==(len(POOL),3) and np.isfinite(values).all()
            valid=(values[:,0]>=values[0,0]-.01)&(values[:,2]>=values[0,2]-1.);valid[0]=True
            scores=np.where(valid,values[:,1],-100.);best=int(np.argmax(scores));advantage=float(scores[best]-scores[0]);recipes={}
            for mode in modes:
                weights=np.zeros(len(POOL));weights[0]=1.
                if mode=='hard15' and advantage>=.15:weights[:]=0;weights[best]=1.
                elif mode=='anchor50' and advantage>=.05:weights[0]=.5;weights[best]+=.5
                elif mode=='soft50':
                    allowed=valid&(values[:,1]>=values[0,1]+.05);allowed[0]=True
                    logits=np.where(allowed,values[:,1]/.2,-1000.);probs=np.exp(logits-logits.max());probs/=probs.sum();weights=probs*.5;weights[0]+=.5
                y=sum(w*x for w,(x,_) in zip(weights,waves));y*=np.sqrt((np.mean(b.astype(np.float64)**2)+1e-20)/(np.mean(y.astype(np.float64)**2)+1e-20));y*=min(1.,.999/max(float(np.max(np.abs(y))),1e-12))
                assert y.shape==b.shape and np.isfinite(y).all();sf.write(R/'runs'/('r4_nr_'+mode)/name,y,sr,subtype='PCM_16')
                decisions[mode].append({'file':name,'weights':weights.tolist(),'frozen_NR_estimates_NOT_actual_reference_scores':values.tolist()})
            if i==0 or (i+1)%20==0 or i+1==len(names):print(json.dumps({'done':i+1,'seconds':round(time.time()-started,2)}),flush=True)
    for mode in modes:
        out=R/'runs'/('r4_nr_'+mode);(out/'Noisy_only_decisions.json').write_text(json.dumps(decisions[mode],indent=2))
        (out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':POOL,'method':'Frozen public SQUIM objective quality router','mode':mode,'estimated_STOI_drop_limit':.01,'estimated_SI_SDR_drop_limit':1.,'reference_based_per_file_selection':False,'provided_clean_critic_training':False,'quality_model_sha256':hashlib.sha256(weight.read_bytes()).hexdigest(),'Noisy_derived_baseline_rms_preserved':True},indent=2));print(out.name,flush=True)

if __name__=='__main__':main()
