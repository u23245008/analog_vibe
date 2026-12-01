"""Diagnostic groups from Validation Noisy only; never consumed by training.
Class centres are frozen Train-Noisy residual texture clusters. These labels
are approximate texture groups, not verified original noise-source identities.
"""
import sys
from pathlib import Path
import sys,json
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import numpy as np,soundfile as sf
from scipy.signal import stft

def main():
 root=R/'noisy_adaptation_r10';split=json.loads((root/'split.json').read_text());assert split['complete'] and not split['provided_clean_used'];model=R/'runs/dpdf8';dm=json.loads((model/'inference_complete.json').read_text());bank=json.loads((R/split['noise_bank_root']/'complete.json').read_text());assert dm['complete'] and not dm['provided_clean_used_in_inference'] and dm['external_source']['sha256']==bank['dpdf_checkpoint_sha256']
 with np.load(root/'noise_features.npz') as z:centres=z['centres'];mean=z['mean'];std=z['std']
 data=Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root'])/'validation/noisy';edges=np.geomspace(60,8000,25);rows=[]
 for n in sorted(dm['input_files']):
  x,sr=sf.read(data/n,dtype='float32');e,esr=sf.read(model/n,dtype='float32');assert sr==esr==16000 and x.shape==e.shape==(48000,);v=x-e;f,_,S=stft(v,nperseg=512,noverlap=256);p=abs(S)**2;ps=p.mean(axis=1);bands=np.array([ps[(f>=lo)&(f<hi)].mean() if ((f>=lo)&(f<hi)).any() else 0 for lo,hi in zip(edges[:-1],edges[1:])]);bands=np.log(bands+1e-12);bands-=bands.mean();flat=np.exp(np.log(p+1e-12).mean(axis=0))/(p.mean(axis=0)+1e-12);energy=np.sqrt(np.mean(v.reshape(150,320)**2,axis=1)+1e-12);features=np.r_[bands,flat.mean(),flat.std(),energy.std()/(energy.mean()+1e-12)];dist=np.sum((((features-mean)/std)[None]-centres)**2,axis=1);cluster=int(np.argmin(dist));rows.append({'file':n,'estimated_noise_cluster':cluster,'withheld_texture_group':cluster in split['withheld_noise_clusters'],'feature_distance':float(dist[cluster])})
 j={'complete':True,'provided_clean_used':False,'used_for_training_or_checkpoint_selection':False,'purpose':'After-output numerical result grouping only','limitations':'Estimated texture clusters; not proof of unseen original noise sources or hidden-test performance','files':164,'withheld_texture_files':sum(r['withheld_texture_group'] for r in rows),'rows':rows};assert len(rows)==164;(root/'validation_noise_groups.json').write_text(json.dumps(j,indent=2));print(json.dumps({k:v for k,v in j.items() if k!='rows'}))
if __name__=='__main__':main()
