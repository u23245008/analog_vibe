"""Prepare a Train-Noisy-only split with withheld noise-texture clusters.
No provided Clean, Validation audio or reference metrics are opened.
"""
import sys
from pathlib import Path
import sys,json,hashlib
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import numpy as np,soundfile as sf
from scipy.signal import stft
from scipy.cluster.vq import kmeans2

def main():
 root=R/'noisy_adaptation_r10';root.mkdir(exist_ok=True);assert not (root/'split.json').exists()
 bank=R/'noisy_only_cache/train_noise_bank_r9';bm=json.loads((bank/'complete.json').read_text());teacher=R/'noisy_adaptation_r7';tm=json.loads((teacher/'teacher_manifest.json').read_text());assert bm['complete'] and tm['complete'] and not bm['provided_clean_used'] and not tm['provided_clean_used'] and not tm['validation_audio_used']
 names=sorted(bm['input_files']);assert len(names)==1296;features=[];edges=np.geomspace(60,8000,25)
 for name in names:
  x,sr=sf.read(bank/'residuals'/name,dtype='float32');assert sr==16000 and x.shape==(48000,);f,_,S=stft(x,nperseg=512,noverlap=256);p=abs(S)**2;mean=p.mean(axis=1);bands=np.array([mean[(f>=lo)&(f<hi)].mean() if ((f>=lo)&(f<hi)).any() else 0 for lo,hi in zip(edges[:-1],edges[1:])]);bands=np.log(bands+1e-12);bands-=bands.mean();flat=np.exp(np.log(p+1e-12).mean(axis=0))/(p.mean(axis=0)+1e-12);energy=np.sqrt(np.mean(x.reshape(150,320)**2,axis=1)+1e-12);features.append(np.r_[bands,flat.mean(),flat.std(),energy.std()/(energy.mean()+1e-12)])
 features=np.array(features);mean=features.mean(axis=0);std=features.std(axis=0).clip(.05);z=(features-mean)/std;centres,labels=kmeans2(z,12,minit='++',seed=211,iter=40);counts=np.bincount(labels,minlength=12);eligible=[k for k in range(12) if 25<=counts[k]<=len(names)*.22];rng=np.random.default_rng(211);held_clusters=sorted(map(int,rng.choice(eligible,2,replace=False)));cluster=dict(zip(names,map(int,labels)))
 teacher_names=tm['input_files'];speakers=sorted({n.split('_')[0] for n in teacher_names});held_speakers=sorted(rng.choice(speakers,2,replace=False).tolist());speech_train=[n for n in teacher_names if cluster[n] not in held_clusters and n.split('_')[0] not in held_speakers];speech_proxy=[n for n in teacher_names if n not in speech_train];speech_proxy=sorted(speech_proxy,key=lambda n:hashlib.sha256(('r10proxy'+n).encode()).hexdigest())[:24]
 noise_train=[n for n in names if cluster[n] not in held_clusters and n.split('_')[0] not in held_speakers];noise_unseen=[n for n in names if cluster[n] in held_clusters];assert len(speech_train)>=80 and len(speech_proxy)>=16 and len(noise_train)>=500 and len(noise_unseen)>=50;assert not set(speech_train)&set(speech_proxy) and not set(noise_train)&set(noise_unseen)
 j={'complete':True,'provided_clean_used':False,'validation_audio_used':False,'new_speech_generated':False,'audio_sources':'Existing Train Noisy and frozen public-model estimates only','seed':211,'teacher_root':'noisy_adaptation_r7','teacher_dir':tm['pseudo_sources_dir'],'teacher_manifest_sha256':hashlib.sha256((teacher/'teacher_manifest.json').read_bytes()).hexdigest(),'noise_bank_root':'noisy_only_cache/train_noise_bank_r9','noise_bank_manifest_sha256':hashlib.sha256((bank/'complete.json').read_bytes()).hexdigest(),'speech_train':speech_train,'speech_proxy':speech_proxy,'noise_train':noise_train,'noise_unseen_proxy':noise_unseen,'withheld_noise_clusters':held_clusters,'withheld_speakers':held_speakers,'cluster_counts':counts.tolist(),'cluster_by_file':cluster,'split_limitation':'Withheld estimated-noise texture clusters; original noise-source identities are unknown, so this does not prove source-disjoint or hidden-test generalization'}
 (root/'split.json').write_text(json.dumps(j,indent=2));np.savez_compressed(root/'noise_features.npz',features=features,centres=centres,labels=labels,mean=mean,std=std);print(json.dumps({k:j[k] for k in ['withheld_noise_clusters','withheld_speakers','cluster_counts']}));print(json.dumps({k:len(j[k]) for k in ['speech_train','speech_proxy','noise_train','noise_unseen_proxy']}))
if __name__=='__main__':main()
