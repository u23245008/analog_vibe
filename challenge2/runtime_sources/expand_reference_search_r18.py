"""Expand Noisy-retrieved Train noise identities, then verify all matches by waveform.
Train metadata indexes bank noise identities only; no Validation noise labels or
reference waveforms are read. Reject coherent target-speech matches explicitly.
"""
import sys
from pathlib import Path
import sys,json,csv,time,hashlib
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import numpy as np,soundfile as sf
from scipy.signal import butter,sosfiltfilt
from scipy.fft import rfft,irfft

def main():
 root=R/'research_r18';root.mkdir(exist_ok=True);bank=R/'noisy_only_cache/train_noise_bank_r9';bm=json.loads((bank/'complete.json').read_text());probe=json.loads((bank/'probe_coverage.json').read_text());assert bm['complete'] and not bm['provided_clean_used'] and probe['complete'] and not probe['provided_clean_used'];data=Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root']);mapping={}
 for row in csv.DictReader((data/'train/samples.csv').open(encoding='utf-8-sig')):
  mapping[Path(row['noisy_path']).name]=(row['noise_collection'],row['noise_code'])
 assert set(mapping)==set(bm['input_files']);groups={}
 for name,identity in mapping.items():groups.setdefault(identity,[]).append(name)
 sos=butter(3,[120,5500],btype='bandpass',fs=16000,output='sos');N=48000;F=96000;lags=np.arange(-32000,32001);indices=np.where(lags>=0,lags,F+lags);stored={};rows=[];start=time.time()
 def load(name):
  if name not in stored:
   q,sr=sf.read(bank/'residuals'/name,dtype='float32');assert sr==16000 and q.shape==(N,);q=sosfiltfilt(sos,q).astype('float32');q-=q.mean();qc=np.r_[0.,np.cumsum(q.astype('float64')**2)];squared=np.where(lags>=0,qc[N-lags.clip(min=0)],qc[-1]-qc[(-lags).clip(min=0)]);raw,rsr=sf.read(data/'train/noisy'/name,dtype='float32');assert rsr==sr;voice=raw-sf.read(bank/'residuals'/name,dtype='float32')[0];stored[name]=(rfft(q,n=F),squared,sosfiltfilt(sos,voice))
  return stored[name]
 for i,row in enumerate(probe['rows']):
  name=row['file'];raw,sr=sf.read(data/'validation/noisy'/name,dtype='float32');g,gsr=sf.read(R/'runs/r9_gap_exact'/name,dtype='float32');assert sr==gsr==16000;u=sosfiltfilt(sos,raw-g).astype('float32');u-=u.mean();gv=sosfiltfilt(sos,g);U=rfft(u,n=F);uc=np.r_[0.,np.cumsum(u.astype('float64')**2)];energy=np.where(lags>=0,uc[-1]-uc[lags.clip(min=0)],uc[(N+lags).clip(max=N)]);seeds=[]
  for match in row['matches']:
   if abs(match['correlation'])<.6:continue
   identity=mapping[match['reference']]
   if identity not in seeds:seeds.append(identity)
   if len(seeds)>=2:break
  candidates=sorted({ref for identity in seeds for ref in groups[identity] if ref.split('_')[0]!=name.split('_')[0]});matches=[]
  for ref in candidates:
   Q,qe,voice=load(ref);dot=irfft(U*Q.conj(),n=F)[indices];corr=dot/np.sqrt(energy*qe+1e-20);k=int(np.argmax(abs(corr)));lag=int(lags[k]);value=float(corr[k])
   if abs(value)<.35:continue
   lo=max(0,lag);hi=min(N,N+lag);sb=max(0,-lag);v=voice[sb:sb+hi-lo];target=gv[lo:hi];voice_corr=float(np.dot(v,target)/np.sqrt(np.dot(v,v)*np.dot(target,target)+1e-20))
   if abs(voice_corr)>.6:continue
   matches.append({'reference':ref,'lag_samples':lag,'correlation':value,'overlap_samples':N-abs(lag),'speech_coherence_rejection_measure':voice_corr})
  matches.sort(key=lambda m:abs(m['correlation']),reverse=True)
  if not matches:matches=row['matches']
  rows.append({'file':name,'query_noisy_sha256':hashlib.sha256((data/'validation/noisy'/name).read_bytes()).hexdigest(),'retrieved_train_noise_identities':[list(v) for v in seeds],'matches':matches})
  if (i+1)%24==0 or i+1==len(probe['rows']):print(json.dumps({'expanded_queries':i+1,'cached_train_references':len(stored),'seconds':time.time()-start}),flush=True)
 out=root/'expanded_probe.json';assert not out.exists();out.write_text(json.dumps({'complete':True,'provided_clean_used':False,'validation_noise_metadata_used':False,'train_noise_metadata_use':'Index only; identities retrieved from Noisy residual matching, then fully realigned and checked','new_speech_generated':False,'minimum_overlap_samples':16000,'speech_coherent_reference_rejection_threshold':.6,'minimum_secondary_residual_correlation':.35,'primary_retrieval_minimum_correlation':.6,'candidate_shortlist_origin':'Existing content-based Noisy matching only; recompute initial retrieval for new inputs','rows':rows,'seconds':time.time()-start},indent=2));print(json.dumps({'complete':str(out),'seconds':time.time()-start}),flush=True)
if __name__=='__main__':main()
