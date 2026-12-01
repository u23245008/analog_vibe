"""Train-Noisy-only shared-noise pseudo targets; no supplied Clean or Validation audio.
Targets preserve the query's original waveform where independent recordings
provide a confident common background estimate; elsewhere use the existing teacher.
These are uncertain pseudo targets, never claimed to be ground-truth Clean.
"""
import sys
from common_blue_r17 import R,estimate,enc,dec
from pathlib import Path
import json,time,hashlib
import numpy as np,soundfile as sf
from scipy.signal import butter,sosfiltfilt
from scipy.fft import rfft,irfft

def main():
 root=R/'noisy_adaptation_r19';root.mkdir(exist_ok=True);assert not (root/'teacher_manifest.json').exists();split=json.loads((R/'noisy_adaptation_r11/split.json').read_text());assert split['complete'] and not split['provided_clean_used'] and not split['validation_audio_used'];data=Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root'])/'train/noisy';assert data.name=='noisy' and data.parent.name=='train';bank=R/'noisy_only_cache/train_noise_bank_r9';bm=json.loads((bank/'complete.json').read_text());assert bm['complete'] and not bm['provided_clean_used'];tm=json.loads((R/split['teacher_root']/'teacher_manifest.json').read_text());assert tm['complete'] and not tm['provided_clean_used'] and not tm['validation_audio_used'];old=R/split['teacher_root']/split['teacher_dir'];targets=root/'targets';targets.mkdir(exist_ok=True);names=split['speech_train']+split['speech_proxy'];train=set(split['speech_train']);mapping=split['noise_identity_by_file'];groups={}
 for name in bm['input_files']:groups.setdefault(mapping[name],[]).append(name)
 sos=butter(3,[120,5500],btype='bandpass',fs=16000,output='sos');raw_sos=butter(3,[70,7500],btype='bandpass',fs=16000,output='sos');N=48000;F=96000;lags=np.arange(-32000,32001);indices=np.where(lags>=0,lags,F+lags);stored={};rows=[];start=time.time()
 def load(ref):
  if ref not in stored:
   raw,sr=sf.read(data/ref,dtype='float64');residual,rsr=sf.read(bank/'residuals'/ref,dtype='float64');assert sr==rsr==16000 and raw.shape==residual.shape==(N,);voice=raw-residual;q=sosfiltfilt(sos,residual).astype('float32');q-=q.mean();qc=np.r_[0.,np.cumsum(q.astype('float64')**2)];power=np.where(lags>=0,qc[N-lags.clip(min=0)],qc[-1]-qc[(-lags).clip(min=0)]);stored[ref]=(rfft(q,n=F),power,sosfiltfilt(raw_sos,raw),sosfiltfilt(raw_sos,voice))
  return stored[ref]
 for i,name in enumerate(names):
  source=data/name;assert source.resolve().is_relative_to(data.resolve());x,sr=sf.read(source,dtype='float64');assert sr==16000 and x.shape==(N,)
  with np.load(old/(Path(name).stem+'.npz')) as z:g=z['raw_consensus'].astype('float64');anchor=z['pseudo_speech'].astype('float64')
  u=sosfiltfilt(sos,x-g).astype('float32');u-=u.mean();U=rfft(u,n=F);uc=np.r_[0.,np.cumsum(u.astype('float64')**2)];power=np.where(lags>=0,uc[-1]-uc[lags.clip(min=0)],uc[(N+lags).clip(max=N)]);matches=[];permitted=set(split['noise_train']) if name in train else set(bm['input_files'])
  for ref in groups[mapping[name]]:
   if ref not in permitted or ref.split('_')[0]==name.split('_')[0]:continue
   Q,qp,raw,voice=load(ref);dot=irfft(U*Q.conj(),n=F)[indices];corr=dot/np.sqrt(power*qp+1e-20);k=int(np.argmax(abs(corr)))
   if abs(corr[k])>=.35:matches.append((float(abs(corr[k])),ref,int(lags[k])))
  matches.sort(reverse=True);refs=[];used=[];speakers=set()
  for quality,ref,lag in matches:
   speaker=ref.split('_')[0]
   if speaker in speakers:continue
   _,_,raw,voice=load(ref);refs.append((raw,voice,lag,quality));used.append(ref);speakers.add(speaker)
   if len(refs)>=32:break
  result=estimate(sosfiltfilt(raw_sos,x),sosfiltfilt(raw_sos,g),refs) if refs and matches[0][0]>=.6 else None
  if result is None:target=anchor.copy();strength=0.
  else:
   X=enc(x);A=enc(anchor);weight=result['confidence']**2;target=dec(weight*(X-result['raw_template'])+(1-weight)*A);strength=float(weight.mean())
  assert target.shape==x.shape and np.isfinite(target).all();dest=targets/(Path(name).stem+'.npz');np.savez_compressed(dest,pseudo_speech=target.astype('float32'),original_noisy=x.astype('float32'),anchor_speech=anchor.astype('float32'))
  rows.append({'file':name,'split':'learning' if name in train else 'proxy_only','source_noisy_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'target_archive_sha256':hashlib.sha256(dest.read_bytes()).hexdigest(),'reference_files':used,'mean_new_target_weight':strength,'pseudo_target_is_not_ground_truth':True})
  if (i+1)%24==0 or i+1==len(names):print(json.dumps({'train_noisy_targets':i+1,'total':len(names),'seconds':time.time()-start}),flush=True)
 m={'complete':True,'provided_clean_used':False,'validation_audio_used':False,'reference_metric_labels_used':False,'new_speech_generated':False,'speech_train':split['speech_train'],'speech_proxy':split['speech_proxy'],'target_root':'targets','target_type':'Uncertain own estimates from independent Train Noisy common-noise cancellation plus prior Noisy teacher; not dataset Clean','matched_target_count':sum(r['mean_new_target_weight']>0 for r in rows),'train_references_restricted_to_nonheld_categories_and_speakers':True,'proxy_references_never_in_learning_loss':True,'withheld_noise_categories':split['withheld_noise_categories'],'withheld_speakers':split['withheld_speakers'],'source_split_sha256':hashlib.sha256((R/'noisy_adaptation_r11/split.json').read_bytes()).hexdigest(),'rows':rows,'seconds':time.time()-start};(root/'teacher_manifest.json').write_text(json.dumps(m,indent=2));print(json.dumps({'teacher_complete':True,'matched_targets':m['matched_target_count'],'seconds':time.time()-start}),flush=True)
if __name__=='__main__':main()
