"""Coarse-to-fine matching of Train-Noisy-only residuals; no true metrics."""
import sys
from pathlib import Path
import sys,json,time,argparse
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import numpy as np,soundfile as sf
from scipy.signal import butter,sosfiltfilt,resample_poly
from scipy.fft import rfft,irfft

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--coverage',action='store_true');parser.add_argument('--output-name',default='probe.json');args=parser.parse_args();assert Path(args.output_name).name==args.output_name
 root=R/'noisy_only_cache/train_noise_bank_r9';m=json.loads((root/'complete.json').read_text());assert m['complete'] and not m['provided_clean_used'] and not m['validation_audio_used_for_bank_construction']
 source=R/'runs/r9_gap_exact';m2=json.loads((source/'inference_complete.json').read_text());assert m2['complete'] and not m2['provided_clean_used_in_inference'];names=sorted(m['input_files']);targets=sorted(m2['input_files']);assert len(names)==1296 and len(targets)==164
 data=Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root'])/'validation/noisy';sos=butter(3,[120,5500],btype='bandpass',fs=16000,output='sos');start=time.time()
 bank=np.stack([sosfiltfilt(sos,sf.read(root/'residuals'/n,dtype='float32')[0]).astype('float32') for n in names]);bank-=bank.mean(axis=1,keepdims=True);coarse=resample_poly(bank,1,4,axis=1).astype('float32');coarse-=coarse.mean(axis=1,keepdims=True)
 N=12000;F=24000;lags=np.arange(-8000,8001);idx=np.where(lags>=0,lags,F+lags);bf=rfft(coarse,n=F,axis=1,workers=2);cum=np.c_[np.zeros(len(bank)),np.cumsum(coarse.astype('float64')**2,axis=1)];rows=[]
 old=json.loads((R/'noisy_only_cache/train_noise_bank_r8/probe.json').read_text());assert old['complete'] and not old['provided_clean_used'];previous={v['file']:v['matches'] for v in old['rows']};name_index={n:i for i,n in enumerate(names)}
 for i,n in enumerate(targets):
  x,sr=sf.read(data/n,dtype='float32');e,esr=sf.read(source/n,dtype='float32');assert sr==esr==16000 and x.shape==e.shape==(48000,);u=sosfiltfilt(sos,x-e).astype('float32');u-=u.mean();z=resample_poly(u,1,4).astype('float32');z-=z.mean();tc=np.r_[0.,np.cumsum(z.astype('float64')**2)];te=np.where(lags>=0,tc[-1]-tc[lags.clip(min=0)],tc[(N+lags).clip(max=N)]);tf=rfft(z,n=F);best=[]
  for begin in range(0,len(bank),32):
   end=min(begin+32,len(bank));c=cum[begin:end];energy=np.where(lags[None]>=0,np.take(c,N-lags.clip(min=0),axis=1),c[:,-1:]-np.take(c,(-lags).clip(min=0),axis=1));corr=irfft(tf[None]*bf[begin:end].conj(),n=F,axis=1,workers=2)[:,idx]/np.sqrt(energy*te[None]+1e-20);ks=np.argmax(abs(corr),axis=1)
   for j,k in enumerate(ks):
    if names[begin+j].split('_')[0]==n.split('_')[0]:continue
    best.append((float(abs(corr[j,k])),begin+j,int(lags[k])*4))
  best.sort(reverse=True);candidates=best[:8]
  if args.coverage:candidates+=([v for v in best if v[2]>=0][:8]+[v for v in best if v[2]<0][:8])
  # Prior full-band matches were computed from these same Noisy inputs only.
  # Retain them so low-band coarse matching cannot miss a high-band-only noise.
  # For unseen deployment inputs this cache must be freshly recomputed.
  for match in previous[n]:
   if match['reference'].split('_')[0]!=n.split('_')[0]:candidates.append((abs(match['correlation']),name_index[match['reference']],match['lag_samples']))
  fine=[];ut=rfft(u,n=96000);uc=np.r_[0.,np.cumsum(u.astype('float64')**2)]
  for score,j,lag in candidates:
   q=bank[j];qc=np.r_[0.,np.cumsum(q.astype('float64')**2)];ls=np.arange(max(-32000,lag-64),min(32000,lag+64)+1);ii=np.where(ls>=0,ls,96000+ls);dot=irfft(ut*rfft(q,n=96000).conj(),n=96000)[ii];qe=np.where(ls>=0,qc[48000-ls.clip(min=0)],qc[-1]-qc[(-ls).clip(min=0)]);ue=np.where(ls>=0,uc[-1]-uc[ls.clip(min=0)],uc[(48000+ls).clip(max=48000)]);corr=dot/np.sqrt(qe*ue+1e-20);k=int(np.argmax(abs(corr)));fine.append({'reference':names[j],'lag_samples':int(ls[k]),'correlation':float(corr[k]),'overlap_samples':48000-abs(int(ls[k])),'coarse_correlation_abs':score})
  fine.sort(key=lambda v:abs(v['correlation']),reverse=True);unique=[];seen=set()
  for match in fine:
   if match['reference'] not in seen:unique.append(match);seen.add(match['reference'])
  rows.append({'file':n,'matches':unique})
  if i==0 or (i+1)%32==0:print(json.dumps({'matched_files':i+1,'seconds':time.time()-start}),flush=True)
 j={'complete':True,'provided_clean_used':False,'bank_origin':'1296 Train-Noisy-derived frozen-model residuals','target_origin':'Noisy minus exact-length public GAP estimate','same_speaker_references_excluded':True,'files':164,'references':1296,'minimum_overlap_samples':16000,'coarse_downsample':4,'coarse_best_references':8,'extra_positive_and_negative_lag_candidates_per_group':8 if args.coverage else 0,'inherited_fullband_matches':'Up to four earlier Noisy-only full-band matches per same input; recompute for unseen inputs','fine_search_radius_samples':64,'matched_abs_correlation_at_least_055':sum(abs(v['matches'][0]['correlation'])>=.55 for v in rows),'rows':rows,'seconds':time.time()-start};out=root/args.output_name;assert not out.exists();out.write_text(json.dumps(j,indent=2));print(json.dumps({k:v for k,v in j.items() if k!='rows'}),flush=True)
if __name__=='__main__':main()
