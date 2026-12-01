"""Independent reference-noise pooling with cross-group neural leakage correction.
Only existing Train Noisy references and frozen Noisy-only speech estimates.
This is an experimental estimator, not a reproduction of Widrow's LMS filter.
"""
import sys
from pathlib import Path
import json,hashlib,time,collections
import numpy as np,soundfile as sf
from scipy.signal import stft,istft,butter,sosfiltfilt
from scipy.ndimage import gaussian_filter,gaussian_filter1d
R=Path(__file__).resolve().parent;N=48000
enc=lambda x:stft(x,nperseg=1024,noverlap=896)[2]
dec=lambda z:istft(z,nperseg=1024,noverlap=896)[1][:N]

def estimate(x,g,refs,debias=True,wide_transfer=False):
 u=x-g;A=[];V=[];support=[];speakers=[]
 for raw,voice,lag,quality,speaker in refs:
  lo=max(0,lag);hi=min(N,N+lag);sb=max(0,-lag);q=raw[sb:sb+hi-lo];target=u[lo:hi];dot=float(np.dot(q,target));corr=dot/np.sqrt(np.dot(q,q)*np.dot(target,target)+1e-20);scale=dot/(np.dot(target,target)+1e-20)
  if abs(corr)<.15 or abs(scale)<1e-6:continue
  a=np.zeros(N);v=np.zeros(N);s=np.zeros(N);a[lo:hi]=q/scale;v[lo:hi]=voice[sb:sb+hi-lo]/scale;s[lo:hi]=1.;A.append(enc(a));V.append(enc(v));support.append(np.clip(abs(enc(s)[0]),0,1)[None,:]);speakers.append(speaker)
 unique=list(dict.fromkeys(speakers))
 if len(unique)<6:return None
 A=np.stack(A);V=np.stack(V);S=np.stack(support);smooth=lambda v:gaussian_filter(v,(1.,3.));pn=gaussian_filter(abs(A-V)**2,(0,1.,3.));pv=gaussian_filter(abs(V)**2,(0,1.,3.));weights=S/(pv+.1*pn+1e-14);speaker_index={s:i for i,s in enumerate(unique)};groups=[np.array([i for i,s in enumerate(speakers) if speaker_index[s]%2==k]) for k in range(2)];means=[];voices=[];effective=[]
 for group in groups:
  w=weights[group].copy();w/=np.maximum(w.max(axis=0,keepdims=True),1e-20);total=w.sum(axis=0);ids=[speakers[i] for i in group]
  for speaker in dict.fromkeys(ids):
   loc=np.array([i for i,s in enumerate(ids) if s==speaker]);sw=w[loc].sum(axis=0);w[loc]*=np.minimum(1.,(.35*total+1e-15)/(sw+1e-20))[None,:,:]
  sw=w.sum(axis=0);means.append((w*A[group]).sum(axis=0)/(sw+1e-20));voices.append((w*V[group]).sum(axis=0)/(sw+1e-20));speaker_weights=np.stack([w[np.array([i for i,s in enumerate(ids) if s==speaker])].sum(axis=0) for speaker in dict.fromkeys(ids)]);effective.append(sw*sw/((speaker_weights*speaker_weights).sum(axis=0)+1e-20))
 raw1,raw2=means;voice1,voice2=voices;raw_common=np.maximum(smooth((raw1*raw2.conj()).real),0);beta=np.zeros_like(raw_common)
 if debias:
  # A shared component in both groups' neural voices is noise leakage, not
  # target speech: groups have disjoint reference speakers and contents.
  leakage=.5*smooth((voice1*raw2.conj()+voice2*raw1.conj()).real);beta=gaussian_filter(np.clip(leakage/(raw_common+1e-20),0,.8),(2.,6.));means=[(1+beta)*a-v for a,v in zip(means,voices)]
 m1,m2=means;M=.5*(m1+m2);cross=m1*m2.conj();common=np.maximum(smooth(cross.real),0);uncertainty=.25*smooth(abs(m1-m2)**2);coherence=np.clip(abs(smooth(cross.real)+1j*smooth(cross.imag))**2/(smooth(abs(m1)**2)*smooth(abs(m2)**2)+1e-20),0,1);confidence=common/(common+2*uncertainty+1e-20)*coherence*np.clip((np.minimum(*effective)-1)/1.5,0,1);X,G=enc(x),enc(g);ns=common/(common+smooth(abs(G)**2)+1e-20);fw=.05+.95*ns**2
 if wide_transfer:
  H=np.ones_like(M);fold=np.minimum(np.arange(M.shape[1])*4//M.shape[1],3)
  for held in range(4):
   fit=fold!=held;W=fw[:,fit];c=gaussian_filter1d((W*X[:,fit]*M[:,fit].conj()).sum(axis=1),2.);den=gaussian_filter1d((W*(abs(M[:,fit])**2+uncertainty[:,fit])).sum(axis=1),2.)+1e-20;h=c/den;h=np.clip(abs(h),.5,2.)*np.exp(1j*np.clip(np.angle(h),-np.pi/12,np.pi/12));H[:,fold==held]=h[:,None]
 else:
  C=X*M.conj();den=smooth(fw*abs(M)**2)+smooth(fw*uncertainty)+1e-20;H=(smooth(fw*C.real)+1j*smooth(fw*C.imag))/den;H=np.clip(abs(H),10**(-1.5/20),10**(1.5/20))*np.exp(1j*np.clip(np.angle(H),-np.pi/12,np.pi/12))
 noise=H*M*confidence;noise*=np.minimum(1.,(2.25 if wide_transfer else 1.75)*abs(X-G)/(abs(noise)+1e-15));trusted=float(np.sum(confidence*common)/(np.sum(common)+1e-20))
 if trusted<.18 or confidence.mean()<.025:return None
 assert np.isfinite(noise).all()
 return {'noise':noise,'confidence':confidence,'trusted':trusted,'references':len(A),'speakers':len(unique),'mean_beta':float(beta.mean()),'mean_transfer_gain':float(abs(H).mean()),'group_speakers_disjoint':True}

def main():
 deadline=time.time()+10800
 while not (R/'runs/r94_ggvoice_public/inference_complete.json').exists():
  assert time.time()<deadline;time.sleep(3)
 upstream=json.loads((R/'runs/r94_ggvoice_public/inference_complete.json').read_text());assert upstream['complete'] and not upstream['provided_clean_used_in_inference']
 voice_cache=R/'noisy_only_cache/train_gap_native_r34';allowed_voices=set()
 for name in ['sparse_complete.json','trusted_complete.json','train141_complete.json']:
  vm=json.loads((voice_cache/name).read_text());assert vm['complete'] and not vm['provided_clean_used'] and vm['checkpoint_sha256']=='1e58c270c12ab953e4df32a34e4b580f780d016bee9bf5580684d6c982f77866';allowed_voices.update(vm['train_noisy_input_files'])
 assert {p.name for p in (voice_cache/'voices').glob('*.wav')}==allowed_voices
 base='r73_view_delta_envelope50';m=json.loads((R/'runs'/base/'inference_complete.json').read_text());assert m['complete'] and not m['provided_clean_used_in_inference'];names=sorted(m['input_files']);assert len(names)==164;data=Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root']);bank=R/'noisy_only_cache/train_noise_bank_r9';bm=json.loads((bank/'complete.json').read_text());probe=json.loads((R/'research_r18/expanded_probe.json').read_text());assert bm['complete'] and not bm['provided_clean_used'] and probe['complete'] and not probe['provided_clean_used'];matches={r['file']:r for r in probe['rows']};sos=butter(3,[70,7500],btype='bandpass',fs=16000,output='sos');stored={};rows=[];started=time.time();recipes=[('ggvoice',3,True,True)];eligible={kind:[] for kind,_,_,_ in recipes}
 for kind,cap,wide,debiased in recipes:
  for suffix in ['front100','direct10','direct25']:
   out=R/'runs'/f'r98_{kind}_{suffix}';out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
 for i,n in enumerate(names):
  assert hashlib.file_digest((data/'validation/noisy'/n).open('rb'),'sha256').hexdigest()==matches[n]['query_noisy_sha256'];x,sr=sf.read(data/'validation/noisy'/n,dtype='float64');g,gsr=sf.read(R/'runs/r9_gap_exact'/n,dtype='float64');b,bsr=sf.read(R/'runs'/base/n,dtype='float64');assert sr==gsr==bsr==16000 and x.shape==g.shape==b.shape==(N,);gx=sosfiltfilt(sos,g);xf=sosfiltfilt(sos,x);available=[]
  for match in matches[n]['matches']:
   ref=match['reference'];speaker=ref.split('_')[0]
   if abs(match['correlation'])<.35:continue
   if ref not in stored:
    raw,rsr=sf.read(data/'train/noisy'/ref,dtype='float64');res,nsr=sf.read(bank/'residuals'/ref,dtype='float64');assert rsr==nsr==sr and raw.shape==res.shape==(N,);voice=raw-res
    if ref in allowed_voices:
     voice,vsr=sf.read(voice_cache/'voices'/ref,dtype='float64');assert vsr==sr and voice.shape==raw.shape
    stored[ref]=(raw,sosfiltfilt(sos,raw),sosfiltfilt(sos,voice))
   raw,a,v=stored[ref]
   if np.array_equal(raw,x):continue
   lag=match['lag_samples'];lo=max(0,lag);hi=min(N,N+lag);sb=max(0,-lag);vv=v[sb:sb+hi-lo];target=gx[lo:hi];vc=np.dot(vv,target)/np.sqrt(np.dot(vv,vv)*np.dot(target,target)+1e-20)
   if abs(vc)>.6:continue
   available.append((a,v,lag,abs(match['correlation']),speaker))
  X,B=enc(x),enc(b);rms=lambda a:np.sqrt(np.mean(a*a)+1e-20)
  for kind,cap,wide,debiased in recipes:
   counts=collections.Counter();refs=[]
   for ref in available:
    if counts[ref[-1]]>=cap:continue
    refs.append(ref);counts[ref[-1]]+=1
    if len(refs)>=96:break
   info=estimate(xf,gx,refs,debias=debiased,wide_transfer=wide) if refs and max(r[3] for r in refs)>=.6 else None
   if info is not None:eligible[kind].append(n)
   front=x.copy() if info is None else dec(X-info['noise']);assert np.isfinite(front).all();sf.write(R/'runs'/f'r98_{kind}_front100'/n,front,16000,subtype='FLOAT')
   for strength in [.1,.25]:
    if info is None:y=b.copy()
    else:
     target=X-info['noise'];d=info['confidence']**2*(target-B);d*=np.minimum(1.,.2*np.sqrt(gaussian_filter(abs(B)**2,(1.,3.)))/(abs(d)+1e-20));y=dec(B+strength*d);y*=rms(b)/rms(y)
    y*=min(1.,.999/max(float(abs(y).max()),1e-12));assert np.isfinite(y).all() and y.shape==(N,);sf.write(R/'runs'/f'r98_{kind}_direct{round(strength*100)}'/n,y,16000,subtype='PCM_16')
   rows.append({'file':n,'kind':kind,'eligible':info is not None,**({k:v for k,v in info.items() if k not in ['noise','confidence']} if info else {})})
  if (i+1)%16==0 or i+1==164:print(json.dumps({'reference_debias_queries':i+1,'eligible':{k:len(v) for k,v in eligible.items()},'seconds':time.time()-started}),flush=True)
 for kind,cap,wide,debiased in recipes:
  for suffix in ['front100','direct10','direct25']:
   tag=f'r98_{kind}_{suffix}';(R/'runs'/tag/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'eligible_files':eligible[kind],'parents':[base,'r94_ggvoice_public'],'method':'Cross-speaker-group neural voice leakage compensation in Noisy reference pooling; optionally quarter-held-out broad transfer fit','maximum_utterances_per_reference_speaker':cap,'reference_groups_have_disjoint_speakers':True,'effective_reference_count_is_speaker_based':True,'cross_fitted_transfer':wide,'maximum_transfer_gain':2. if wide else 10**(1.5/20),'provided_clean_gain_or_waveform_used':False,'reference_gain_or_time_fitted':False,'fixed_global_recipe':True,'no_match_fallback':'Original Noisy for preconditioner; unchanged preferred output for direct correction','candidate_shortlist_origin':'Cached Noisy-content retrieval, verified input SHA and recomputed voice coherence; fresh matching required for new inputs','noise_reference_source':'Existing Train Noisy; audited public GAP native speech estimates where cached, original public DPDF estimates elsewhere','source_inspiration':'https://isl-www.stanford.edu/~widrow/papers/j1975adaptivenoise.pdf','exact_published_algorithm_replication':False,'kind':kind,'suffix':suffix,'speech_noise_iteration':2,'query_speech_estimate':'Previous Noisy-only preconditioned neural output','original_Noisy_reused_for_each_iteration':True,'neural_input_is_previous_restored_waveform':False,'seconds':time.time()-started},indent=2))
 root=R/'research_r98';root.mkdir(exist_ok=True);(root/'outputs_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used':False,'rows':rows,'fronts':[f'r98_{k}_front100' for k,_,_,_ in recipes],'directs':[f'r98_{k}_direct{s}' for k,_,_,_ in recipes for s in [10,25]],'seconds':time.time()-started},indent=2))
if __name__=='__main__':main()
