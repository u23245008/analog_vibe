"""Robust common-noise uncertainty decreases with independent Train-Noisy support.
No supplied Clean or evaluation imports. Fixed Noisy-only matching eligibility.
"""
import sys
from pathlib import Path
import sys,json,shutil,time
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import numpy as np,soundfile as sf
from scipy.signal import stft,istft,butter,sosfiltfilt
from scipy.ndimage import gaussian_filter
from consensus_input_r9 import weighted_median
root=R/'noisy_only_cache/train_noise_bank_r9';probe=json.loads((root/'probe_coverage.json').read_text());bank=json.loads((root/'complete.json').read_text());assert probe['complete'] and bank['complete'] and not probe['provided_clean_used'] and not bank['provided_clean_used'];data=Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root']);source=R/'runs/r9consensus_trainbank_input';meta=json.loads((source/'inference_complete.json').read_text());assert meta['complete'] and not meta['provided_clean_used_in_inference'];names=sorted(meta['input_files']);eligible=set(meta['eligible_files']);rows={v['file']:v for v in probe['rows']};N=48000;recipes=[1.,3.];tag=lambda strength:'r11_robust_common_input_u'+str(int(strength));sos=butter(3,[70,7500],btype='bandpass',fs=16000,output='sos');enc=lambda z:stft(z,nperseg=512,noverlap=384)[2];dec=lambda z:istft(z,nperseg=512,noverlap=384)[1][:N];stored={};diagnostics=[];started=time.time()
for strength in recipes:
 out=R/'runs'/tag(strength);out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
for i,name in enumerate(names):
 if name not in eligible:
  for strength in recipes:shutil.copyfile(source/name,R/'runs'/tag(strength)/name)
  continue
 x,sr=sf.read(data/'validation/noisy'/name,dtype='float64');g,gsr=sf.read(R/'runs/r9_gap_exact'/name,dtype='float64');previous,psr=sf.read(source/name,dtype='float64');assert sr==gsr==psr==16000 and x.shape==g.shape==previous.shape==(N,);u=sosfiltfilt(sos,x-g);spectra=[];weights=[];used=[];speakers=set()
 for match in rows[name]['matches']:
  ref=match['reference'];speaker=ref.split('_')[0]
  if abs(match['correlation'])<.65 or speaker in speakers or speaker==name.split('_')[0]:continue
  if ref not in stored:
   raw,rsr=sf.read(data/'train/noisy'/ref,dtype='float64');residual,nsr=sf.read(root/'residuals'/ref,dtype='float64');assert rsr==nsr==sr and raw.shape==residual.shape==(N,);stored[ref]=(sosfiltfilt(sos,raw),sosfiltfilt(sos,raw-residual))
  raw,voice=stored[ref];lag=match['lag_samples'];lo=max(0,lag);hi=min(N,N+lag);sb=max(0,-lag);q=raw[sb:sb+hi-lo];target=u[lo:hi];dot=np.dot(q,target);corr=float(dot/np.sqrt(np.dot(q,q)*np.dot(target,target)+1e-20));gain=float(dot/(np.dot(target,target)+1e-20))
  if abs(corr)<.1 or abs(gain)<1e-6:continue
  aligned=np.zeros(N);v=np.zeros(N);valid=np.zeros(N);aligned[lo:hi]=q/gain;v[lo:hi]=voice[sb:sb+hi-lo]/gain;valid[lo:hi]=1.;A,V=enc(aligned),enc(v);pn=gaussian_filter(abs(A-V)**2,(1.,2.));pv=gaussian_filter(abs(V)**2,(1.,2.));mask=(pn/(pn+4*pv+1e-15))**2;support=np.clip(abs(enc(valid)[0]),0,1);w=(abs(match['correlation'])*abs(corr))**2*mask*support[None];spectra.append(A);weights.append(w);used.append(ref);speakers.add(speaker)
  if len(used)==32:break
 assert len(used)>=3
 A=np.stack(spectra);W=np.stack(weights);M=weighted_median(A.real,W)+1j*weighted_median(A.imag,W);mad=weighted_median(abs(A-M),W);radius=2*np.maximum(mad,.05*abs(M))+1e-12
 for _ in range(3):
  H=W*np.minimum(1.,radius/(abs(A-M)+1e-15));M=np.sum(H*A,axis=0)/(np.sum(H,axis=0)+1e-20)
 sw=H.sum(axis=0);neff=sw*sw/(np.sum(H*H,axis=0)+1e-20);variance=np.sum(H*abs(A-M)**2,axis=0)/(sw+1e-20)/np.maximum(neff,1);X,G,P=[enc(z) for z in [x,g,previous]];row={'file':name,'references':used,'mean_effective_support':float(neff.mean()),'recipes':[]}
 for strength in recipes:
  confidence=np.clip((neff-2)/3,0,1)*np.clip(1-strength*variance/(abs(M)**2+1e-15),0,1);confidence=gaussian_filter(confidence,(.5,1.));beta=float(np.clip(np.sum(confidence*(X*M.conj()).real)/(np.sum(confidence*abs(M)**2)+1e-20),.5,1.5));removal=confidence*.98*beta*M+(1-confidence)*(X-P);removal*=np.minimum(1.,1.25*abs(X-G)/(abs(removal)+1e-15));y=dec(X-removal);y*=min(1.,.999/max(float(abs(y).max()),1e-12));assert y.shape==x.shape and np.isfinite(y).all();sf.write(R/'runs'/tag(strength)/name,y,sr,subtype='FLOAT');row['recipes'].append({'uncertainty_penalty':strength,'mean_confidence':float(confidence.mean()),'Noisy_only_gain':beta})
 diagnostics.append(row)
 if len(diagnostics)%8==0:print(json.dumps({'modified':len(diagnostics),'total_eligible':len(eligible),'seconds':time.time()-started}),flush=True)
for strength in recipes:
 (R/'runs'/tag(strength)/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'eligible_files':sorted(eligible),'parents':[source.name,'r9_gap_exact'],'kind':'Intermediate Noisy preconditioner','method':'Three-iteration Huber-weighted complex common-noise mean across up to 32 independent Train speakers, with effective-sample uncertainty','uncertainty_penalty':strength,'fixed_global_recipe':True,'reference_gain_or_time_fitted':False,'noise_gain_source':'Input Noisy only','unmatched_fallback':'Exact original Noisy-only preconditioner'},indent=2));print(tag(strength),flush=True)
(R/'noisy_adaptation_r11/robust_common_noise_diagnostics.json').write_text(json.dumps({'provided_clean_used':False,'rows':diagnostics,'seconds':time.time()-started},indent=2))
