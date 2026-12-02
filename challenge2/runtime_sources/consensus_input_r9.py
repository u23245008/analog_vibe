"""Estimate common noise from independent Train Noisy recordings.
Weighted complex medians prefer bins where frozen models detect little speech.
Only Noisy signals and eligible frozen-model residuals are used. No Clean.
"""
import sys
from pathlib import Path
import sys,json,shutil
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import numpy as np,soundfile as sf
from scipy.signal import stft,istft,butter,sosfiltfilt
from scipy.ndimage import gaussian_filter

def weighted_median(v,w):
 order=np.argsort(v,axis=0);vs=np.take_along_axis(v,order,axis=0);ws=np.take_along_axis(w,order,axis=0);cs=np.cumsum(ws,axis=0);k=np.argmax(cs>=.5*cs[-1:],axis=0);return np.take_along_axis(vs,k[None],axis=0)[0]

def main():
 root=R/'noisy_only_cache/train_noise_bank_r9';probe=json.loads((root/'probe_coverage.json').read_text());assert probe['complete'] and not probe['provided_clean_used'];bank=json.loads((root/'complete.json').read_text());assert bank['complete'] and not bank['provided_clean_used'];data=Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root']);source=R/'runs/r9strong_trainbank_input';meta=json.loads((source/'inference_complete.json').read_text());assert meta['complete'] and not meta['provided_clean_used_in_inference'];names=sorted(meta['input_files']);strong=set(meta['eligible_files']);rows={v['file']:v for v in probe['rows']};N=48000
 out=R/'runs/r9consensus_trainbank_input';out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists();sos=butter(3,[70,7500],btype='bandpass',fs=16000,output='sos');enc=lambda z:stft(z,nperseg=512,noverlap=384)[2];dec=lambda z:istft(z,nperseg=512,noverlap=384)[1][:N];eligible=[];diagnostics=[];stored={}
 for n in names:
  if n not in strong:shutil.copyfile(source/n,out/n);continue
  x,sr=sf.read(data/'validation/noisy'/n,dtype='float64');g,gsr=sf.read(R/'runs/r9_gap_exact'/n,dtype='float64');previous,psr=sf.read(source/n,dtype='float64');assert sr==gsr==psr==16000 and x.shape==g.shape==previous.shape==(N,);u=sosfiltfilt(sos,x-g);raw_spectra=[];weights=[];used=[];speakers=set()
  for match in rows[n]['matches']:
   ref=match['reference'];speaker=ref.split('_')[0]
   if abs(match['correlation'])<.65 or speaker in speakers or speaker==n.split('_')[0]:continue
   if ref not in stored:
    raw,rsr=sf.read(data/'train/noisy'/ref,dtype='float64');residual,nsr=sf.read(root/'residuals'/ref,dtype='float64');assert rsr==nsr==sr and raw.shape==residual.shape==(N,);stored[ref]=(sosfiltfilt(sos,raw),sosfiltfilt(sos,raw-residual))
   raw,voice=stored[ref];lag=match['lag_samples'];lo=max(0,lag);hi=min(N,N+lag);sb=max(0,-lag);q=raw[sb:sb+hi-lo];target=u[lo:hi];dot=np.dot(q,target);raw_corr=float(dot/np.sqrt(np.dot(q,q)*np.dot(target,target)+1e-20));gain=float(dot/(np.dot(target,target)+1e-20))
   if abs(raw_corr)<.1 or abs(gain)<1e-6:continue
   aligned=np.zeros(N);v=np.zeros(N);valid=np.zeros(N);aligned[lo:hi]=q/gain;v[lo:hi]=voice[sb:sb+hi-lo]/gain;valid[lo:hi]=1.;A,V=enc(aligned),enc(v);Pnoise=gaussian_filter(abs(A-V)**2,(1.,2.));Pvoice=gaussian_filter(abs(V)**2,(1.,2.));mask=(Pnoise/(Pnoise+4*Pvoice+1e-15))**2;support=np.clip(abs(enc(valid)[0]),0,1);w=(abs(match['correlation'])*abs(raw_corr))**2*mask*support[None];raw_spectra.append(A);weights.append(w);used.append({**match,'raw_to_query_noise_gain':gain,'raw_correlation':raw_corr});speakers.add(speaker)
   if len(used)==12:break
  if len(used)<3:shutil.copyfile(source/n,out/n);continue
  stack=np.stack(raw_spectra);W=np.stack(weights);sw=W.sum(axis=0);median=weighted_median(stack.real,W)+1j*weighted_median(stack.imag,W);mad=weighted_median(abs(stack-median),W);effective=sw*sw/(np.sum(W*W,axis=0)+1e-20);confidence=np.clip((effective-1.5)/2,0,1)*np.clip(1-mad/(.5*abs(median)+1e-12),0,1);confidence=gaussian_filter(confidence,(.5,1.));trusted_power=float(np.sum(confidence*abs(median)**2)/(np.sum(abs(median)**2)+1e-20))
  if trusted_power<.1 or confidence.mean()<.005:shutil.copyfile(source/n,out/n);continue
  X,G,P=[enc(z) for z in [x,g,previous]];beta=float(np.sum(confidence*(X*median.conj()).real)/(np.sum(confidence*abs(median)**2)+1e-20));beta=float(np.clip(beta,.5,1.5));removal=confidence*.98*beta*median+(1-confidence)*(X-P);removal*=np.minimum(1.,1.25*abs(X-G)/(abs(removal)+1e-15));y=dec(X-removal);y*=min(1.,.999/max(float(abs(y).max()),1e-12));assert y.shape==x.shape and np.isfinite(y).all();sf.write(out/n,y,sr,subtype='FLOAT');eligible.append(n);diagnostics.append({'file':n,'references':used,'mean_confidence':float(confidence.mean()),'trusted_power_fraction':trusted_power,'Noisy_only_global_noise_gain':beta})
 (out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'eligible_files':eligible,'parents':[source.name,'r9_gap_exact'],'method':'Speech-mask-weighted complex median of aligned different-speaker Train Noisy recordings','strong_match_threshold':.9,'secondary_match_threshold':.65,'maximum_independent_speakers':12,'minimum_effective_references_for_trust':1.5,'noise_gain_fit_source':'Input Noisy only, never Clean','reference_gain_or_time_fitted':False,'unmatched_fallback':'Exact strong coherent-noise preconditioner','kind':'Intermediate Noisy preconditioner','fixed_global_recipe':True},indent=2));(root/'raw_consensus_diagnostics.json').write_text(json.dumps(diagnostics,indent=2));print(json.dumps({'modified_files':len(eligible),'total_files':len(names)}),flush=True)
if __name__=='__main__':main()
