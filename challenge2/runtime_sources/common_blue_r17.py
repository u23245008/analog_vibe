"""Split-reference BLUE common-noise estimator, independent of filenames/scores.
Inputs are Noisy, frozen Noisy-only speech estimate, and aligned independent
Train Noisy recordings plus their frozen speech estimates. No reference audio.
"""
import sys
from pathlib import Path
import sys,json,hashlib,time,shutil
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import numpy as np,soundfile as sf
from scipy.signal import stft,istft,butter,sosfiltfilt
from scipy.ndimage import gaussian_filter
N=48000;enc=lambda x:stft(x,nperseg=512,noverlap=384)[2];dec=lambda z:istft(z,nperseg=512,noverlap=384)[1][:N]
def estimate(x,g,refs,minimum_references=6,return_untrusted=False):
 # All refs have one independent speaker each. Input gain is estimated from Noisy only.
 u=x-g;A=[];V=[];S=[]
 for raw,voice,lag,quality in refs:
  lo=max(0,lag);hi=min(N,N+lag);sb=max(0,-lag);q=raw[sb:sb+hi-lo];target=u[lo:hi];dot=float(np.dot(q,target));corr=dot/np.sqrt(np.dot(q,q)*np.dot(target,target)+1e-20);scale=dot/(np.dot(target,target)+1e-20)
  if abs(corr)<.15 or abs(scale)<1e-6:continue
  a=np.zeros(N);v=np.zeros(N);support=np.zeros(N);a[lo:hi]=q/scale;v[lo:hi]=voice[sb:sb+hi-lo]/scale;support[lo:hi]=1.;A.append(enc(a));V.append(enc(v));S.append(np.clip(abs(enc(support)[0]),0,1)[None,:])
 if len(A)<minimum_references:return None
 A=np.stack(A);V=np.stack(V);S=np.stack(S);smooth=lambda v:gaussian_filter(v,(1.,3.));pn=gaussian_filter(abs(A-V)**2,(0,1.,3.));pv=gaussian_filter(abs(V)**2,(0,1.,3.));weights=S/(pv+.1*pn+1e-14)
 means=[];effective=[]
 for group in [np.arange(0,len(A),2),np.arange(1,len(A),2)]:
  w=weights[group];w/=np.maximum(np.max(w,axis=0,keepdims=True),1e-20);w=np.minimum(w,.35*np.sum(w,axis=0,keepdims=True)+1e-15);sw=w.sum(axis=0);means.append((w*A[group]).sum(axis=0)/(sw+1e-20));effective.append(sw*sw/((w*w).sum(axis=0)+1e-20))
 m1,m2=means;M=.5*(m1+m2);cross=m1*m2.conj();common=np.maximum(smooth(cross.real),0);uncertainty=.25*smooth(abs(m1-m2)**2);coherence=np.clip(abs(smooth(cross.real)+1j*smooth(cross.imag))**2/(smooth(abs(m1)**2)*smooth(abs(m2)**2)+1e-20),0,1);confidence=common/(common+2*uncertainty+1e-20)*coherence*np.clip((np.minimum(*effective)-1)/1.5,0,1)
 X,G=enc(x),enc(g);noise_speech=common/(common+smooth(abs(G)**2)+1e-20);fit_weight=.05+.95*noise_speech**2;C=X*M.conj();den=smooth(fit_weight*abs(M)**2)+smooth(fit_weight*uncertainty)+1e-20;H=(smooth(fit_weight*C.real)+1j*smooth(fit_weight*C.imag))/den;H=np.clip(abs(H),10**(-1.5/20),10**(1.5/20))*np.exp(1j*np.clip(np.angle(H),-np.pi/12,np.pi/12));noise=H*M*confidence;noise*=np.minimum(1.,1.75*abs(X-G)/(abs(noise)+1e-15));trusted=float(np.sum(confidence*common)/(np.sum(common)+1e-20))
 if not return_untrusted and (trusted<.18 or confidence.mean()<.025):return None
 return {'X':X,'G':G,'noise':noise,'common_mean':M,'raw_template':H*M,'uncertainty':uncertainty,'common_power':common,'reference_coherence':coherence,'effective_reference_gate':np.clip((np.minimum(*effective)-1)/1.5,0,1),'confidence':confidence,'references':len(A),'trusted':trusted,'mean_confidence':float(confidence.mean())}

def main(estimator=estimate,prefix='r17_blue',root_name='research_r17',diagnostic_name='common_blue_diagnostics.json',probe_path=None,top_threshold=.8,reference_threshold=.6,excluded_files=(),voice_root=None):
 root=R/root_name;root.mkdir(exist_ok=True);bank=R/'noisy_only_cache/train_noise_bank_r9';probe=json.loads((Path(probe_path) if probe_path else bank/'probe_coverage.json').read_text());bm=json.loads((bank/'complete.json').read_text());assert probe['complete'] and not probe['provided_clean_used'] and bm['complete'] and not bm['provided_clean_used'];data=Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root']);base='r11_joint_r11';meta=json.loads((R/'runs'/base/'inference_complete.json').read_text());assert meta['complete'] and not meta['provided_clean_used_in_inference'];names=sorted(meta['input_files']);rows={r['file']:r for r in probe['rows']};sos=butter(3,[70,7500],btype='bandpass',fs=16000,output='sos');stored={};diagnostics=[];eligible=[];start=time.time();fronts=[(prefix+'_front75',.75),(prefix+'_front100',1.),(prefix+'_front115',1.15)];directs=[(prefix+'_delta25',.25),(prefix+'_delta50',.5),(prefix+'_delta75',.75)]
 for tag,s in fronts+directs:(R/'runs'/tag).mkdir(exist_ok=True);assert not (R/'runs'/tag/'inference_complete.json').exists()
 for i,name in enumerate(names):
  x,sr=sf.read(data/'validation/noisy'/name,dtype='float64');g,gsr=sf.read(R/'runs/r9_gap_exact'/name,dtype='float64');b,bsr=sf.read(R/'runs'/base/name,dtype='float64');assert sr==gsr==bsr==16000 and x.shape==g.shape==b.shape==(N,);refs=[];speakers=set();used=[]
  for match in rows[name]['matches']:
   speaker=match['reference'].split('_')[0]
   if abs(match['correlation'])<reference_threshold or speaker in speakers:continue
   ref=match['reference']
   if ref not in stored:
    raw,rsr=sf.read(data/'train/noisy'/ref,dtype='float64');residual,nsr=sf.read(bank/'residuals'/ref,dtype='float64');assert rsr==nsr==16000;voice=raw-residual
    if voice_root is not None and (Path(voice_root)/ref).exists():
     voice,vsr=sf.read(Path(voice_root)/ref,dtype='float64');assert vsr==rsr and voice.shape==raw.shape
    stored[ref]=(sosfiltfilt(sos,raw),sosfiltfilt(sos,voice))
   refs.append((*stored[ref],match['lag_samples'],abs(match['correlation'])));speakers.add(speaker);used.append(ref)
   if len(refs)>=32:break
  result=estimator(sosfiltfilt(sos,x),sosfiltfilt(sos,g),refs) if name not in excluded_files and refs and abs(rows[name]['matches'][0]['correlation'])>=top_threshold else None
  if result is None:
   for tag,s in fronts:shutil.copyfile(data/'validation/noisy'/name,R/'runs'/tag/name)
   for tag,s in directs:shutil.copyfile(R/'runs'/base/name,R/'runs'/tag/name)
   continue
  eligible.append(name);row={'file':name,'query_noisy_sha256':hashlib.sha256((data/'validation/noisy'/name).read_bytes()).hexdigest(),'reference_files':used,'actual_reference_count':result['references'],'trusted_common_noise_power':result['trusted'],'mean_confidence':result['mean_confidence']};diagnostics.append(row);X=enc(x);B=enc(b)
  for tag,strength in fronts:
   y=dec(X-strength*result['noise']);assert np.isfinite(y).all();sf.write(R/'runs'/tag/name,y,16000,subtype='FLOAT')
  target=X-result['noise'];gate=result['confidence']**2
  for tag,strength in directs:
   y=dec(B+strength*gate*(target-B));y*=np.sqrt((np.mean(b*b)+1e-20)/(np.mean(y*y)+1e-20));y*=min(1.,.999/max(float(abs(y).max()),1e-12));assert np.isfinite(y).all();sf.write(R/'runs'/tag/name,y,16000,subtype='PCM_16')
  if len(eligible)%8==0:print(json.dumps({'modified':len(eligible),'visited':i+1,'seconds':time.time()-start}),flush=True)
 for tag,strength in fronts+directs:
  (R/'runs'/tag/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'eligible_files':eligible,'parents':[base,'r9_gap_exact'],'method':getattr(estimator,'description','Split independent-reference BLUE noise mean; cross-group PSD and uncertainty; bounded Noisy-only complex transfer'),'strength':strength,'kind':'Intermediate Noisy preconditioner' if (tag,strength) in fronts else 'Final restored output','reference_gain_or_time_fitted':False,'fixed_global_recipe':True,'query_filename_used_for_parameters':False,'candidate_shortlist':'Cached Train-Noisy candidate matching; raw Noisy correlations and features recomputed here; recompute matching for new inputs','no_confident_match_fallback':'Original Noisy' if (tag,strength) in fronts else 'Unmodified Noisy-derived baseline'},indent=2))
 (root/diagnostic_name).write_text(json.dumps({'complete':True,'provided_clean_used':False,'validation_used_for_learning':False,'new_speech_generated':False,'eligible_files':len(eligible),'rows':diagnostics,'seconds':time.time()-start},indent=2));print(json.dumps({'complete':prefix+' fronts and delta outputs','modified':len(eligible),'seconds':time.time()-start}),flush=True)
if __name__=='__main__':main()
