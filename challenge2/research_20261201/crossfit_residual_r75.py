"""Cross-fitted remaining-noise projection from independent Train Noisy references.
Never fits to Clean, scores, categories, or a same-speaker reference.
Cached Noisy-content retrieval is acceleration only; new inputs require retrieval.
"""
import sys
from pathlib import Path
import json,time,numpy as np,soundfile as sf
from scipy.signal import stft,istft,butter,sosfiltfilt
from scipy.ndimage import gaussian_filter1d,gaussian_filter
import common_blue_r17 as q
R=Path(__file__).resolve().parent
def main():
 base='r72_joint_wave_q50_level50';bm=json.loads((R/'runs'/base/'inference_complete.json').read_text());assert bm['complete'] and not bm['provided_clean_used_in_inference'];names=sorted(bm['input_files']);assert len(names)==164;data=Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root']);bank=R/'noisy_only_cache/train_noise_bank_r9';bankmeta=json.loads((bank/'complete.json').read_text());assert bankmeta['complete'] and not bankmeta['provided_clean_used'];retrieval=json.loads((R/'research_r57/diagnostics.json').read_text());assert retrieval['complete'] and not retrieval['provided_clean_used'];matches={v['file']:v.get('matches',[]) for v in retrieval['rows']};sos=butter(3,[70,7500],btype='bandpass',fs=16000,output='sos');enc=lambda x:stft(x,nperseg=1024,noverlap=896)[2];dec=lambda z:istft(z,nperseg=1024,noverlap=896)[1][:48000];q.enc=enc;q.dec=dec;stored={};recipes=[(threshold,s) for threshold in [.05,.15] for s in [.25,.5,1.]];rows=[];started=time.time()
 def tag(t,s):return f'r75_crossfit_c{round(t*100)}_s{round(s*100)}'
 for t,s in recipes:
  out=R/'runs'/tag(t,s);out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
 for i,n in enumerate(names):
  b,sr=sf.read(R/'runs'/base/n,dtype='float64');x,xsr=sf.read(data/'validation/noisy'/n,dtype='float64');g,gsr=sf.read(R/'runs/r9_gap_exact'/n,dtype='float64');assert sr==xsr==gsr==16000 and b.shape==x.shape==g.shape==(48000,);refs=[];speakers=set()
  for m in matches[n]:
   ref=m['reference'];speaker=ref.split('_')[0]
   if abs(m['correlation'])<.35 or speaker in speakers:continue
   if ref not in stored:
    raw,rsr=sf.read(data/'train/noisy'/ref,dtype='float64');res,nsr=sf.read(bank/'residuals'/ref,dtype='float64');assert rsr==nsr==sr;stored[ref]=(raw,sosfiltfilt(sos,raw),sosfiltfilt(sos,raw-res))
   raw,a,v=stored[ref]
   if np.array_equal(raw,x):continue
   lag=m['lag_samples'];lo=max(0,lag);hi=min(48000,48000+lag);sb=max(0,-lag);vv=v[sb:sb+hi-lo];gg=sosfiltfilt(sos,g)[lo:hi];voicecorr=np.dot(vv,gg)/np.sqrt(np.dot(vv,vv)*np.dot(gg,gg)+1e-20)
   if abs(voicecorr)>.6:continue
   refs.append((a,v,lag,abs(m['correlation'])));speakers.add(speaker)
  info=q.estimate(sosfiltfilt(sos,x),sosfiltfilt(sos,g),refs) if len(refs)>=6 and max(v[-1] for v in refs)>=.6 else None;B=enc(b);rms=lambda y:np.sqrt(np.mean(y*y)+1e-20);candidates={}
  if info is not None:
   T=info['raw_template'];F=B.shape[1];fold=np.minimum(np.arange(F)*4//F,3);cross=B*T.conj();pT=abs(T)**2;pB=abs(B)**2;estimates=[]
   for held in range(4):
    fit=fold!=held;count=fit.sum();sm=lambda v:gaussian_filter1d(v,2.);C=sm(cross[:,fit].sum(axis=1));TN=sm(pT[:,fit].sum(axis=1));BN=sm(pB[:,fit].sum(axis=1));H=C/(TN+1e-20);coh=np.clip(abs(C)**2/(TN*BN+1e-20),0,1);H*=np.minimum(1.,.25/(abs(H)+1e-20));estimates.append((H,coh))
   for threshold,strength in recipes:
    D=np.zeros_like(B)
    for held,(H,coh) in enumerate(estimates):
     gate=np.clip((coh-threshold)/(1-threshold),0,1);D[:,fold==held]=(H*gate)[:,None]*T[:,fold==held]
    cap=.20*np.sqrt(gaussian_filter(abs(B)**2,(1.,3.)));D*=np.minimum(1.,cap/(abs(D)+1e-20));y=dec(B-strength*D);y*=rms(b)/rms(y);candidates[(threshold,strength)]=y
  for t,s in recipes:
   y=candidates.get((t,s),b.copy());y*=min(1.,.999/max(float(abs(y).max()),1e-12));assert np.isfinite(y).all() and y.shape==(48000,);sf.write(R/'runs'/tag(t,s)/n,y,16000,subtype='PCM_16')
  rows.append({'file':n,'eligible':info is not None,'reference_count':len(refs)})
  if (i+1)%16==0 or i+1==164:print(json.dumps({'crossfit_visited':i+1,'eligible':sum(r['eligible'] for r in rows),'seconds':time.time()-started}),flush=True)
 for t,s in recipes:
  name=tag(t,s);(R/'runs'/name/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':[base,'r9_gap_exact'],'method':'Estimate residual template transfer on other three quarters, shrink by coherence, apply only held-out quarter; no waveform reference target','coherence_threshold':t,'strength':s,'quarter_folds':4,'maximum_relative_complex_change':.2,'reference_gain_or_time_fitted':False,'query_filename_or_noise_label_used_for_parameters':False,'fixed_global_recipe':True,'no_match_fallback':'Unchanged current Noisy-only output'},indent=2));print(name,flush=True)
 root=R/'research_r75';root.mkdir(exist_ok=True);(root/'outputs_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used':False,'candidates':[tag(*r) for r in recipes],'rows':rows,'seconds':time.time()-started},indent=2))
if __name__=='__main__':main()
