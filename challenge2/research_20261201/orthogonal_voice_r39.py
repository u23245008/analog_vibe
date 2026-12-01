"""Noisy-only, multi-model instrumental speech-gain correction.
No provided reference, metric, filename or category enters the signal rule.
"""
import sys
from pathlib import Path
import sys,json,shutil
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import numpy as np,soundfile as sf
from scipy.signal import stft,istft
from scipy.ndimage import gaussian_filter,gaussian_filter1d

def correction(x,b,instruments):
 assert x.shape==b.shape and all(v.shape==b.shape for v in instruments)
 enc=lambda v:stft(v,nperseg=512,noverlap=384)[2];X,B=enc(x),enc(b);pred=[enc(v) for v in instruments];smooth=lambda v:gaussian_filter(v,(1.,4.));transfers=[];coherences=[]
 for G in pred:
  noise=smooth(abs(X-G)**2);speech=smooth(abs(G)**2);weight=np.clip(speech/(speech+noise+1e-20),0,1)**2;cb=B*G.conj();cr=(X-B)*G.conj()
  for ids in np.array_split(np.arange(B.shape[1]),4):
   w=weight[:,ids];den=np.sum(w*cb[:,ids],axis=1);num=np.sum(w*cr[:,ids],axis=1);coh=abs(den)**2/(np.sum(w*abs(B[:,ids])**2,axis=1)*np.sum(w*abs(G[:,ids])**2,axis=1)+1e-20);h=(num*den.conj()).real/(abs(den)**2+1e-20);transfers.append(h);coherences.append(np.clip(coh,0,1))
 H=np.stack(transfers);median=np.median(H,axis=0);mad=np.median(abs(H-median),axis=0);sign_agreement=np.mean(np.sign(H)==np.sign(median),axis=0);coh=np.median(np.stack(coherences),axis=0);reliability=np.clip((coh-.8)/.2,0,1)**2*np.clip((sign_agreement-.625)/.375,0,1)*np.clip(1-(1.5*mad/(abs(median)+1e-12))**2,0,1);h=gaussian_filter1d(median*reliability,1.);g=pred[0];presence=smooth(abs(B)**2)/(smooth(abs(B)**2)+smooth(abs(X-g)**2)+1e-20);return B,h,presence

def main():
 base='r38_resolution_fusion_a10_p50';guide=['r9_gap_exact','r4_loco_dns'];ms=[json.loads((R/'runs'/n/'inference_complete.json').read_text()) for n in [base]+guide];assert all(m['complete'] and not m['provided_clean_used_in_inference'] for m in ms);names=sorted(ms[0]['input_files']);assert all(set(m['input_files'])==set(names) for m in ms);data=Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root']);recipes=[(cap,strength) for cap in [.5,1.] for strength in [.25,.5,1.]]
 def tag(cap,s):return f'r39_voice_c{round(cap*100)}_s{round(s*100)}'
 for cap,s in recipes:
  out=R/'runs'/tag(cap,s);out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
 diagnostics=[]
 for name in names:
  x,sr=sf.read(data/'validation/noisy'/name,dtype='float64');b,bsr=sf.read(R/'runs'/base/name,dtype='float64');values=[sf.read(R/'runs'/n/name,dtype='float64') for n in guide];assert sr==bsr==16000 and all(vsr==sr for v,vsr in values);B,h,presence=correction(x,b,[v for v,vsr in values]);diagnostics.append({'file':name,'mean_abs_transfer':float(abs(h).mean())})
  for cap,s in recipes:
   lower=10**(-cap/20)-1;upper=10**(cap/20)-1;gain=1+s*np.clip(h,lower,upper)[:,None]*presence**2;Y=B*gain;y=istft(Y,nperseg=512,noverlap=384)[1][:len(b)];y*=np.sqrt((np.mean(b*b)+1e-20)/(np.mean(y*y)+1e-20));y*=min(1.,.999/max(float(abs(y).max()),1e-12));assert np.isfinite(y).all();sf.write(R/'runs'/tag(cap,s)/name,y,sr,subtype='PCM_16')
 for cap,s in recipes:
  (R/'runs'/tag(cap,s)/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':[base]+guide,'method':'Noisy residual orthogonality with two independent neural-model instruments; temporal sign/MAD/coherence confidence; speech-presence gate','gain_cap_db':cap,'strength':s,'Noisy_derived_baseline_rms_preserved':True,'phase_unchanged_before_overlap_add':True,'hard_band_cut':False,'fixed_global_recipe':True,'reference_gain_or_time_fitted':False,'per_file_oracle_selection':False},indent=2));print(tag(cap,s),flush=True)
 (R/'research_r39').mkdir(exist_ok=True);(R/'research_r39/diagnostics.json').write_text(json.dumps({'complete':True,'provided_clean_used':False,'rows':diagnostics},indent=2))
if __name__=='__main__':main()
