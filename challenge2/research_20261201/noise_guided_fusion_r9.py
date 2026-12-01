"""Fuse new predictions mainly where a matched noise template contaminates output.
No reference audio/metrics, fixed global rules, bounded complex change.
"""
import sys
from pathlib import Path
import sys,json,shutil
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import numpy as np,soundfile as sf
from scipy.signal import stft,istft
from scipy.ndimage import gaussian_filter

def main():
 base='r8_gap_trainbank_wave25';expert='r9_gap_trainbank_tf85';m=[json.loads((R/'runs'/n/'inference_complete.json').read_text()) for n in [base,expert]];assert all(v['complete'] and not v['provided_clean_used_in_inference'] for v in m);names=sorted(m[0]['input_files']);assert len(names)==164 and set(names)==set(m[1]['input_files'])
 root=R/'noisy_only_cache/train_noise_bank_r9';cache=json.loads((root/'estimated_noise_complete.json').read_text());assert cache['complete'] and not cache['provided_clean_used'];eligible=set(cache['eligible_files']);recipes=[(mode,s) for mode in ['complex','power'] for s in [.25,.5,1.]]
 tag=lambda r:f'r9_noiseguided_{r[0]}{int(r[1]*100)}'
 for recipe in recipes:
  out=R/'runs'/tag(recipe);out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
 enc=lambda x:stft(x,nperseg=512,noverlap=384)[2];rms=lambda x:np.sqrt(np.mean(x*x)+1e-20)
 for n in names:
  if n not in eligible:
   for recipe in recipes:shutil.copyfile(R/'runs'/base/n,R/'runs'/tag(recipe)/n)
   continue
  b,sr=sf.read(R/'runs'/base/n,dtype='float64');e,esr=sf.read(R/'runs'/expert/n,dtype='float64');q,qsr=sf.read(root/'estimated_noise'/n,dtype='float64');assert sr==esr==qsr==16000 and b.shape==e.shape==q.shape==(48000,)
  e*=rms(b)/rms(e);B,E,Q=[enc(x) for x in [b,e,q]];A=abs(B);power=lambda z:gaussian_filter(abs(z)**2,(1.,6.));cross=B*Q.conj();cross=gaussian_filter(cross.real,(1.,6.))+1j*gaussian_filter(cross.imag,(1.,6.));coh=np.clip(abs(cross)**2/(power(B)*power(Q)+1e-18),0,1);confidence=gaussian_filter(np.clip((coh-.15)/.65,0,1),(.5,1.));trust=.15+.85*confidence
  for recipe in recipes:
   mode,strength=recipe;alpha=strength*trust
   if mode=='complex':
    change=alpha*(E-B);change*=np.minimum(1.,.75*A/(abs(change)+1e-15));Z=B+change
   else:
    mag=np.sqrt((1-alpha)*A*A+alpha*abs(E)**2);gain=np.clip(mag/(A+1e-12),10**(-3/20),10**(3/20));Z=B*gain
   y=istft(Z,nperseg=512,noverlap=384)[1][:len(b)];y*=rms(b)/rms(y);y*=min(1.,.999/max(float(abs(y).max()),1e-12));assert np.isfinite(y).all() and y.shape==b.shape;sf.write(R/'runs'/tag(recipe)/n,y,sr,subtype='PCM_16')
 for recipe in recipes:
  (R/'runs'/tag(recipe)/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':[base,expert],'method':'Noisy-template coherence-guided prediction fusion','mode':recipe[0],'strength':recipe[1],'minimum_expert_share_before_strength':.15,'complex_change_bound_fraction':.75,'power_gain_bound_db':3,'fixed_global_recipe':True,'eligible_files':sorted(eligible),'unmatched_fallback':'Exact previous numeric-best output','reference_gain_or_time_fitted':False,'Noisy_derived_baseline_rms_preserved':True},indent=2));print(tag(recipe),flush=True)
if __name__=='__main__':main()
