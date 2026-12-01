"""Restore bounded original-input details after common-noise cancellation.
Noise uncertainty is estimated from independent model disagreement, not Clean.
"""
import sys
from pathlib import Path
import sys,json,shutil,argparse
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import numpy as np,soundfile as sf
from scipy.signal import stft,istft
from scipy.ndimage import gaussian_filter

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--strengths',type=float,nargs='+',default=[.05,.1,.25]);args=parser.parse_args();assert all(0<s<=1 for s in args.strengths)
 parents=['r9strong_gap_trainbank_tf85_wave10','r9consensus_trainbank_input','r9_gap_exact','r5_loco_diverse5'];ms=[json.loads((R/'runs'/p/'inference_complete.json').read_text()) for p in parents];assert all(m['complete'] and not m['provided_clean_used_in_inference'] for m in ms);names=sorted(ms[0]['input_files']);assert len(names)==164 and all(set(m['input_files'])==set(names) for m in ms);eligible=set(ms[1]['eligible_files']);recipes=[(mode,s) for mode in ['complex','phase'] for s in args.strengths];tag=lambda r:f'r9_detail_{r[0]}{int(r[1]*100)}'
 for recipe in recipes:
  out=R/'runs'/tag(recipe);out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
 enc=lambda z:stft(z,nperseg=512,noverlap=384)[2];power=lambda z:gaussian_filter(abs(z)**2,(1.,4.));smooth=lambda z:gaussian_filter(z.real,(1.,4.))+1j*gaussian_filter(z.imag,(1.,4.));rms=lambda z:np.sqrt(np.mean(z*z)+1e-20)
 for n in names:
  if n not in eligible:
   for recipe in recipes:shutil.copyfile(R/'runs'/parents[0]/n,R/'runs'/tag(recipe)/n)
   continue
  waves=[sf.read(R/'runs'/p/n,dtype='float64') for p in parents];b=waves[0][0];assert all(sr==16000 and x.shape==(48000,) for x,sr in waves);B,Z,G,L=[enc(x) for x,_ in waves];pg,pl=power(G),power(L);coherence=np.clip(abs(smooth(G*L.conj()))**2/(pg*pl+1e-18),0,1);speech=np.sqrt(pg*pl)*coherence;uncertainty=power(Z-(G+L)/2);trust=gaussian_filter(speech/(speech+uncertainty+1e-15),(.5,1.))
  for recipe in recipes:
   mode,s=recipe
   if mode=='complex':
    delta=s*trust*(Z-B);delta*=np.minimum(1.,.25*abs(B)/(abs(delta)+1e-15));Y=B+delta
   else:
    angle=np.clip(np.angle(Z*B.conj()),-np.pi/6,np.pi/6);Y=abs(B)*np.exp(1j*(np.angle(B)+s*trust*angle))
   y=istft(Y,nperseg=512,noverlap=384)[1][:len(b)];y*=rms(b)/rms(y);y*=min(1.,.999/max(float(abs(y).max()),1e-12));assert y.shape==b.shape and np.isfinite(y).all();sf.write(R/'runs'/tag(recipe)/n,y,16000,subtype='PCM_16')
 for recipe in recipes:(R/'runs'/tag(recipe)/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':parents,'eligible_files':sorted(eligible),'method':'Wiener-weighted bounded detail restoration from noise-cancelled original Noisy','mode':recipe[0],'strength':recipe[1],'complex_delta_bound_fraction':.25,'phase_limit_degrees_before_weighting':30,'unmatched_fallback':'Exact strong-fusion baseline','Noisy_derived_baseline_rms_preserved':True,'reference_gain_or_time_fitted':False,'fixed_global_recipe':True},indent=2))
 print(json.dumps({'created':list(map(tag,recipes))}),flush=True)
if __name__=='__main__':main()
