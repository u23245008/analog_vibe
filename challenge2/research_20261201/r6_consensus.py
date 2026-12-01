"""No-reference robust uncertainty suppression and phase consistency.
All candidate rules are global. Only eligible saved estimates are read.
Spectral coloration of experts is matched to the baseline using their own
utterance powers before measuring disagreement. No reference is accessed.
"""
import sys
from pathlib import Path
import sys
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import json,argparse,numpy as np,soundfile as sf
from scipy.signal import stft,istft
from scipy.ndimage import gaussian_filter,gaussian_filter1d
def main():
 p=argparse.ArgumentParser();p.add_argument('--base',default='r5_final_merge_envelope100');p.add_argument('--experts',nargs='+',default=['r4_loco_dns','r4_loco_ctx500','r5_loco_shared','r5_loco_preemph25','mp']);p.add_argument('--tag',default='r6_consensus')
 p.add_argument('--ffts',type=int,nargs='+',default=[256,512,1024]);p.add_argument('--modes',nargs='+',default=['uncertainty','coherence','phase','consistent']);p.add_argument('--strengths',type=float,nargs='+',default=[.25,.5]);a=p.parse_args()
 assert all(0<s<=1 for s in a.strengths) and all(f>=128 and f%4==0 for f in a.ffts)
 parents=[a.base]+a.experts;metas=[json.loads((R/'runs'/n/'inference_complete.json').read_text()) for n in parents]
 names=sorted(metas[0]['input_files']);assert len(names)==164
 assert all(m['complete'] and m['provided_clean_used_in_inference'] is False and set(m['input_files'])==set(names) for m in metas)
 recipes=[(fft,mode,s) for fft in a.ffts for mode in a.modes for s in a.strengths]
 def tag(r):return f'{a.tag}_n{r[0]}_{r[1]}{int(100*r[2])}'
 for r in recipes:
  d=R/'runs'/tag(r);d.mkdir(exist_ok=True);assert not (d/'inference_complete.json').exists()
 for i,n in enumerate(names):
  waves=[sf.read(R/'runs'/pa/n,dtype='float64') for pa in parents];x,sr=waves[0];assert all(rs==sr==16000 and w.shape==x.shape for w,rs in waves)
  rms=lambda z:np.sqrt(np.mean(z*z)+1e-20)
  for fft in a.ffts:
   hop=fft//4
   enc=lambda z:stft(z,nperseg=fft,noverlap=fft-hop)[2]
   dec=lambda z:istft(z,nperseg=fft,noverlap=fft-hop)[1][:len(x)]
   B=enc(x);bp=np.mean(abs(B)**2,axis=1)+1e-20;A=abs(B)
   experts=[]
   for wave,_ in waves[1:]:
    E=enc(wave);scale=np.sqrt(bp/(np.mean(abs(E)**2,axis=1)+1e-20));scale=np.clip(np.exp(gaussian_filter1d(np.log(scale),2)),.25,4.)
    experts.append(E*scale[:,None])
   stack=np.stack(experts);centre=np.median(stack.real,axis=0)+1j*np.median(stack.imag,axis=0)
   variance=np.median(abs(stack-centre)**2,axis=0)
   variance=gaussian_filter(variance,(1.,1.))
   risk=np.clip(variance/(gaussian_filter(A*A,(1.,1.))+1e-15),0.,1.)
   coherence=abs(np.mean(stack,axis=0))/(np.mean(abs(stack),axis=0)+1e-12)
   support=gaussian_filter(np.clip(coherence,0,1),(1.,1.))
   for mode in a.modes:
    for s in a.strengths:
     if mode=='uncertainty': Z=B*np.sqrt(np.clip(1-s*risk,.5,1.))
     elif mode=='coherence': Z=B*np.exp(-s*(1-support))
     else:
      # Trust agreement for phase; bound each rotation to 30 degrees.
      angle=np.clip(np.angle(centre*np.conj(B)),-np.pi/6,np.pi/6)
      Z=A*np.exp(1j*(np.angle(B)+s*support*angle))
      if mode=='consistent':
       for _ in range(4):
        C=enc(dec(Z));Z=A*np.exp(1j*np.angle(C))
     y=dec(Z);y*=rms(x)/rms(y);y*=min(1.,.999/max(float(abs(y).max()),1e-12))
     assert y.shape==x.shape and np.isfinite(y).all();sf.write(R/'runs'/tag((fft,mode,s))/n,y,sr,subtype='PCM_16')
  if i==0 or (i+1)%40==0:print(json.dumps({'done':i+1}),flush=True)
 for r in recipes:
  (R/'runs'/tag(r)/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':parents,'method':'Self-spectral-envelope-matched robust model consensus','fft_size':r[0],'mode':r[1],'strength':r[2],'fixed_global_recipe':True,'reference_gain_or_time_fitted':False,'Noisy_derived_baseline_rms_preserved':True,'phase_rotation_bound_degrees':30,'consistency_iterations':4 if r[1]=='consistent' else 0},indent=2));print(tag(r),flush=True)
if __name__=='__main__':main()
