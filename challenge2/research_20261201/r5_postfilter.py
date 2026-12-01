"""Independent bounded postfilters. All signal features are Noisy-derived.
No reference files or evaluation metrics are opened during generation.
"""
import sys
from pathlib import Path
import sys,argparse,json,itertools
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import numpy as np,soundfile as sf
from scipy.signal import stft,istft
from scipy.ndimage import gaussian_filter,median_filter
BASE='r4_review_context_delta_envelope100';EXPERT='r4_loco_tta'
def main():
 p=argparse.ArgumentParser();p.add_argument('--noisy',type=Path,required=True);p.add_argument('--extended-eq',action='store_true');a=p.parse_args();assert a.noisy.name=='noisy'
 meta=[json.loads((R/'runs'/n/'inference_complete.json').read_text()) for n in [BASE,EXPERT]]
 names=sorted(meta[0]['input_files']);assert len(names)==164 and all(m['complete'] and m['provided_clean_used_in_inference'] is False and set(m['input_files'])==set(names) for m in meta)
 recipes=[(f'median{axis}',s,None) for axis in ['t','f','tf'] for s in [.1,.25,.5]]+[(mode,s,None) for mode in ['residual','consensus'] for s in [.1,.25,.5]]
 recipes += [('tilt',lo,hi) for lo,hi in itertools.product([-1.,0.,1.],repeat=2) if (lo,hi)!=(0.,0.)]
 if a.extended_eq:recipes=[('tilt',lo,hi) for lo,hi in itertools.product([.25,.5,1.],[-1.,-2.,-3.])]
 def tag(r):
  mode,s,hi=r
  return f'r5_post_{mode}_{int(s*100)}'+(f'_{int(hi*100)}' if hi is not None else '')
 recipes=[r for r in recipes if not (R/'runs'/tag(r)/'inference_complete.json').exists()]
 for r in recipes:(R/'runs'/tag(r)).mkdir(exist_ok=True)
 for name in names:
  b,sr=sf.read(R/'runs'/BASE/name,dtype='float32');e,esr=sf.read(R/'runs'/EXPERT/name,dtype='float32');n,nsr=sf.read(a.noisy/name,dtype='float32');assert sr==esr==nsr==16000 and b.shape==e.shape==n.shape
  B,E,N=[stft(x,nperseg=400,noverlap=300)[2] for x in [b,e,n]]
  bm=np.abs(B);em=np.abs(E);logb=np.log(bm+1e-8)
  excess=np.clip((bm-em)/(bm+1e-8),0.,1.);uncertain=gaussian_filter(excess,(1.,1.))
  noise=N-E;cross=gaussian_filter((B*noise.conj()).real,(2.,3.))+1j*gaussian_filter((B*noise.conj()).imag,(2.,3.))
  noise_power=gaussian_filter(np.abs(noise)**2,(2.,3.));bpower=gaussian_filter(bm**2,(2.,3.))
  coherence=np.clip(np.abs(cross)**2/(noise_power*bpower+1e-15),0.,1.)
  coefficient=np.clip(cross.real/(noise_power+1e-12),0.,.5)*coherence*uncertain
  frequency=np.arange(201)[:,None]*40.
  low=1./(1.+(frequency/350.)**4);high=(frequency/3000.)**4/(1.+(frequency/3000.)**4)
  for recipe in recipes:
   mode,s,hi=recipe
   if mode.startswith('median'):
    size={'mediant':(1,3),'medianf':(3,1),'mediantf':(3,3)}[mode]
    # Bounded negative correction of isolated peaks; the expert gates uncertainty.
    correction=np.minimum(median_filter(logb,size=size)-logb,0.)
    Z=B*np.exp(np.clip(s*uncertain*correction,-np.log(10)/10,0.))
   elif mode=='residual':
    delta=s*coefficient*noise;delta*=np.minimum(1.,.2*bm/(np.abs(delta)+1e-12));Z=B-delta
   elif mode=='consensus':Z=B*(1.-s*uncertain)
   else:Z=B*10**((s*low+hi*high)/20.)
   y=istft(Z,nperseg=400,noverlap=300)[1][:len(b)]
   y*=np.sqrt((np.mean(b.astype(np.float64)**2)+1e-20)/(np.mean(y.astype(np.float64)**2)+1e-20));y*=min(1.,.999/max(float(np.abs(y).max()),1e-12))
   assert y.shape==b.shape and np.isfinite(y).all();sf.write(R/'runs'/tag(recipe)/name,y,sr,subtype='PCM_16')
 for recipe in recipes:
  (R/'runs'/tag(recipe)/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':[BASE,EXPERT],'recipe':recipe,'Noisy_input_used':True,'Noisy_derived_baseline_rms_preserved':True,'fixed_global_recipe':True,'reference_gain_or_time_fitted':False,'median_attenuation_bound_db':2.,'residual_subtraction_bound':'.2 times baseline magnitude','broad_shelves_db':{'low':recipe[1],'high':recipe[2]} if recipe[0]=='tilt' else None},indent=2));print(tag(recipe),flush=True)
if __name__=='__main__':main()
