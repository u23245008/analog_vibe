"""Bounded input-derived spectral transfer calibration using two instruments.
Public denoisers act as noisy speech estimates, never provided Clean.
This is an exploratory instrumental-variable-style approximation, not an
assumption that the estimates' errors are independent or ground truth.
"""
import sys
from pathlib import Path
import sys,json
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import numpy as np,soundfile as sf
from scipy.signal import stft,istft
from scipy.ndimage import gaussian_filter,gaussian_filter1d

def main():
 parents=['r9_gap_exact_wave10','r5_loco_diverse5','r9_gap_exact'];m=[json.loads((R/'runs'/p/'inference_complete.json').read_text()) for p in parents];assert all(v['complete'] and not v['provided_clean_used_in_inference'] for v in m);names=sorted(m[0]['input_files']);assert len(names)==164 and all(set(v['input_files'])==set(names) for v in m)
 data=Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root'])/'validation/noisy';recipes=[(phase,s) for phase in [False,True] for s in [.25,.5,1.]];tag=lambda r:f"r9_transfer_{'complex' if r[0] else 'magnitude'}{int(r[1]*100)}"
 for recipe in recipes:
  d=R/'runs'/tag(recipe);d.mkdir(exist_ok=True);assert not (d/'inference_complete.json').exists()
 enc=lambda z:stft(z,nperseg=512,noverlap=384)[2];rms=lambda z:np.sqrt(np.mean(z*z)+1e-20);diagnostics=[]
 for n in names:
  waves=[sf.read(R/'runs'/p/n,dtype='float64') for p in parents];x,sr=sf.read(data/n,dtype='float64');b=waves[0][0];assert sr==16000 and x.shape==b.shape==(48000,) and all(rs==sr and z.shape==x.shape for z,rs in waves)
  B,Z,G,X=[enc(z) for z in [b,waves[1][0],waves[2][0],x]];signal=gaussian_filter(abs((Z+G)/2)**2,(1.,4.));noise=gaussian_filter(abs(X-G)**2,(1.,4.));w=(signal/(signal+noise+1e-15))**2;gains=[];phases=[];confs=[]
  for I in [Z,G]:
   num=np.sum(w*X*I.conj(),axis=1);den=np.sum(w*B*I.conj(),axis=1);h=num*np.conj(den)/(abs(den)**2+1e-20);coh=np.clip(abs(den)**2/(np.sum(w*abs(B)**2,axis=1)*np.sum(w*abs(I)**2,axis=1)+1e-20),0,1);confidence=np.clip((coh-.8)/.2,0,1)
   gains.append(np.clip(np.log(abs(h)+1e-12),-np.log(10)*2/20,np.log(10)*2/20));phases.append(np.clip(np.angle(h),-np.pi/18,np.pi/18));confs.append(confidence)
  confidence=gaussian_filter1d(np.minimum(*confs),3);lg=gaussian_filter1d(np.mean(gains,axis=0),3)*confidence;angle=gaussian_filter1d(np.mean(phases,axis=0),3)*confidence;diagnostics.append({'file':n,'mean_confidence':float(confidence.mean()),'max_abs_gain_db':float(abs(lg).max()*20/np.log(10)),'max_abs_phase_degrees':float(abs(angle).max()*180/np.pi)})
  for recipe in recipes:
   phase,s=recipe;H=np.exp(s*(lg+1j*angle if phase else lg));y=istft(B*H[:,None],nperseg=512,noverlap=384)[1][:len(b)];y*=rms(b)/rms(y);y*=min(1.,.999/max(float(abs(y).max()),1e-12));assert np.isfinite(y).all() and y.shape==b.shape;sf.write(R/'runs'/tag(recipe)/n,y,sr,subtype='PCM_16')
 for recipe in recipes:
  d=R/'runs'/tag(recipe);(d/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':parents,'method':'Bounded Noisy-derived cross-spectral transfer calibration using two denoiser instruments','phase_correction':recipe[0],'strength':recipe[1],'amplitude_bound_db':2,'phase_bound_degrees':10,'frequency_smoothing_bins':3,'Noisy_derived_baseline_rms_preserved':True,'noisy_input_transfer_fitted':True,'reference_gain_or_time_fitted':False,'fixed_global_recipe':True},indent=2));(d/'transfer_diagnostics.json').write_text(json.dumps(diagnostics));print(tag(recipe),flush=True)
if __name__=='__main__':main()
