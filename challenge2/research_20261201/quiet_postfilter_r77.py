"""Conservative residual floor suppression with future-onset protection.
All activity and noise-floor statistics are derived from enhanced Noisy outputs.
"""
import sys
from pathlib import Path
import json,numpy as np,soundfile as sf
from scipy.signal import stft,istft
from scipy.ndimage import gaussian_filter,gaussian_filter1d,percentile_filter,maximum_filter1d
R=Path(__file__).resolve().parent
def main():
 parents=['r73_view_delta_envelope50','r9_gap_exact'];ms=[json.loads((R/'runs'/p/'inference_complete.json').read_text()) for p in parents];names=sorted(ms[0]['input_files']);assert len(names)==164 and all(m['complete'] and not m['provided_clean_used_in_inference'] and set(m['input_files'])==set(names) for m in ms);recipes=[(kind,db) for kind in ['floor','pause','both'] for db in [1.,3.]]
 def tag(k,db):return f'r77_{k}_{round(db*100)}'
 for k,db in recipes:
  out=R/'runs'/tag(k,db);out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
 for n in names:
  waves=[sf.read(R/'runs'/p/n,dtype='float64') for p in parents];assert all(sr==16000 and x.shape==(48000,) for x,sr in waves);b,g=[x for x,sr in waves];B,G=[stft(x,nperseg=512,noverlap=384)[2] for x in [b,g]];P=gaussian_filter(abs(B)**2,(1.,1.));minimum=percentile_filter(P,percentile=20,size=(1,51),mode='reflect');local_presence=np.clip((10*np.log10((P+1e-20)/(minimum+1e-20))-3)/12,0,1);local_presence=maximum_filter1d(local_presence,size=5,axis=1,mode='nearest');energy=np.maximum((abs(B)**2).sum(axis=0),(abs(G)**2).sum(axis=0)*np.sum(abs(B)**2)/(np.sum(abs(G)**2)+1e-20));relative_db=10*np.log10((energy+1e-20)/(energy.max()+1e-20));presence=np.clip((relative_db+40)/15,0,1);presence=maximum_filter1d(presence,size=17,mode='nearest');presence=gaussian_filter1d(presence,2.);rms=lambda x:np.sqrt(np.mean(x*x)+1e-20)
  for kind,db in recipes:
   quiet=1-presence[None,:];lowbin=(1-local_presence)*(1-.8*presence[None,:]);gate=lowbin if kind=='floor' else (quiet if kind=='pause' else np.maximum(lowbin,quiet));gain=np.exp(-db*np.log(10)/20*gaussian_filter(gate,(.7,1.)));y=istft(B*gain,nperseg=512,noverlap=384)[1][:48000];y*=rms(b)/rms(y);y*=min(1.,.999/max(float(abs(y).max()),1e-12));assert np.isfinite(y).all();sf.write(R/'runs'/tag(kind,db)/n,y,16000,subtype='PCM_16')
 for kind,db in recipes:
  name=tag(kind,db);(R/'runs'/name/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':parents,'method':'Output minimum-statistics floor suppression and/or pause attenuation; 64ms future/past onset protection from two Noisy-only speech estimates','kind':kind,'maximum_attenuation_db':db,'fixed_global_recipe':True,'reference_gain_or_time_fitted':False,'hard_output_band_cut':False,'Noisy_derived_baseline_rms_preserved':True},indent=2));print(name,flush=True)
 root=R/'research_r77';root.mkdir(exist_ok=True);(root/'outputs_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used':False,'candidates':[tag(*r) for r in recipes]}))
if __name__=='__main__':main()
