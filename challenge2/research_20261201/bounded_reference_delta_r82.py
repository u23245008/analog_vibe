"""Transfer a new reference estimator's neural change at matched Noisy-only level."""
import sys
from pathlib import Path
import argparse,json,numpy as np,soundfile as sf
from scipy.signal import stft,istft
from scipy.ndimage import gaussian_filter
R=Path(__file__).resolve().parent
def main():
 p=argparse.ArgumentParser();p.add_argument('--kind',choices=['debias','transfer','diverse'],required=True);a=p.parse_args();base='r73_view_delta_envelope50';new=f'r82_{a.kind}_public';old='r49_original';parents=[base,new,old];ms=[json.loads((R/'runs'/n/'inference_complete.json').read_text()) for n in parents];names=sorted(ms[0]['input_files']);assert len(names)==164 and all(m['complete'] and not m['provided_clean_used_in_inference'] and set(m['input_files'])==set(names) for m in ms);eligible=set(ms[1]['eligible_files']);recipes=[(mode,s) for mode in ['wave','envelope'] for s in [.1,.25,.5]]
 def tag(mode,s):return f'r82_{a.kind}_delta_{mode}{round(s*100)}'
 for mode,s in recipes:
  out=R/'runs'/tag(mode,s);out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
 for n in names:
  waves=[sf.read(R/'runs'/p/n,dtype='float64') for p in parents];assert all(sr==16000 and w.shape==(48000,) for w,sr in waves);b,v,o=[w for w,sr in waves];rms=lambda x:np.sqrt(np.mean(x*x)+1e-20);o=o*rms(b)/rms(o);v=v*rms(b)/rms(v);d=v-o if n in eligible else np.zeros_like(b);d*=min(1.,.08*rms(b)/rms(d));B,O,V=[stft(w,nperseg=400,noverlap=300)[2] for w in [b,o,v]];lr=gaussian_filter(np.log(abs(V)+1e-8)-np.log(abs(O)+1e-8),(.5,.5));bound=.75*np.log(10)/20;lr=np.clip(lr,-bound,bound) if n in eligible else np.zeros_like(lr)
  for mode,s in recipes:
   y=b+s*d if mode=='wave' else istft(B*np.exp(s*lr),nperseg=400,noverlap=300)[1][:48000];y*=rms(b)/rms(y);y*=min(1.,.999/max(float(abs(y).max()),1e-12));assert np.isfinite(y).all();sf.write(R/'runs'/tag(mode,s)/n,y,16000,subtype='PCM_16')
 for mode,s in recipes:
  name=tag(mode,s);(R/'runs'/name/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':parents,'method':'Level-matched old/new neural difference caused by Noisy-only reference estimator change; zero correction outside content eligibility','mode':mode,'strength':s,'maximum_wave_delta_RMS_fraction':.08,'maximum_envelope_delta_db':.75,'Noisy_derived_baseline_rms_preserved':True,'reference_gain_or_time_fitted':False,'fixed_global_recipe':True,'per_file_reference_metric_selection':False},indent=2));print(name,flush=True)
if __name__=='__main__':main()
