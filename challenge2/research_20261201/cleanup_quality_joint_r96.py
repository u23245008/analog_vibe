"""Combine weak neural cleanup, bounded learned gain and Noisy-native level.
Provided reference audio and real score labels never enter generation.
"""
import sys
from pathlib import Path
import json,time,numpy as np,soundfile as sf
from scipy.signal import stft,istft
from scipy.ndimage import gaussian_filter
R=Path(__file__).resolve().parent
def main():
 deadline=time.time()+7200
 while not (R/'research_r95/outputs_complete.json').exists():
  assert time.time()<deadline;time.sleep(3)
 baseline='r73_view_delta_envelope50';noise_parents=['r95_dpdf_wave12','r95_dpdf_wave25','r95_dpdf_envelope50'];other=[baseline,'r59_conservative_75','r65_bandnet','r11_student_native'];parents=noise_parents+other;ms=[json.loads((R/'runs'/p/'inference_complete.json').read_text()) for p in parents];names=sorted(ms[0]['input_files']);assert len(names)==164 and all(m['complete'] and not m['provided_clean_used_in_inference'] and set(m['input_files'])==set(names) for m in ms);recipes=[(p,q,level) for p in noise_parents for q,level in [(0.,.5),(.125,0.),(.125,.5),(.25,.5)]]
 def tag(p,q,l):return f'r96_{p}_q{round(q*1000)}_level{round(l*100)}'
 for p,q,l in recipes:
  out=R/'runs'/tag(p,q,l);out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
 for n in names:
  waves={p:sf.read(R/'runs'/p/n,dtype='float64') for p in parents};assert all(sr==16000 and w.shape==(48000,) for w,sr in waves.values());b=waves[baseline][0];old=waves['r59_conservative_75'][0];quality=waves['r65_bandnet'][0];native=waves['r11_student_native'][0];O,Q=[stft(w,nperseg=512,noverlap=384)[2] for w in [old,quality]];lr=gaussian_filter(np.log(abs(Q)+1e-8)-np.log(abs(O)+1e-8),(.5,.5));lr=np.clip(lr,-np.log(10)/20,np.log(10)/20);rms=lambda w:np.sqrt(np.mean(w*w)+1e-20);ratio=max(float(rms(native)/rms(b)),1.)
  for p,q,level in recipes:
   c=waves[p][0]
   if q:
    C=stft(c,nperseg=512,noverlap=384)[2];y=istft(C*np.exp(q*lr),nperseg=512,noverlap=384)[1][:48000];y*=rms(c)/rms(y)
   else:y=c.copy()
   y*=min(ratio,10**(level/20));y*=min(1.,.999/max(float(abs(y).max()),1e-12));assert np.isfinite(y).all();sf.write(R/'runs'/tag(p,q,level)/n,y,16000,subtype='PCM_16')
 for p,q,level in recipes:
  name=tag(p,q,level);(R/'runs'/name/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':[p]+other,'method':'Weak secondary neural cleanup plus bounded Train-Noisy-learned spectral gain and optional native Noisy-model speech-level restoration','maximum_added_spectral_change_db':q,'maximum_added_native_level_restoration_db':level,'native_level_guide':'Audited Noisy-only R11 native output; no true reference amplitude used','extra_noise_cancellation_claimed_for_level_change':False,'reference_gain_or_time_fitted':False,'fixed_global_recipe':True,'per_file_reference_metric_selection':False,'hard_output_band_cut':False},indent=2))
 root=R/'research_r96';root.mkdir(exist_ok=True);(root/'outputs_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used':False,'candidates':[tag(*r) for r in recipes]}))
if __name__=='__main__':main()
