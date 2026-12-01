"""Same Noisy-model speech-level matching with a slightly larger fixed ceiling.
Provided Clean amplitude, SNR labels, PESQ labels or time alignment are not used.
"""
import sys
from pathlib import Path
import json,numpy as np,soundfile as sf
R=Path(__file__).resolve().parent
def main():
 parent='r97_cleanup_q250_refreshed_p100';baseline='r73_view_delta_envelope50';native='r11_student_native';parents=[parent,baseline,native];ms=[json.loads((R/'runs'/p/'inference_complete.json').read_text()) for p in parents];names=sorted(ms[0]['input_files']);assert len(names)==164 and all(m['complete'] and not m['provided_clean_used_in_inference'] and set(m['input_files'])==set(names) for m in ms);caps=[.75,1.,1.5];rows=[]
 def tag(c):return f'r99_native_ceiling{round(c*100)}'
 for cap in caps:
  out=R/'runs'/tag(cap);out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
 for n in names:
  waves=[sf.read(R/'runs'/p/n,dtype='float64') for p in parents];assert all(sr==16000 and x.shape==(48000,) for x,sr in waves);x,b,v=[w for w,sr in waves];rms=lambda a:np.sqrt(np.mean(a*a)+1e-20);ratio=max(float(rms(v)/rms(b)),1.);old=min(ratio,10**(.5/20));rows.append({'file':n,'Noisy_native_to_baseline_rms_ratio':ratio,'inherited_gain_ceiling_db':.5})
  for cap in caps:
   gain=min(ratio,10**(cap/20))/old;y=x*gain;y*=min(1.,.999/max(float(abs(y).max()),1e-12));assert np.isfinite(y).all();sf.write(R/'runs'/tag(cap)/n,y,16000,subtype='PCM_16')
 for cap in caps:
  name=tag(cap);(R/'runs'/name/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':parents,'method':'Raise-only level matching to audited Noisy-native speech estimate; extend inherited 0.5dB ceiling without overshooting the Noisy-model predicted level','maximum_added_level_relative_to_baseline_db':cap,'inherited_level_ceiling_db':.5,'native_speech_checkpoint_sha256':ms[2]['checkpoint_sha256'],'provided_reference_waveform_or_amplitude_used':False,'reference_gain_or_time_fitted':False,'true_reference_score_used_for_per_file_gain':False,'fixed_global_recipe':True,'extra_noise_cancellation_claimed_for_level_restoration':False,'per_sample_hard_clipping':False},indent=2))
 root=R/'research_r99';root.mkdir(exist_ok=True);(root/'outputs_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used':False,'candidates':[tag(c) for c in caps],'rows':rows}))
if __name__=='__main__':main()
