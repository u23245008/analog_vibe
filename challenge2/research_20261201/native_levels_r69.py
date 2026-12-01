"""Restore bounded native model speech level, using Noisy-only estimates."""
import sys
from pathlib import Path
import json,hashlib
import numpy as np,soundfile as sf
R=Path(__file__).resolve().parent
def main():
 base='r59_conservative_75';native='r11_student_native';parents=[base,'r61_context_delta_envelope25','r64_neural_delta_wave25','r65_bandnet_delta_wave50','r65_bandnet'];ms={n:json.loads((R/'runs'/n/'inference_complete.json').read_text()) for n in parents+[native]};names=sorted(ms[base]['input_files']);assert len(names)==164 and all(m['complete'] and not m['provided_clean_used_in_inference'] and set(m['input_files'])==set(names) for m in ms.values());caps=[.5,1.];diags=[]
 def tag(p,cap):return f'r69_level{int(cap*100)}_'+p
 for p in parents:
  for cap in caps:
   out=R/'runs'/tag(p,cap);out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
 for n in names:
  b,sr=sf.read(R/'runs'/base/n,dtype='float64');v,vsr=sf.read(R/'runs'/native/n,dtype='float64');assert sr==vsr==16000 and b.shape==v.shape==(48000,);ratio=float(np.sqrt((np.mean(v*v)+1e-20)/(np.mean(b*b)+1e-20)));diags.append({'file':n,'native_model_to_preferred_rms_ratio':ratio,'provided_clean_or_true_speech_level_used':False})
  for p in parents:
   x,xsr=sf.read(R/'runs'/p/n,dtype='float64');assert xsr==sr and x.shape==b.shape
   for cap in caps:
    gain=min(max(ratio,1.),10**(cap/20));gain=min(gain,.999/max(float(abs(x).max()),1e-12));assert gain>=1.-1e-4;y=x*gain;assert np.isfinite(y).all();sf.write(R/'runs'/tag(p,cap)/n,y,sr,subtype='PCM_16')
 for p in parents:
  for cap in caps:
   name=tag(p,cap);(R/'runs'/name/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':[p,base,native],'method':'Bounded raise-only speech-level restoration from native prediction of the audited Train-Noisy-only R11 model; identical reference-level rule for every candidate and file','maximum_level_increase_db':cap,'same_gain_rule_every_file':True,'true_reference_waveform_level_or_score_used_to_fit_gain':False,'Noisy_model_speech_level_matching':True,'reference_gain_or_time_fitted':False,'extra_noise_cancellation_claimed_for_level_change':False,'source_model_sha256':ms[native]['checkpoint_sha256'],'per_sample_hard_clipping':False},indent=2));print(name,flush=True)
 root=R/'research_r69';root.mkdir(exist_ok=True);(root/'Noisy_only_level_diagnostics.json').write_text(json.dumps({'complete':True,'provided_clean_used':False,'validation_reference_statistics_used_for_parameters':False,'rows':diags},indent=2))
if __name__=='__main__':main()
