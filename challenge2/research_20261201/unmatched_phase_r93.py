"""Preserve preferred magnitudes, test independent phase on unmatched Noisy only."""
import sys
from pathlib import Path
import json,shutil,numpy as np,soundfile as sf
from scipy.signal import stft,istft
R=Path(__file__).resolve().parent
def main():
 base='r73_view_delta_envelope50';experts={'gap':'r9_gap_exact','student':'r60_student_native','loco':'r4_loco_dns'};parents=[base]+list(experts.values());ms=[json.loads((R/'runs'/p/'inference_complete.json').read_text()) for p in parents];names=sorted(ms[0]['input_files']);assert len(names)==164 and all(m['complete'] and not m['provided_clean_used_in_inference'] and set(m['input_files'])==set(names) for m in ms);fm=json.loads((R/'runs/r82_diverse_front100/inference_complete.json').read_text());assert fm['complete'] and not fm['provided_clean_used_in_inference'];matched=set(fm['eligible_files']);recipes=[(k,fft) for k in experts for fft in [400,768,1024]]
 def tag(k,f):return f'r93_unmatched_{k}_phase_n{f}'
 for k,f in recipes:
  out=R/'runs'/tag(k,f);out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
 for n in names:
  if n in matched:
   for k,f in recipes:shutil.copyfile(R/'runs'/base/n,R/'runs'/tag(k,f)/n)
   continue
  b,sr=sf.read(R/'runs'/base/n,dtype='float64');assert sr==16000 and b.shape==(48000,);waves={k:sf.read(R/'runs'/p/n,dtype='float64') for k,p in experts.items()};assert all(s==sr and w.shape==b.shape for w,s in waves.values())
  for k,fft in recipes:
   hop=fft//4;B,E=[stft(v,nperseg=fft,noverlap=fft-hop)[2] for v in [b,waves[k][0]]];y=istft(abs(B)*np.exp(1j*np.angle(E)),nperseg=fft,noverlap=fft-hop)[1][:48000];y*=np.sqrt((np.mean(b*b)+1e-20)/(np.mean(y*y)+1e-20));y*=min(1.,.999/max(float(abs(y).max()),1e-12));assert np.isfinite(y).all();sf.write(R/'runs'/tag(k,fft)/n,y,16000,subtype='PCM_16')
 for k,fft in recipes:
  name=tag(k,fft);(R/'runs'/name/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'eligible_files':sorted(set(names)-matched),'parents':[base,experts[k],'r82_diverse_front100'],'method':'Use independent neural estimate phase only when Noisy has no confident independent noise match; preferred magnitude and full bandwidth preserved','analysis_fft':fft,'analysis_hop':fft//4,'phase_weight':1.,'Noisy_derived_baseline_rms_preserved':True,'reference_gain_or_time_fitted':False,'fixed_global_recipe':True,'per_file_reference_metric_selection':False,'hard_output_band_cut':False,'student_training_source':'Existing Train Noisy and Noisy-derived teacher estimates only' if k=='student' else None},indent=2))
 root=R/'research_r93';root.mkdir(exist_ok=True);(root/'outputs_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used':False,'candidates':[tag(*r) for r in recipes]}))
if __name__=='__main__':main()
