"""Bounded two-estimate spectral extrapolation, no reference information."""
import sys
from pathlib import Path
import json,shutil,numpy as np,soundfile as sf
from scipy.signal import stft,istft
from scipy.ndimage import gaussian_filter
R=Path(__file__).resolve().parent
def main():
 parents=['r73_view_delta_envelope50','r82_transfer_public'];ms=[json.loads((R/'runs'/p/'inference_complete.json').read_text()) for p in parents];names=sorted(ms[0]['input_files']);assert len(names)==164 and all(m['complete'] and not m['provided_clean_used_in_inference'] and set(m['input_files'])==set(names) for m in ms);recipes=[(1.1,0.),(1.25,0.),(1.5,0.),(1.,.1),(1.,.25),(1.,.5),(1.1,.25),(1.25,.25)]
 def tag(p,m):return f'r90_phase{round(p*100)}_mag{round(m*100)}'
 for p,m in recipes:
  out=R/'runs'/tag(p,m);out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
 for n in names:
  b,sr=sf.read(R/'runs'/parents[0]/n,dtype='float64');e,esr=sf.read(R/'runs'/parents[1]/n,dtype='float64');assert sr==esr==16000 and b.shape==e.shape==(48000,)
  if np.array_equal(b,e):
   for p,m in recipes:shutil.copyfile(R/'runs'/parents[0]/n,R/'runs'/tag(p,m)/n)
   continue
  B,E=[stft(v,nperseg=400,noverlap=300)[2] for v in [b,e]];pd=np.angle(E*B.conj());lr=gaussian_filter(np.log(abs(B)+1e-8)-np.log(abs(E)+1e-8),(.5,.5));lr=np.clip(lr,-np.log(10)/20,np.log(10)/20)
  for phase,magnitude in recipes:
   Z=abs(B)*np.exp(magnitude*lr)*np.exp(1j*(np.angle(B)+phase*pd));y=istft(Z,nperseg=400,noverlap=300)[1][:48000];y*=np.sqrt((np.mean(b*b)+1e-20)/(np.mean(y*y)+1e-20));y*=min(1.,.999/max(float(abs(y).max()),1e-12));assert np.isfinite(y).all();sf.write(R/'runs'/tag(phase,magnitude)/n,y,16000,subtype='PCM_16')
 for phase,magnitude in recipes:
  name=tag(phase,magnitude);(R/'runs'/name/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':parents,'method':'Same Noisy-derived magnitude with optional weak extrapolation away from over-smoothed expert; phase interpolation/extrapolation between two model outputs','phase_extrapolation_weight':phase,'magnitude_extrapolation_exponent':magnitude,'magnitude_change_bound_db':magnitude,'Noisy_derived_baseline_rms_preserved':True,'reference_gain_or_time_fitted':False,'fixed_global_recipe':True,'per_file_reference_metric_selection':False,'hard_output_band_cut':False},indent=2))
 root=R/'research_r90';root.mkdir(exist_ok=True);(root/'outputs_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used':False,'candidates':[tag(*r) for r in recipes]}))
if __name__=='__main__':main()
