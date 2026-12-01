"""Use a better noise-preconditioned model's phase where speech estimates agree."""
import sys
from pathlib import Path
import json,shutil,numpy as np,soundfile as sf
from scipy.signal import stft,istft
from scipy.ndimage import gaussian_filter
R=Path(__file__).resolve().parent
def main():
 base='r73_view_delta_envelope50';expert='r82_transfer_public';parents=[base,expert];ms=[json.loads((R/'runs'/p/'inference_complete.json').read_text()) for p in parents];names=sorted(ms[0]['input_files']);assert len(names)==164 and all(m['complete'] and not m['provided_clean_used_in_inference'] and set(m['input_files'])==set(names) for m in ms);recipes=[(alpha,beta) for alpha in [0.,.1] for beta in [.5,1.]]
 def tag(a,b):return f'r89_coherent_phase_a{round(a*100)}_p{round(b*100)}'
 for a,b in recipes:
  out=R/'runs'/tag(a,b);out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
 for n in names:
  b,sr=sf.read(R/'runs'/base/n,dtype='float64');e,esr=sf.read(R/'runs'/expert/n,dtype='float64');assert sr==esr==16000 and b.shape==e.shape==(48000,)
  if np.array_equal(b,e):
   for a,p in recipes:shutil.copyfile(R/'runs'/base/n,R/'runs'/tag(a,p)/n)
   continue
  B,E=[stft(v,nperseg=400,noverlap=300)[2] for v in [b,e]];sm=lambda v:gaussian_filter(v,(1.,2.));cross=B*E.conj();coh=np.clip(abs(sm(cross.real)+1j*sm(cross.imag))**2/(sm(abs(B)**2)*sm(abs(E)**2)+1e-20),0,1);gate=np.clip((coh-.3)/.7,0,1)*np.clip(abs(E)/(abs(B)+1e-12),0,1);phase_difference=np.clip(np.angle(E*B.conj()),-np.pi/6,np.pi/6)
  for alpha,beta in recipes:
   mag=np.sqrt((1-alpha)*abs(B)**2+alpha*abs(E)**2);Z=mag*np.exp(1j*(np.angle(B)+beta*gate*phase_difference));y=istft(Z,nperseg=400,noverlap=300)[1][:48000];y*=np.sqrt((np.mean(b*b)+1e-20)/(np.mean(y*y)+1e-20));y*=min(1.,.999/max(float(abs(y).max()),1e-12));assert np.isfinite(y).all();sf.write(R/'runs'/tag(alpha,beta)/n,y,16000,subtype='PCM_16')
 for alpha,beta in recipes:
  name=tag(alpha,beta);(R/'runs'/name/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':parents,'method':'Bounded phase-only or weak-power fusion with coherence and speech-magnitude support; preserve uncertain baseline phonemes','magnitude_power_weight':alpha,'maximum_phase_weight':beta,'maximum_phase_change_degrees':30,'reference_gain_or_time_fitted':False,'Noisy_derived_baseline_rms_preserved':True,'fixed_global_recipe':True,'per_file_reference_metric_selection':False},indent=2))
 root=R/'research_r89';root.mkdir(exist_ok=True);(root/'outputs_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used':False,'candidates':[tag(*r) for r in recipes]}))
if __name__=='__main__':main()
