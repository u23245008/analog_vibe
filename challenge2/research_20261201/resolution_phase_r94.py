"""Full-band magnitude/phase recombination across analysis resolutions."""
import sys
from pathlib import Path
import json,shutil,numpy as np,soundfile as sf
from scipy.signal import stft,istft
R=Path(__file__).resolve().parent
def main():
 base='r73_view_delta_envelope50';parents=[base,'r94_ggvoice_public'];ms=[json.loads((R/'runs'/p/'inference_complete.json').read_text()) for p in parents];names=sorted(ms[0]['input_files']);assert len(names)==164 and all(m['complete'] and not m['provided_clean_used_in_inference'] and set(m['input_files'])==set(names) for m in ms);recipes=[(kind,fft) for kind in ['ggvoice'] for fft in [400,512,768,1024]]
 def tag(k,f):return f'r94_{k}_phase_n{f}'
 for k,f in recipes:
  out=R/'runs'/tag(k,f);out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
 for n in names:
  waves=[sf.read(R/'runs'/p/n,dtype='float64') for p in parents];assert all(sr==16000 and x.shape==(48000,) for x,sr in waves);b=waves[0][0];experts=dict(zip(['ggvoice'],[x for x,sr in waves[1:]]))
  for k,fft in recipes:
   e=experts[k];out=R/'runs'/tag(k,fft)/n
   if np.array_equal(b,e):shutil.copyfile(R/'runs'/base/n,out);continue
   hop=fft//4;B,E=[stft(v,nperseg=fft,noverlap=fft-hop)[2] for v in [b,e]];y=istft(abs(B)*np.exp(1j*np.angle(E)),nperseg=fft,noverlap=fft-hop)[1][:48000];y*=np.sqrt((np.mean(b*b)+1e-20)/(np.mean(y*y)+1e-20));y*=min(1.,.999/max(float(abs(y).max()),1e-12));assert np.isfinite(y).all();sf.write(out,y,16000,subtype='PCM_16')
 for k,fft in recipes:
  name=tag(k,fft);(R/'runs'/name/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':[base,f'r94_{k}_public'],'method':'Keep preferred magnitude; use phase of the noise-preconditioned model; full output bandwidth retained','analysis_fft':fft,'analysis_hop':fft//4,'phase_weight':1.,'Noisy_derived_baseline_rms_preserved':True,'reference_gain_or_time_fitted':False,'fixed_global_recipe':True,'per_file_reference_metric_selection':False,'hard_output_band_cut':False},indent=2))
 root=R/'research_r94';root.mkdir(exist_ok=True);previous=root/'outputs_complete.json'
 if previous.exists():(root/'reference_outputs_complete.json').write_bytes(previous.read_bytes())
 previous.write_text(json.dumps({'complete':True,'provided_clean_used':False,'candidates':[tag(*r) for r in recipes]}))
if __name__=='__main__':main()
