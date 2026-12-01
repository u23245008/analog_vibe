"""Fixed combinations of independent neural phase and secondary noise cleanup.
No real validation scores or provided reference waveforms enter generation.
"""
import sys
from pathlib import Path
import json,time,numpy as np,soundfile as sf
from scipy.signal import stft,istft
R=Path(__file__).resolve().parent
def main():
 deadline=time.time()+10800
 required=['r82_diverse_public','r94_ggvoice_public','r95_dpdf_wave25','r96_r95_dpdf_wave25_q125_level50','r96_r95_dpdf_wave25_q250_level50']
 while not all((R/'runs'/p/'inference_complete.json').exists() for p in required):
  assert time.time()<deadline;time.sleep(3)
 ms=[json.loads((R/'runs'/p/'inference_complete.json').read_text()) for p in required];names=sorted(ms[0]['input_files']);assert len(names)==164 and all(m['complete'] and not m['provided_clean_used_in_inference'] and set(m['input_files'])==set(names) for m in ms);cleanups={'plain':'r95_dpdf_wave25','q125':'r96_r95_dpdf_wave25_q125_level50','q250':'r96_r95_dpdf_wave25_q250_level50'};recipes=[(c,p,beta) for c in cleanups for p in ['original','refreshed','ensemble'] for beta in [.5,1.]]
 def tag(c,p,b):return f'r97_cleanup_{c}_{p}_p{round(b*100)}'
 for c,p,b in recipes:
  out=R/'runs'/tag(c,p,b);out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
 fft=768;hop=192
 for n in names:
  waves={p:sf.read(R/'runs'/p/n,dtype='float64') for p in required};assert all(sr==16000 and w.shape==(48000,) for w,sr in waves.values());E0,E1=[stft(waves[p][0],nperseg=fft,noverlap=fft-hop)[2] for p in required[:2]];phase_vectors={'original':E0/(abs(E0)+1e-20),'refreshed':E1/(abs(E1)+1e-20)};phase_vectors['ensemble']=phase_vectors['original']+phase_vectors['refreshed']
  for c,parent in cleanups.items():
   x=waves[parent][0];C=stft(x,nperseg=fft,noverlap=fft-hop)[2]
   for phase in ['original','refreshed','ensemble']:
    difference=np.angle(phase_vectors[phase]*C.conj())
    for beta in [.5,1.]:
     Z=abs(C)*np.exp(1j*(np.angle(C)+beta*difference));y=istft(Z,nperseg=fft,noverlap=fft-hop)[1][:48000];y*=np.sqrt((np.mean(x*x)+1e-20)/(np.mean(y*y)+1e-20));y*=min(1.,.999/max(float(abs(y).max()),1e-12));assert np.isfinite(y).all();sf.write(R/'runs'/tag(c,phase,beta)/n,y,16000,subtype='PCM_16')
 for c,phase,beta in recipes:
  name=tag(c,phase,beta);(R/'runs'/name/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':[cleanups[c]]+required[:2],'method':'Retain secondary-cleaned speech magnitude and Noisy-predicted level, with independent noise-preconditioned neural phase or circular phase consensus','phase_source':phase,'phase_weight':beta,'analysis_fft':fft,'analysis_hop':hop,'cleanup_output_rms_preserved':True,'reference_gain_or_time_fitted':False,'extra_noise_cancellation_claimed_for_inherited_native_level_change':False,'fixed_global_recipe':True,'per_file_reference_metric_selection':False,'hard_output_band_cut':False},indent=2))
 root=R/'research_r97';root.mkdir(exist_ok=True);(root/'outputs_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used':False,'candidates':[tag(*r) for r in recipes]}))
if __name__=='__main__':main()
