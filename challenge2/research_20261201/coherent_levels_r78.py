"""Bounded speech-band level restoration from an independent Noisy-only estimate.
No supplied reference waveform, gain statistic, or file score enters the rule.
Level restoration must not be described as additional noise cancellation.
"""
import sys
from pathlib import Path
import json,numpy as np,soundfile as sf
from scipy.signal import stft,istft
from scipy.ndimage import gaussian_filter1d
R=Path(__file__).resolve().parent
def main():
 parents=['r73_view_delta_envelope50','r74_broad_100','r74_broad_200'];guide='r11_student_native';ms=[json.loads((R/'runs'/p/'inference_complete.json').read_text()) for p in parents+[guide]];names=sorted(ms[0]['input_files']);assert len(names)==164 and all(m['complete'] and not m['provided_clean_used_in_inference'] and set(m['input_files'])==set(names) for m in ms);caps=[.25,.5,1.];rows=[]
 def tag(p,cap):return f'r78_coherent_{round(cap*100)}_'+p
 for p in parents:
  for cap in caps:
   out=R/'runs'/tag(p,cap);out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
 for n in names:
  g,gsr=sf.read(R/'runs'/guide/n,dtype='float64');assert gsr==16000 and g.shape==(48000,);G=stft(g,nperseg=512,noverlap=384)[2]
  for p in parents:
   b,sr=sf.read(R/'runs'/p/n,dtype='float64');assert sr==gsr and b.shape==g.shape;B=stft(b,nperseg=512,noverlap=384)[2];energy=(abs(B)**2).sum(axis=0);active=energy>=.01*energy.max();w=active[None,:];smooth=lambda x:gaussian_filter1d(x,12.);cross=smooth((w*G*B.conj()).sum(axis=1));pb=smooth((w*abs(B)**2).sum(axis=1));pg=smooth((w*abs(G)**2).sum(axis=1));coh=np.clip(abs(cross)**2/(pb*pg+1e-20),0,1);gate=np.clip((coh-.8)/.2,0,1);desired=np.log(np.maximum(cross.real/(pb+1e-20),1e-4))*gate;desired=gaussian_filter1d(desired,6.);rows.append({'file':n,'parent':p,'mean_coherence':float(coh.mean())})
   for cap in caps:
    bound=cap*np.log(10)/20;gain=np.exp(np.clip(desired,-bound,bound));y=istft(B*gain[:,None],nperseg=512,noverlap=384)[1][:48000];y*=min(1.,.999/max(float(abs(y).max()),1e-12));assert np.isfinite(y).all();sf.write(R/'runs'/tag(p,cap)/n,y,16000,subtype='PCM_16')
 for p in parents:
  for cap in caps:
   name=tag(p,cap);(R/'runs'/name/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':[p,guide],'method':'Coherence-gated broad-band speech-level restoration using native Noisy-only model prediction; estimate only in output-active frames','maximum_band_gain_change_db':cap,'true_reference_statistics_used':False,'reference_gain_or_time_fitted':False,'fixed_global_recipe':True,'hard_output_band_cut':False,'extra_noise_cancellation_claimed_for_gain':False},indent=2));print(name,flush=True)
 root=R/'research_r78';root.mkdir(exist_ok=True);(root/'outputs_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used':False,'candidates':[tag(p,c) for p in parents for c in caps],'diagnostics':rows}))
if __name__=='__main__':main()
