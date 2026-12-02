"""Combine only completed Noisy-derived changes with bounded global strengths."""
import sys
from pathlib import Path
import json
import numpy as np,soundfile as sf
from scipy.signal import stft,istft
from scipy.ndimage import gaussian_filter
R=Path(__file__).resolve().parent
def main():
 parents=['r55_tonal_f50','r49_agc_delta_wave25','r38_resolution_fusion_a10_p50','r56_polarity_delta_envelope25','r40_loco_delta_envelope50'];metadata=[json.loads((R/'runs'/p/'inference_complete.json').read_text()) for p in parents];names=sorted(metadata[0]['input_files']);assert len(names)==164 and all(m['complete'] and not m['provided_clean_used_in_inference'] and set(m['input_files'])==set(names) for m in metadata);recipes=[('wave',a,p) for a in [.5,1.] for p in [.5,1.]]+[('envelope',1.,p) for p in [.5,1.]]
 def tag(mode,a,p):return f'r58_joint_{mode}_a{int(a*100)}_p{int(p*100)}'
 for mode,a,p in recipes:
  out=R/'runs'/tag(mode,a,p);out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
 for n in names:
  waves=[sf.read(R/'runs'/p/n,dtype='float64') for p in parents];assert all(sr==16000 and x.shape==(48000,) for x,sr in waves);b,aa,ao,pp,po=[x for x,sr in waves];rms=lambda x:np.sqrt(np.mean(x*x)+1e-20);B,A,AO,P,PO=[stft(x,nperseg=400,noverlap=300)[2] for x in [b,aa,ao,pp,po]];la=gaussian_filter(np.log(abs(A)+1e-8)-np.log(abs(AO)+1e-8),(.5,.5));lp=gaussian_filter(np.log(abs(P)+1e-8)-np.log(abs(PO)+1e-8),(.5,.5));bound=.5*np.log(10)/20
  for mode,a,p in recipes:
   if mode=='wave':
    d=a*(aa-ao)+p*(pp-po);d*=min(1.,.05*rms(b)/rms(d));y=b+d
   else:y=istft(B*np.exp(np.clip(a*la+p*lp,-bound,bound)),nperseg=400,noverlap=300)[1][:48000]
   y*=rms(b)/rms(y);y*=min(1.,.999/max(float(abs(y).max()),1e-12));assert y.shape==b.shape and np.isfinite(y).all();sf.write(R/'runs'/tag(mode,a,p)/n,y,16000,subtype='PCM_16')
 for mode,a,p in recipes:
  name=tag(mode,a,p);(R/'runs'/name/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':parents,'human_preferred_reference':'r40_loco_delta_envelope50','method':'Combine fixed weak input-level and sign-symmetry changes on the Noisy-only tonal-protected candidate','mode':mode,'AGC_delta_weight':a,'polarity_delta_weight':p,'maximum_extra_wave_change_rms_fraction':.05,'maximum_envelope_change_db':.5,'fixed_global_recipe':True,'per_file_metric_oracle_used':False,'Noisy_derived_baseline_rms_preserved':True,'reference_gain_or_time_fitted':False,'hard_output_band_cut':False},indent=2));print(name,flush=True)
 root=R/'research_r58';root.mkdir(exist_ok=True);(root/'outputs_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used':False,'files_each':164,'candidates':[tag(*r) for r in recipes]}))
if __name__=='__main__':main()
