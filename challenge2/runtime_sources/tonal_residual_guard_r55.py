"""Frozen-neural-residual concentration guard; no categories, file scores or labels."""
import sys
from pathlib import Path
import json,shutil
import numpy as np,soundfile as sf
from scipy.signal import stft
R=Path(__file__).resolve().parent
def main():
 base='r11_joint_r11';expert='r52_consensus_f50';front='r38_resolution_front115';parents=[base,expert,front,'r9_gap_exact'];metadata=[json.loads((R/'runs'/p/'inference_complete.json').read_text()) for p in parents];names=sorted(metadata[0]['input_files']);assert len(names)==164 and all(m['complete'] and not m['provided_clean_used_in_inference'] and set(m['input_files'])==set(names) for m in metadata);data=Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root']);floors=[0.,.25,.5];diagnostics=[]
 for floor in floors:
  out=R/'runs'/f'r55_tonal_f{int(floor*100)}';out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
 for n in names:
  waves=[sf.read(R/'runs'/p/n,dtype='float64') for p in parents];x,sr=sf.read(data/'validation/noisy'/n,dtype='float64');assert sr==16000 and x.shape==(48000,) and all(rs==sr and v.shape==x.shape for v,rs in waves);b,e,f,g=[v for v,rs in waves];noise=x-g;N=stft(noise,nperseg=512,noverlap=384)[2];P=abs(N)**2;freq=np.fft.rfftfreq(512,1/16000);mid=P[(freq>=350)&(freq<=6500)];energy=mid.sum(axis=0);concentration=np.partition(mid,-6,axis=0)[-6:].sum(axis=0)/(energy+1e-20);fraction=energy/(P.sum(axis=0)+1e-20);local=np.clip((concentration-.45)/.3,0,1)*np.clip((fraction-.4)/.4,0,1);gate=float((local*energy).sum()/(energy.sum()+1e-20))
  if np.mean(noise*noise)<1e-8*np.mean(x*x):gate=0.
  diagnostics.append({'file':n,'Noisy_template_tonality_guard':gate,'mean_concentration':float((concentration*energy).sum()/(energy.sum()+1e-20)),'source':'Noisy minus frozen public neural speech estimate; no reference scores or category metadata'})
  for floor in floors:
   weight=1-(1-floor)*gate;out=R/'runs'/f'r55_tonal_f{int(floor*100)}'/n
   if weight>=1.-1e-12:shutil.copyfile(R/'runs'/expert/n,out)
   else:
    y=b+weight*(e-b);y*=np.sqrt((np.mean(e*e)+1e-20)/(np.mean(y*y)+1e-20));y*=min(1.,.999/max(float(abs(y).max()),1e-12));assert y.shape==e.shape and np.isfinite(y).all();sf.write(out,y,16000,subtype='PCM_16')
 for floor in floors:
  tag=f'r55_tonal_f{int(floor*100)}';(R/'runs'/tag/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':parents,'method':'Conservative rollback of extra processing where Noisy-only neural residual has a few dominant mid-band frequencies; never remove output bands','spectrum_fft':512,'analysis_band_hz':[350,6500],'top_bins':6,'concentration_ramp':[.45,.75],'band_fraction_ramp':[.4,.8],'minimum_new_candidate_weight':floor,'fixed_global_recipe':True,'query_filename_noise_category_or_reference_metric_used_for_parameters':False,'Noisy_derived_baseline_rms_preserved':True,'reference_gain_or_time_fitted':False,'hard_output_band_cut':False},indent=2));print(tag,flush=True)
 root=R/'research_r55';root.mkdir(exist_ok=True);(root/'diagnostics.json').write_text(json.dumps(diagnostics,indent=2))
if __name__=='__main__':main()
