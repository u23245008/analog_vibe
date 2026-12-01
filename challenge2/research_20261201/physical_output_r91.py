"""Evaluate the hybrid neural-reference canceller without a second neural pass.
The inference still uses pretrained speech models for query noise retrieval and
Train-Noisy reference separation. No supplied reference waveforms are used.
"""
import sys
from pathlib import Path
import json,shutil,numpy as np,soundfile as sf
R=Path(__file__).resolve().parent
def main():
 base='r73_view_delta_envelope50';bm=json.loads((R/'runs'/base/'inference_complete.json').read_text());assert bm['complete'] and not bm['provided_clean_used_in_inference'];names=sorted(bm['input_files']);assert len(names)==164;fronts={k:json.loads((R/'runs'/f'r82_{k}_front100/inference_complete.json').read_text()) for k in ['transfer','diverse']};assert all(m['complete'] and not m['provided_clean_used_in_inference'] and set(m['input_files'])==set(names) for m in fronts.values());data=Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root'])/'validation/noisy';recipes=[(kind,s,level) for kind in fronts for s in [1.,1.15,1.3] for level in [False,True]]
 def tag(k,s,l):return f'r91_physical_{k}_s{round(s*100)}_'+('rms' if l else 'native')
 for k,s,l in recipes:
  out=R/'runs'/tag(k,s,l);out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
 for n in names:
  x,sr=sf.read(data/n,dtype='float64');b,bsr=sf.read(R/'runs'/base/n,dtype='float64');assert sr==bsr==16000 and x.shape==b.shape==(48000,);noises={}
  for k in fronts:
   f,fsr=sf.read(R/'runs'/f'r82_{k}_front100'/n,dtype='float64');assert fsr==sr and f.shape==x.shape;noises[k]=x-f
  for k,s,level in recipes:
   out=R/'runs'/tag(k,s,level)/n
   if n not in fronts[k]['eligible_files']:shutil.copyfile(R/'runs'/base/n,out);continue
   y=x-s*noises[k]
   if level:y*=np.sqrt((np.mean(b*b)+1e-20)/(np.mean(y*y)+1e-20))
   y*=min(1.,.999/max(float(abs(y).max()),1e-12));assert np.isfinite(y).all();sf.write(out,y,16000,subtype='PCM_16')
 for k,s,level in recipes:
  name=tag(k,s,level);(R/'runs'/name/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':[base,f'r82_{k}_front100','r9_gap_exact'],'method':'Hybrid neural-guided independent-Noisy noise cancellation; keep observed speech without an additional predictive network; unchanged preferred neural output when no confident match','noise_cancellation_strength':s,'Noisy_derived_baseline_rms_preserved':level,'neural_models_used_for_noise_estimation_and_retrieval':True,'reference_gain_or_time_fitted':False,'fixed_global_recipe':True,'per_file_reference_metric_selection':False,'new_speech_generated':False,'hard_output_band_cut':False},indent=2))
 root=R/'research_r91';root.mkdir(exist_ok=True);(root/'outputs_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used':False,'candidates':[tag(*r) for r in recipes]}))
if __name__=='__main__':main()
