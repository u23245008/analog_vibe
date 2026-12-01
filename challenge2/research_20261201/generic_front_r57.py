"""Fresh content-only reference retrieval for every input; no query match cache."""
import sys
from reference_engine_r42 import R,NoisyReferenceEngine
from pathlib import Path
import json,time,hashlib,shutil
import numpy as np,soundfile as sf
def main():
 data=Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root']);bank=R/'noisy_only_cache/train_noise_bank_r9';bm=json.loads((bank/'complete.json').read_text());assert bm['complete'] and not bm['provided_clean_used'] and not bm['validation_audio_used_for_bank_construction'];base='r40_loco_delta_envelope50';m=json.loads((R/'runs'/base/'inference_complete.json').read_text());names=sorted(m['input_files']);assert m['complete'] and not m['provided_clean_used_in_inference'] and len(names)==164;tag='r57_generic_front115';out=R/'runs'/tag;out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists();engine=NoisyReferenceEngine(data/'train/noisy',bank/'residuals',bm['input_files'],fft_size=1024);eligible=[];rows=[];started=time.time();scale_check=None
 for i,n in enumerate(names):
  x,sr=sf.read(data/'validation/noisy'/n,dtype='float64');g,gsr=sf.read(R/'runs/r9_gap_exact'/n,dtype='float64');assert sr==gsr==16000 and x.shape==g.shape==(48000,);y,info=engine.precondition(x,g,strength=1.15);assert y.shape==x.shape and np.isfinite(y).all()
  if info['eligible']:
   eligible.append(n);sf.write(out/n,y,16000,subtype='FLOAT')
   if scale_check is None:
    scaled,si=engine.precondition(.7*x,.7*g,strength=1.15);relative=float(np.sqrt(np.mean((scaled-.7*y)**2)/(np.mean((.7*y)**2)+1e-20)));scale_check={'factor':.7,'eligible_preserved':si['eligible'],'relative_output_rms_difference':relative,'reference_or_label_used':False};assert si['eligible'] and relative<1e-3
  else:shutil.copyfile(data/'validation/noisy'/n,out/n)
  rows.append({'file':n,'query_noisy_sha256':hashlib.file_digest((data/'validation/noisy'/n).open('rb'),'sha256').hexdigest(),**info})
  if (i+1)%16==0 or i+1==164:print(json.dumps({'fresh_generic_queries':i+1,'eligible':len(eligible),'seconds':time.time()-started}),flush=True)
 (out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'eligible_files':eligible,'parents':['r9_gap_exact'],'method':'Fresh full-bank Noisy residual correlation, unique reference speakers, speech-coherence rejection, split-reference uncertainty; 64ms STFT / 8ms hop','query_filename_or_category_used_for_parameters':False,'previous_validation_query_matches_loaded':False,'Train_NoIsy_references':len(bm['input_files']),'fixed_global_recipe':True,'reference_gain_or_time_fitted':False,'scale_consistency_check':scale_check,'seconds':time.time()-started},indent=2));root=R/'research_r57';root.mkdir(exist_ok=True);(root/'diagnostics.json').write_text(json.dumps({'complete':True,'provided_clean_used':False,'rows':rows,'scale_check':scale_check},indent=2))
if __name__=='__main__':main()
