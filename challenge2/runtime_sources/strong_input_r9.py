"""More cancellation only for very reliable Noisy-derived noise matches.
Global threshold is .9; neither filenames nor reference scores select files.
"""
import sys
from pathlib import Path
import sys,json,shutil
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import numpy as np,soundfile as sf
from scipy.signal import stft,istft

def main():
 root=R/'noisy_only_cache/train_noise_bank_r9';probe=json.loads((root/'probe_coverage.json').read_text());cache=json.loads((root/'estimated_noise_coverage_complete.json').read_text());assert probe['complete'] and cache['complete'] and not probe['provided_clean_used'] and not cache['provided_clean_used'];source=R/'runs/r9coverage_trainbank_input85';meta=json.loads((source/'inference_complete.json').read_text());assert meta['complete'] and not meta['provided_clean_used_in_inference'];names=sorted(meta['input_files']);eligible={v['file'] for v in probe['rows'] if abs(v['matches'][0]['correlation'])>=.9};assert eligible<=set(cache['eligible_files'])
 data=Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root'])/'validation/noisy';out=R/'runs/r9strong_trainbank_input';out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists();enc=lambda z:stft(z,nperseg=512,noverlap=384)[2]
 for n in names:
  if n not in eligible:shutil.copyfile(source/n,out/n);continue
  x,sr=sf.read(data/n,dtype='float64');q,qsr=sf.read(root/'estimated_noise_coverage'/n,dtype='float64');g,gsr=sf.read(R/'runs/r9_gap_exact'/n,dtype='float64');assert sr==qsr==gsr==16000 and x.shape==q.shape==g.shape==(48000,);X,Q,G=[enc(z) for z in [x,q,g]];noise=1.35*Q;noise*=np.minimum(1.,.95*abs(X-G)/(abs(noise)+1e-15));y=istft(X-.95*noise,nperseg=512,noverlap=384)[1][:len(x)];y*=min(1.,.999/max(float(abs(y).max()),1e-12));assert y.shape==x.shape and np.isfinite(y).all();sf.write(out/n,y,sr,subtype='FLOAT')
 (out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'eligible_files':sorted(eligible),'parents':[source.name,'r9_gap_exact'],'method':'Stronger coherent-noise cancellation only at waveform correlation >= .9','noise_estimate_scale':1.35,'subtraction_fraction':.95,'complex_noise_magnitude_cap':'.95 times Noisy minus exact GAP estimate','unmatched_fallback':'Exact coverage-front-end input','kind':'Intermediate Noisy preconditioner, not final voice output','reference_gain_or_time_fitted':False,'fixed_global_recipe':True},indent=2));print(json.dumps({'strong_eligible':len(eligible),'all_files':len(names)}),flush=True)
if __name__=='__main__':main()
