"""Fullband-preserving TSE fusions with fixed or Noisy-SNR adaptive weights.
Real PESQ/SNR labels and reference audio are never accessed during generation.
"""
import sys
from pathlib import Path
import sys,json
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import numpy as np,soundfile as sf
from scipy.signal import stft,istft
def main():
 expert='r5_usef_fullband';em=json.loads((R/'runs'/expert/'inference_complete.json').read_text());assert em['complete'] and em['provided_clean_used_in_inference'] is False;names=sorted(em['input_files']);assert len(names)==164
 cache=np.load(R/'noisy_only_cache/usef_references_r5/embeddings_and_noisy_scores.npz');estimated=dict(zip(cache['names'].tolist(),cache['snr_proxy'].tolist()))
 for label,parent in [('base','r4_review_context_delta_envelope100'),('best','r5_final_merge_envelope100')]:
  meta=json.loads((R/'runs'/parent/'inference_complete.json').read_text());assert meta['complete'] and meta['provided_clean_used_in_inference'] is False and set(meta['input_files'])==set(names)
  recipes=[('wave',s) for s in [.1,.25,.5]]+[('magnitude',s) for s in [.1,.25]]+[('adaptive',s) for s in [.25,.5]]
  def tag(r):return f'r5_tse_{label}_{r[0]}{int(r[1]*100)}'
  for r in recipes:(R/'runs'/tag(r)).mkdir(exist_ok=True);assert not (R/'runs'/tag(r)/'inference_complete.json').exists()
  for name in names:
   b,sr=sf.read(R/'runs'/parent/name,dtype='float32');e,esr=sf.read(R/'runs'/expert/name,dtype='float32');assert sr==esr==16000 and b.shape==e.shape
   freq,_,B=stft(b,fs=sr,nperseg=400,noverlap=300);E=stft(e,fs=sr,nperseg=400,noverlap=300)[2]
   u=np.clip((freq-3200.)/800.,0.,1.);low=(.5+.5*np.cos(np.pi*u))[:,None]
   for r in recipes:
    mode,s=r;strength=s*(np.clip((15.-estimated[name])/12.,0.,1.) if mode=='adaptive' else 1.);alpha=strength*low
    if mode=='magnitude':Z=np.sqrt((1.-alpha)*np.abs(B)**2+alpha*np.abs(E)**2)*np.exp(1j*np.angle(B))
    else:Z=(1.-alpha)*B+alpha*E
    y=istft(Z,fs=sr,nperseg=400,noverlap=300)[1][:len(b)]
    y*=np.sqrt((np.mean(b.astype(np.float64)**2)+1e-20)/(np.mean(y.astype(np.float64)**2)+1e-20));y*=min(1.,.999/max(float(np.abs(y).max()),1e-12))
    assert y.shape==b.shape and np.isfinite(y).all();sf.write(R/'runs'/tag(r)/name,y,sr,subtype='PCM_16')
  for r in recipes:
   (R/'runs'/tag(r)/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':[parent,expert],'mode':r[0],'strength':r[1],'blend_transition_hz':[3200,4000],'upper_band_unchanged_before_global_rms':True,'Noisy_derived_baseline_rms_preserved':True,'adaptive_weight':'strength*clip((15-Noisy-only estimated SNR)/12,0,1)' if r[0]=='adaptive' else None,'weight_feature_is_NOT_real_SNR':True,'true_evaluation_metric_labels_accessed':False,'fixed_global_recipe':True,'reference_gain_or_time_fitted':False},indent=2));print(tag(r),flush=True)
if __name__=='__main__':main()
