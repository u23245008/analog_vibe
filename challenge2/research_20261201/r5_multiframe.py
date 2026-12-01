"""Bounded multi-frame Wiener prototype, using two Noisy-derived estimates.
This is an independent research filter, not a claim to reproduce a published NN.
Residual covariance includes model disagreement, not an oracle noise waveform.
"""
import sys
from pathlib import Path
import sys,json
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import numpy as np,soundfile as sf
from scipy.signal import stft,istft
def main():
 parents=['r4_review_context_delta_envelope100','r4_loco_tta'];meta=[json.loads((R/'runs'/p/'inference_complete.json').read_text()) for p in parents]
 names=sorted(meta[0]['input_files']);assert len(names)==164 and all(m['complete'] and m['provided_clean_used_in_inference'] is False and set(m['input_files'])==set(names) for m in meta)
 recipes=[(L,mu,alpha) for L in [3,5] for mu in [.1,.5,1.] for alpha in [.25,.5]]
 def tag(r):return f'r5_mfw_L{r[0]}_m{int(r[1]*100)}_a{int(r[2]*100)}'
 recipes=[r for r in recipes if not (R/'runs'/tag(r)/'inference_complete.json').exists()]
 for r in recipes:(R/'runs'/tag(r)).mkdir(exist_ok=True)
 for name in names:
  b,sr=sf.read(R/'runs'/parents[0]/name,dtype='float32');e,esr=sf.read(R/'runs'/parents[1]/name,dtype='float32');assert sr==esr==16000 and b.shape==e.shape
  B=stft(b,nperseg=400,noverlap=300)[2].astype('complex128');E=stft(e,nperseg=400,noverlap=300)[2].astype('complex128')
  for L in sorted({r[0] for r in recipes}):
   stack=lambda s:np.lib.stride_tricks.sliding_window_view(np.pad(s,((0,0),(L//2,L//2)),mode='reflect'),L,axis=1)
   bv=stack(B);ev=stack(E);nv=bv-ev
   cov=lambda v:np.einsum('fti,ftj->fij',v,v.conj())/v.shape[1]
   Rs=cov(ev);Rn=cov(nv);load=np.maximum(np.trace(Rs+Rn,axis1=1,axis2=2).real/L*1e-4,1e-12)
   for mu in sorted({r[1] for r in recipes if r[0]==L}):
    w=np.linalg.solve(Rs+mu*Rn+load[:,None,None]*np.eye(L),Rs[:,:,L//2,None])[:,:,0]
    estimate=np.einsum('fi,fti->ft',w.conj(),bv)
    delta=estimate-B;delta*=np.minimum(1.,.25*np.abs(B)/(np.abs(delta)+1e-12))
    for r in [r for r in recipes if r[:2]==(L,mu)]:
     y=istft(B+r[2]*delta,nperseg=400,noverlap=300)[1][:len(b)]
     y*=np.sqrt((np.mean(b.astype(np.float64)**2)+1e-20)/(np.mean(y.astype(np.float64)**2)+1e-20));y*=min(1.,.999/max(float(np.abs(y).max()),1e-12))
     assert y.shape==b.shape and np.isfinite(y).all();sf.write(R/'runs'/tag(r)/name,y,sr,subtype='PCM_16')
 for r in recipes:
  (R/'runs'/tag(r)/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':parents,'neighbor_frames':r[0],'residual_covariance_weight':r[1],'output_change_strength':r[2],'method':'Bounded multi-frame Wiener with utterance-average Noisy-derived covariance','residual_source':'baseline minus external Noisy-derived expert, not true noise','max_complex_change_fraction_before_blending':.25,'Noisy_derived_baseline_rms_preserved':True,'fixed_global_recipe':True,'reference_gain_or_time_fitted':False},indent=2));print(tag(r),flush=True)
if __name__=='__main__':main()
