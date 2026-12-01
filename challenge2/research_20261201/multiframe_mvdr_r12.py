"""Neural-estimate-guided time-varying single-channel multi-frame MVDR.
Inspired by Tammen and Doclo (2021/2023), not their supervised implementation.
Covariance/steering use only Noisy and the frozen denoised baseline.
"""
import sys
from pathlib import Path
import sys,json,time
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import numpy as np,soundfile as sf
from scipy.signal import stft,istft
from scipy.ndimage import gaussian_filter1d

def main():
 base='r11_joint_r11';meta=json.loads((R/'runs'/base/'inference_complete.json').read_text());names=sorted(meta['input_files']);assert len(names)==164 and meta['complete'] and not meta['provided_clean_used_in_inference'];data=Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root'])/'validation/noisy';recipes=[(L,a) for L in [3,5] for a in [.25,.5,1.]];tag=lambda r:'r12_mvdr_L'+str(r[0])+'_a'+str(int(r[1]*100))
 for recipe in recipes:
  out=R/'runs'/tag(recipe);out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
 started=time.time();diagnostics=[];smooth=lambda z:gaussian_filter1d(z.real,6.,axis=1,mode='reflect')+1j*gaussian_filter1d(z.imag,6.,axis=1,mode='reflect')
 for count,name in enumerate(names):
  x,sr=sf.read(data/name,dtype='float64');b,bsr=sf.read(R/'runs'/base/name,dtype='float64');assert sr==bsr==16000 and x.shape==b.shape==(48000,);X,B=[stft(z,nperseg=400,noverlap=240)[2] for z in [x,b]];N=X-B;rms=lambda z:np.sqrt(np.mean(z*z)+1e-20)
  for L in [3,5]:
   centre=L//2;stack=lambda z:np.lib.stride_tricks.sliding_window_view(np.pad(z,((0,0),(centre,centre)),mode='reflect'),L,axis=1);bv=stack(B);nv=stack(N);xv=stack(X);Rs=smooth(bv[:,:,:,None]*bv[:,:,None,:].conj());Rn=smooth(nv[:,:,:,None]*nv[:,:,None,:].conj());power=np.maximum(Rs[:,:,centre,centre].real,1e-12);d=Rs[:,:,:,centre]/power[:,:,None];d[:,:,centre]=1.;diag=Rn.diagonal(axis1=-2,axis2=-1).real;loading=np.maximum(diag.mean(-1)*.05,1e-12);Rn=(Rn+Rn.swapaxes(-1,-2).conj())*.5+loading[:,:,None,None]*np.eye(L);q=np.linalg.solve(Rn,d[:,:,:,None])[:,:,:,0];denom=np.maximum(np.einsum('fti,fti->ft',d.conj(),q).real,1e-12);h=q/denom[:,:,None];error=float(abs(np.einsum('fti,fti->ft',h.conj(),d)-1).max());assert error<1e-3;estimate=np.einsum('fti,fti->ft',h.conj(),xv);neighbours=[i for i in range(L) if i!=centre];coh=np.mean(np.clip(abs(Rs[:,:,neighbours,centre])**2/(Rs.diagonal(axis1=-2,axis2=-1).real[:,:,neighbours]*power[:,:,None]+1e-20),0,1),axis=-1);speech_fraction=power/(power+np.maximum(diag[:,:,centre],0)+1e-12);gate=np.clip((coh-.35)/.6,0,1)*speech_fraction;delta=gate*(estimate-B);delta*=np.minimum(1.,.5*abs(B)/(abs(delta)+1e-12))
   for alpha in [.25,.5,1.]:
    y=istft(B+alpha*delta,nperseg=400,noverlap=240)[1][:len(b)];y*=rms(b)/rms(y);y*=min(1.,.999/max(float(abs(y).max()),1e-12));assert y.shape==b.shape and np.isfinite(y).all();sf.write(R/'runs'/tag((L,alpha))/name,y,sr,subtype='PCM_16')
   diagnostics.append({'file':name,'frames':L,'max_distortionless_constraint_error':error,'mean_voiced_confidence':float(gate.mean())})
  if count==0 or (count+1)%32==0:print(json.dumps({'MVDR_inputs_completed':count+1,'total':len(names),'seconds':time.time()-started}),flush=True)
 for recipe in recipes:(R/'runs'/tag(recipe)/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':[base],'method':'Time-varying neural-estimate-guided MFMVDR with a distortionless steering constraint, voiced confidence gate and bounded change','neighbor_frames':recipe[0],'strength':recipe[1],'covariance_time_smoothing_sigma_frames':6,'diagonal_loading_fraction':.05,'maximum_complex_change_fraction_before_strength':.5,'Noisy_derived_baseline_rms_preserved':True,'reference_gain_or_time_fitted':False,'fixed_global_recipe':True,'paper':'https://doi.org/10.1109/TASLP.2023.3306715','full_paper_replication':False},indent=2))
 (R/'research_r12/mvdr_diagnostics.json').write_text(json.dumps({'provided_clean_used':False,'seconds':time.time()-started,'rows':diagnostics},indent=2))
if __name__=='__main__':main()
