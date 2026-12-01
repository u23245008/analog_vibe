"""Frozen neural mask with Noisy-derived spectral-envelope compensation.
The mask may vary in time, but its average spectral coloration is compensated
using baseline power only. No true reference or metric enters the filter.
"""
import sys
from infer_metricgan_r5 import R,Generator
import torch,json,hashlib,numpy as np,soundfile as sf
from scipy.ndimage import gaussian_filter,gaussian_filter1d
def main():
 torch.set_num_threads(4);model=Generator();w=R/'external/MetricGANPlus/enhance_model.ckpt';model.load_state_dict(torch.load(w,map_location='cpu',weights_only=True),strict=True);model.eval();window=torch.hamming_window(512)
 parent='r5_final_merge_envelope100';meta=json.loads((R/'runs'/parent/'inference_complete.json').read_text());assert meta['complete'] and meta['provided_clean_used_in_inference'] is False;names=sorted(meta['input_files']);assert len(names)==164
 recipes=[(floor,s,sigma) for floor in [.5,.75] for s in [.25,.5,1.] for sigma in [0.,4.]]
 def tag(r):return f'r5_mge_floor{int(r[0]*100)}_a{int(r[1]*100)}_f{int(r[2])}'
 for r in recipes:(R/'runs'/tag(r)).mkdir(exist_ok=True);assert not (R/'runs'/tag(r)/'inference_complete.json').exists()
 with torch.inference_mode():
  for name in names:
   x,sr=sf.read(R/'runs'/parent/name,dtype='float32');assert sr==16000
   t=torch.from_numpy(x[None]);S=torch.stft(t,512,hop_length=256,window=window,pad_mode='constant',return_complex=True)
   A=S.abs();F=torch.log1p(A).transpose(1,2);mask=model(F).transpose(1,2)
   native_gain=(torch.expm1(mask*F.transpose(1,2))/(A+1e-10))[0].numpy();power=A[0].numpy().astype('float64')**2
   for r in recipes:
    floor,s,sigma=r;g=np.exp(gaussian_filter(np.log(np.clip(native_gain,floor,1.)),(.5,.5)));g=1.+s*(g-1.)
    restore=np.sqrt((power.sum(1)+1e-20)/((power*g*g).sum(1)+1e-20))
    if sigma:restore=np.exp(gaussian_filter1d(np.log(restore),sigma))
    gain=np.clip(g*restore[:,None],.5,1.5).astype('float32')
    y=torch.istft(S*torch.from_numpy(gain[None]),512,hop_length=256,window=window,length=len(x))[0].numpy()
    y*=np.sqrt((np.mean(x.astype(np.float64)**2)+1e-20)/(np.mean(y.astype(np.float64)**2)+1e-20));y*=min(1.,.999/max(float(np.abs(y).max()),1e-12))
    assert y.shape==x.shape and np.isfinite(y).all();sf.write(R/'runs'/tag(r)/name,y,sr,subtype='PCM_16')
 for r in recipes:
  (R/'runs'/tag(r)/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':[parent],'method':'Frozen MetricGAN+ suppression with baseline-power spectral-envelope compensation','not_native_metricgan_recipe':True,'suppression_floor':r[0],'strength':r[1],'envelope_smoothing_bins':r[2],'gain_bounds_before_global_rms':[.5,1.5],'spectral_envelope_reference':'Only the completed Noisy-derived baseline spectrum','Noisy_derived_baseline_rms_preserved':True,'fixed_global_recipe':True,'reference_gain_or_time_fitted':False,'checkpoint_sha256':hashlib.sha256(w.read_bytes()).hexdigest()},indent=2));print(tag(r),flush=True)
if __name__=='__main__':main()
