"""Conservative frozen MetricGAN+ mask postfilter, no amplification branch.
Independent guarded variants, not claimed to be native MetricGAN+ inference.
"""
import sys
from infer_metricgan_r5 import R,Generator
import torch,json,hashlib,numpy as np,soundfile as sf
from scipy.ndimage import gaussian_filter
def main():
 torch.set_num_threads(4);model=Generator();w=R/'external/MetricGANPlus/enhance_model.ckpt';model.load_state_dict(torch.load(w,map_location='cpu',weights_only=True),strict=True);model.eval();window=torch.hamming_window(512)
 for label,parent in [('base','r4_review_context_delta_envelope100'),('best','r5_final_merge_envelope100')]:
  meta=json.loads((R/'runs'/parent/'inference_complete.json').read_text());assert meta['complete'] and meta['provided_clean_used_in_inference'] is False;names=sorted(meta['input_files']);assert len(names)==164
  recipes=[(domain,s) for domain in ['native','linear'] for s in [.1,.25,.5,1.]]
  def tag(r):return f'r5_mgg_{label}_{r[0]}{int(r[1]*100)}'
  for r in recipes:(R/'runs'/tag(r)).mkdir(exist_ok=True);assert not (R/'runs'/tag(r)/'inference_complete.json').exists()
  with torch.inference_mode():
   for name in names:
    x,sr=sf.read(R/'runs'/parent/name,dtype='float32');assert sr==16000
    t=torch.from_numpy(x[None]);S=torch.stft(t,512,hop_length=256,window=window,pad_mode='constant',return_complex=True)
    amp=S.abs();feat=torch.log1p(amp).transpose(1,2);mask=model(feat).transpose(1,2)
    gains={'native':(torch.expm1(mask*feat.transpose(1,2))/(amp+1e-10))[0].numpy(),'linear':mask[0].numpy()}
    for domain in gains:gains[domain]=np.exp(gaussian_filter(np.log(np.clip(gains[domain],.75,1.)),(.5,.5)))
    for r in recipes:
     domain,s=r;gain=torch.from_numpy((1.+s*(gains[domain]-1.))[None]);y=torch.istft(S*gain,512,hop_length=256,window=window,length=len(x))[0].numpy()
     y*=np.sqrt((np.mean(x.astype(np.float64)**2)+1e-20)/(np.mean(y.astype(np.float64)**2)+1e-20));y*=min(1.,.999/max(float(np.abs(y).max()),1e-12))
     assert y.shape==x.shape and np.isfinite(y).all();sf.write(R/'runs'/tag(r)/name,y,sr,subtype='PCM_16')
  for r in recipes:
   (R/'runs'/tag(r)/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':[parent],'method':'Frozen MetricGAN+ guarded suppression, no amplification branch','not_native_metricgan_recipe':True,'mask_interpretation':r[0],'strength':r[1],'gain_bounds_before_interpolation_and_rms':[.75,1.],'log_gain_smoothing':[.5,.5],'Noisy_derived_baseline_rms_preserved':True,'fixed_global_recipe':True,'reference_gain_or_time_fitted':False,'model_source':'https://huggingface.co/speechbrain/metricgan-plus-voicebank','checkpoint_sha256':hashlib.sha256(w.read_bytes()).hexdigest()},indent=2));print(tag(r),flush=True)
if __name__=='__main__':main()
