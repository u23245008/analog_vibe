"""Public URGENT backbone on a Noisy-only common-noise preconditioner."""
import sys
from infer_grid_r4 import R,load_core
import torch,numpy as np,soundfile as sf,yaml,json,time,hashlib

def main():
 base='r72_joint_wave_q50_level50';front='r38_resolution_front115';tag='r73_conditioned_grid';ms=[json.loads((R/'runs'/p/'inference_complete.json').read_text()) for p in [base,front]];names=sorted(ms[0]['input_files']);assert len(names)==164 and all(m['complete'] and not m['provided_clean_used_in_inference'] and set(m['input_files'])==set(names) for m in ms)
 out=R/'runs'/tag;out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists();folder=R/'external/checkpoints/TFGridNetUrgent25';cfg=yaml.safe_load((folder/'config.yaml').read_text());source=json.loads((folder/'source.json').read_text());w=folder/'valid.loss.ave_5best.pth';assert hashlib.file_digest(w.open('rb'),'sha256').hexdigest()==source['sha256'];torch.set_num_threads(3);torch.manual_seed(0);model=load_core()(input_dim=257,**cfg['separator_conf']);ck=torch.load(w,map_location='cpu',weights_only=True,mmap=True);assert all(k.startswith('separator.') for k in ck);model.load_state_dict({k.removeprefix('separator.'):v for k,v in ck.items()},strict=True);del ck;model.to('xpu').eval().requires_grad_(False)
 nfft=cfg['encoder_conf']['n_fft']*16000//cfg['encoder_conf']['default_fs'];hop=cfg['encoder_conf']['hop_length']*16000//cfg['encoder_conf']['default_fs'];window=torch.hann_window(nfft,device='xpu');started=time.time()
 with torch.inference_mode():
  for i,n in enumerate(names):
   x,sr=sf.read(R/'runs'/front/n,dtype='float32');b,bsr=sf.read(R/'runs'/base/n,dtype='float32');assert sr==bsr==16000 and x.shape==b.shape==(48000,);t=torch.from_numpy(x[None]).to('xpu');scale=t.std(dim=1,keepdim=True).clamp_min(1e-8);spec=torch.stft(t/scale,nfft,hop_length=hop,window=window,return_complex=True).transpose(1,2);p=model(spec,torch.tensor([spec.shape[1]],device='xpu'))[0][0].transpose(1,2);y=(torch.istft(p,nfft,hop_length=hop,window=window,length=48000)*scale)[0].cpu().numpy();y*=np.sqrt((np.mean(b.astype('float64')**2)+1e-20)/(np.mean(y.astype('float64')**2)+1e-20));y*=min(1.,.999/max(float(abs(y).max()),1e-12));assert np.isfinite(y).all();sf.write(out/n,y,16000,subtype='PCM_16')
   if (i+1)%16==0 or i+1==164:print(json.dumps({'candidate':tag,'done':i+1,'seconds':time.time()-started}),flush=True)
 (out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':[front,base],'model':'Official URGENT25 TFGridNetV3 on Noisy-only preconditioned input','checkpoint_source':source,'strict_state_load':True,'precision':'FP32','fixed_global_recipe':True,'reference_gain_or_time_fitted':False,'Noisy_derived_baseline_rms_preserved':True,'seconds':time.time()-started},indent=2))
if __name__=='__main__':
 from xpu_lease import exclusive_xpu
 with exclusive_xpu():main()
