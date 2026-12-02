"""Independent neural backbone on Noisy-only 64ms noise preconditioning."""
import sys
from infer_loco_r4 import R,E,TFLocoformerSeparator
from pathlib import Path
import json,time,hashlib,shutil
import torch,numpy as np,soundfile as sf,yaml

def main():
 base='r38_resolution_fusion_a10_p50';front='r38_resolution_front115';tag='r40_conditioned_loco';ms=[json.loads((R/'runs'/n/'inference_complete.json').read_text()) for n in [base,front]];assert all(m['complete'] and not m['provided_clean_used_in_inference'] for m in ms);names=sorted(ms[0]['input_files']);assert set(names)==set(ms[1]['input_files']);eligible=sorted(ms[1]['eligible_files']);out=R/'runs'/tag;out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists();torch.set_num_threads(3);folder=E/'egs2/dns_ins20/enh1/exp/enh_train_enh_tflocoformer_raw';cfg=yaml.safe_load((folder/'config.yaml').read_text());weight=folder/'valid.loss.ave_5best.pth';model=TFLocoformerSeparator(**cfg['separator_conf']);ck=torch.load(weight,map_location='cpu',weights_only=True,mmap=True);assert all(k.startswith('separator.') for k in ck);model.load_state_dict({k.removeprefix('separator.'):v for k,v in ck.items()},strict=True);del ck;model.to('xpu').eval().requires_grad_(False);nfft=cfg['encoder_conf']['n_fft'];hop=cfg['encoder_conf']['hop_length'];window=torch.hann_window(nfft,device='xpu');start=time.time()
 for name in set(names)-set(eligible):shutil.copyfile(R/'runs'/base/name,out/name)
 with torch.inference_mode():
  for i,name in enumerate(eligible):
   x,sr=sf.read(R/'runs'/front/name,dtype='float32');b,bsr=sf.read(R/'runs'/base/name,dtype='float32');assert sr==bsr==16000 and x.shape==b.shape==(48000,);t=torch.from_numpy(x[None]).to('xpu');scale=t.std(dim=1,keepdim=True).clamp_min(1e-8);S=torch.stft(t/scale,nfft,hop_length=hop,window=window,return_complex=True);P=model(S.transpose(1,2))[:,0].transpose(1,2);y=(torch.istft(P,nfft,hop_length=hop,window=window,length=len(x))*scale)[0].cpu().numpy();y*=np.sqrt((np.mean(b.astype('float64')**2)+1e-20)/(np.mean(y.astype('float64')**2)+1e-20));y*=min(1.,.999/max(float(abs(y).max()),1e-12));assert y.shape==b.shape and np.isfinite(y).all();sf.write(out/name,y,sr,subtype='PCM_16')
   if (i+1)%16==0 or i+1==len(eligible):print(json.dumps({'candidate':tag,'done':i+1,'eligible':len(eligible),'seconds':time.time()-start}),flush=True)
 (out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'eligible_files':eligible,'parents':[base,front],'model':'Frozen public MERL TF-LoCoformer DNS','checkpoint_sha256':hashlib.file_digest(weight.open('rb'),'sha256').hexdigest(),'strict_state_load':True,'precision':'FP32','Noisy_derived_baseline_rms_preserved':True,'reference_gain_or_time_fitted':False,'per_file_oracle_selection':False,'fixed_global_recipe':True,'seconds':time.time()-start},indent=2))
if __name__=='__main__':main()
