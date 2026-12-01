"""Reversible Noisy input conditioning for official TF-Locoformer.
Only Noisy and completed eligible Noisy-derived RMS anchors are accessed.
"""
import sys
from infer_loco_r4 import R,E,TFLocoformerSeparator
import torch,numpy as np,soundfile as sf,yaml,argparse,json,time,hashlib,subprocess
from pathlib import Path
from scipy.signal import lfilter
def main():
 p=argparse.ArgumentParser();p.add_argument('--noisy',type=Path,required=True);p.add_argument('--alpha',type=float,default=.25);a=p.parse_args();assert a.noisy.name=='noisy' and 0<a.alpha<=.5
 torch.set_num_threads(4);torch.manual_seed(0)
 folder=E/'egs2/dns_ins20/enh1/exp/enh_train_enh_tflocoformer_raw';cfg=yaml.safe_load((folder/'config.yaml').read_text());weight=folder/'valid.loss.ave_5best.pth'
 model=TFLocoformerSeparator(**cfg['separator_conf']);ck=torch.load(weight,map_location='cpu',weights_only=True,mmap=True);model.load_state_dict({k.removeprefix('separator.'):v for k,v in ck.items()},strict=True);del ck;model.to('xpu').eval()
 files=sorted(a.noisy.glob('*.wav'));assert len(files)==164
 out=R/'runs'/f'r5_loco_preemph{int(a.alpha*100)}';out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
 nfft=cfg['encoder_conf']['n_fft'];hop=cfg['encoder_conf']['hop_length'];window=torch.hann_window(nfft,device='xpu');started=time.time()
 with torch.inference_mode():
  for i,f in enumerate(files):
   x,sr=sf.read(f,dtype='float32');assert sr==16000 and x.ndim==1
   conditioned=lfilter([1.,-a.alpha],[1.],x).astype('float32')
   if i==0:assert np.max(np.abs(lfilter([1.],[1.,-a.alpha],conditioned)-x))<1e-6
   t=torch.from_numpy(conditioned[None]).to('xpu');scale=t.std(dim=1,keepdim=True).clamp_min(1e-8)
   spec=torch.stft(t/scale,nfft,hop_length=hop,window=window,return_complex=True);pred=model(spec.transpose(1,2))[:,0].transpose(1,2)
   y=(torch.istft(pred,nfft,hop_length=hop,window=window,length=len(x))*scale)[0].cpu().numpy()
   y=lfilter([1.],[1.,-a.alpha],y)
   anchor,rsr=sf.read(R/'runs/r4_review_context_delta_envelope100'/f.name,dtype='float32');assert rsr==sr and anchor.shape==x.shape
   y*=np.sqrt((np.mean(anchor.astype(np.float64)**2)+1e-20)/(np.mean(y.astype(np.float64)**2)+1e-20));y*=min(1.,.999/max(float(np.abs(y).max()),1e-12))
   assert y.shape==x.shape and np.isfinite(y).all();sf.write(out/f.name,y,sr,subtype='PCM_16')
   if i==0 or (i+1)%20==0:print(json.dumps({'done':i+1,'seconds':round(time.time()-started,1)}),flush=True)
 (out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':[f.name for f in files],'parents':['r4_review_context_delta_envelope100'],'parents_use':'RMS anchoring only','source_url':'https://github.com/merlresearch/tf-locoformer','source_revision':subprocess.check_output(['git','-C',str(E),'rev-parse','HEAD'],text=True).strip(),'checkpoint_sha256':hashlib.sha256(weight.read_bytes()).hexdigest(),'strict_state_load':True,'preemphasis_alpha':a.alpha,'inverse_preemphasis_before_level_restoration':True,'provided_clean_level_fitting':False,'seconds':time.time()-started},indent=2))
if __name__=='__main__':main()
