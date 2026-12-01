"""Independent ROSE-CD one-step Noisy-only inference; evaluation is separate."""
import sys
from pathlib import Path
import sys
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R/'model_env/Lib/site-packages'));sys.path.insert(0,str(R/'external/ROSE-CD'))
import argparse,json,time,math,hashlib
import torch,numpy as np,soundfile as sf
import torch.nn.functional as F
from sgmse.backbones.ncsnpp_v2 import NCSNpp_v2
from sgmse.sdes import OUVESDE
class MetadataOnly:pass

def main():
 p=argparse.ArgumentParser();p.add_argument('--noisy',type=Path,required=True);p.add_argument('--device',default='xpu');p.add_argument('--limit',type=int,default=0);p.add_argument('--seed',type=int,default=28);p.add_argument('--corpus',choices=['vb','ears'],default='vb');a=p.parse_args()
 assert a.noisy.name=='noisy';torch.set_num_threads(4);torch.manual_seed(a.seed)
 w=R/('external/checkpoints/ROSE-CD/CT_VB.ckpt' if a.corpus=='vb' else 'external/checkpoints/ROSE-CD/CT_EARS.ckpt')
 with torch.serialization.safe_globals([(MetadataOnly,'sgmse.data_module.SpecsDataModule')]):ck=torch.load(w,map_location='cpu',weights_only=True,mmap=True)
 h=ck['hyper_parameters'];assert h['backbone']=='ncsnpp_v2' and h['loss_type']=='precond_denoiser'
 model=NCSNpp_v2(**h);state={k.removeprefix('dnn.'):v for k,v in ck['state_dict'].items() if k.startswith('dnn.')};model.load_state_dict(state,strict=True)
 params=list(model.parameters());shadow=ck['ema']['shadow_params'];assert len(params)==len(shadow)
 with torch.no_grad():
  for p,v in zip(params,shadow):assert p.shape==v.shape;p.copy_(v)
 model.to(a.device).eval();sde=OUVESDE(**h);nfft=h['n_fft'];hop=h['hop_length'];factor=h['spec_factor'];exponent=h['spec_abs_exponent'];win=torch.hann_window(nfft,device=a.device)
 del ck,state,shadow,params
 files=sorted(a.noisy.glob('*.wav'));assert len(files)==164
 out=R/(f'runs/rose_ct_seed{a.seed}' if a.corpus=='vb' else f'runs/rose_ears_seed{a.seed}');out.mkdir(exist_ok=True);start=time.time()
 with torch.inference_mode():
  for i,path in enumerate(files[:a.limit] if a.limit else files):
   x,sr=sf.read(path,dtype='float32');assert sr==16000 and x.ndim==1
   y=torch.from_numpy(x[None]).to(a.device);norm=y.abs().max().clamp_min(1e-8);Y=torch.stft(y/norm,nfft,hop_length=hop,window=win,return_complex=True)
   Y=(Y.abs().pow(exponent)*torch.exp(1j*Y.angle())*factor).unsqueeze(0)
   n=(-Y.shape[-1])%64
   if n:Y=torch.complex(F.pad(Y.real,(0,n,0,0),mode='reflect'),F.pad(Y.imag,(0,n,0,0),mode='reflect'))
   t=torch.ones(1,device=a.device)*sde.T;sigma=sde._std(t);xt=Y+torch.randn_like(Y)*sigma[:,None,None,None]
   assert h['c_in']=='1' and h['c_out']=='edm' and h['c_skip']=='edm' and h['network_scaling'] is None
   pred=model(xt,Y,t);sd=h['sigma_data'];cout=(sigma*sd/torch.sqrt(sigma**2+sd**2))[:,None,None,None];cskip=(sd**2/(sigma**2+sd**2))[:,None,None,None]
   Z=(cskip*xt+cout*pred).squeeze()/factor
   Z=Z.abs().pow(1/exponent)*torch.exp(1j*Z.angle());v=torch.istft(Z,nfft,hop_length=hop,window=win,length=len(x))*norm
   v=v.cpu().numpy();assert np.isfinite(v).all();sf.write(out/path.name,np.clip(v,-1,1-1/32768),sr,subtype='PCM_16')
   if i==0 or (i+1)%20==0 or i+1==len(files):print(json.dumps({'done':i+1,'seconds':round(time.time()-start,2)}),flush=True)
 if not a.limit:
  for f in files:
   s=sf.info(f);d=sf.info(out/f.name);assert (s.frames,s.channels,s.samplerate)==(d.frames,d.channels,d.samplerate)
  (out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':[f.name for f in files],'model':'ROSE-CD CT '+a.corpus,'source':json.loads((w.parent/('source.json' if a.corpus=='vb' else 'source_ears.json')).read_text()),'seed':a.seed,'steps':1,'EMA_loaded':True,'seconds':time.time()-start},indent=2))
if __name__=='__main__':main()
