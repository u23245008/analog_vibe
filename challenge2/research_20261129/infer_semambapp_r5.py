"""Official public SEMamba++ checkpoint, Noisy only, portable Mamba equations."""
import sys
from pathlib import Path
import sys,types,importlib,json,time,hashlib,subprocess,argparse
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import torch,numpy as np,soundfile as sf,yaml
from external.SEMamba.models.portable_mamba import Mamba,Block,RMSNorm,_init_weights,verify_scan
class CompatibleBlock(Block):
 def __init__(self,*a,mlp_cls=None,**kw):
  assert mlp_cls is torch.nn.Identity
  super().__init__(*a,**kw)
def main():
 p=argparse.ArgumentParser();p.add_argument('--noisy',type=Path,required=True);p.add_argument('--benchmark-only',action='store_true');a=p.parse_args();assert a.noisy.name=='noisy'
 torch.set_num_threads(4);torch.manual_seed(0);proof=verify_scan()
 for name,attrs in {'mamba_ssm':{},'mamba_ssm.modules':{},'mamba_ssm.modules.mamba_simple':{'Mamba':Mamba},'mamba_ssm.modules.block':{'Block':CompatibleBlock},'mamba_ssm.models':{},'mamba_ssm.models.mixer_seq_simple':{'_init_weights':_init_weights},'mamba_ssm.ops':{},'mamba_ssm.ops.triton':{},'mamba_ssm.ops.triton.layer_norm':{'RMSNorm':RMSNorm}}.items():
  m=types.ModuleType(name);m.__dict__.update(attrs);sys.modules[name]=m
 E=R/'external/SEMambapp';pkg=types.ModuleType('semambapp_public');pkg.__path__=[str(E/'model')];sys.modules[pkg.__name__]=pkg
 core=importlib.import_module('semambapp_public.semambapp');stfts=importlib.import_module('semambapp_public.stfts')
 cfg=yaml.safe_load((E/'config.yaml').read_text());weight=E/'semambapp.pth'
 model=core.SEMambapp(cfg);ck=torch.load(weight,map_location='cpu',weights_only=True);model.load_state_dict(ck['generator'],strict=True);del ck
 model.to('xpu').eval();files=sorted(a.noisy.glob('*.wav'));assert len(files)==164
 out=R/('benchmarks/semambapp' if a.benchmark_only else 'runs/r5_semambapp');out.mkdir(parents=True,exist_ok=True);assert a.benchmark_only or not (out/'inference_complete.json').exists()
 started=time.time();print(json.dumps({'parameters':sum(p.numel() for p in model.parameters()),'scan_max_error':proof}),flush=True)
 with torch.inference_mode():
  for i,f in enumerate(files[:1] if a.benchmark_only else files):
   x,sr=sf.read(f,dtype='float32');assert sr==16000 and x.ndim==1
   t=torch.from_numpy(x[None]).to('xpu');peak=t.abs().max();t=t/(peak+1e-9)
   mag,pha,_=stfts.mag_phase_stft(t,400,100,400,.3)
   pred=model(mag,pha);y=(stfts.mag_phase_istft(pred[0],pred[1],400,100,400,.3)*peak)[0].cpu().numpy()
   y=np.pad(y,(0,max(0,len(x)-len(y))))[:len(x)];y*=min(1.,.999/max(float(np.abs(y).max()),1e-12))
   assert y.shape==x.shape and np.isfinite(y).all();sf.write(out/f.name,y,sr,subtype='PCM_16')
   if i==0 or (i+1)%10==0:print(json.dumps({'done':i+1,'seconds':round(time.time()-started,1)}),flush=True)
 if not a.benchmark_only:
  (out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':[f.name for f in files],'source_url':'https://github.com/Eddieyjlee/SEMambapp','source_revision':subprocess.check_output(['git','-C',str(E),'rev-parse','HEAD'],text=True).strip(),'checkpoint_revision':'d4c75dbe713ac1500a3430fe3e7adbb5b0974831','checkpoint_sha256':hashlib.sha256(weight.read_bytes()).hexdigest(),'strict_state_load':True,'config':cfg,'Noisy_normalization':'Official peak normalization and peak restoration','mamba_backend':'Portable Mamba1 recurrence, CPU scan; RMSNorm and non-fused residual Block; Identity MLP','scan_parallel_vs_serial_max_error':proof,'official_cuda_parity_test_available':False,'seconds':time.time()-started},indent=2))
if __name__=='__main__':main()
