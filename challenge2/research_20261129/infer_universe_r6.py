"""Public UNIVERSE++ official enhancement, supplied Noisy only.
Namespace bootstrapping avoids importing datasets/metrics/training drivers.
Only empty validation metric ModuleDict differs from the training constructor.
Inference weights are loaded strictly except discarded discriminator weights.
"""
import sys
from pathlib import Path
import sys,types,importlib,json,time,hashlib,argparse
R=Path(__file__).resolve().parent;E=R/'external/open-universe';W=R/'external/checkpoints/universepp'
sys.path[:0]=[str(E/'runtime_deps'),str(R/'model_env/Lib/site-packages'),str(E)]
import torch,numpy as np,soundfile as sf
from omegaconf import OmegaConf
from hydra.utils import instantiate
def bootstrap():
 for name,path in [('open_universe',E/'open_universe'),('open_universe.networks',E/'open_universe/networks'),('open_universe.networks.universe',E/'open_universe/networks/universe')]:
  m=types.ModuleType(name);m.__path__=[str(path)];sys.modules[name]=m
  if '.' in name:setattr(sys.modules[name.rsplit('.',1)[0]],name.rsplit('.',1)[1],m)
 pkg=sys.modules['open_universe.networks.universe']
 for module,cls in [('score','ScoreNetwork'),('condition','ConditionerNetwork'),('universe_gan','UniverseGAN')]:setattr(pkg,cls,getattr(importlib.import_module('open_universe.networks.universe.'+module),cls))
def main():
 p=argparse.ArgumentParser();p.add_argument('--noisy',type=Path,required=True);p.add_argument('--benchmark-only',action='store_true');p.add_argument('--device',default='xpu');p.add_argument('--derived',action='store_true');p.add_argument('--aux',action='store_true');p.add_argument('--tag',default='r6_universepp');a=p.parse_args()
 if a.derived:
  assert a.noisy.resolve().is_relative_to(R/'runs');meta=json.loads((a.noisy/'inference_complete.json').read_text());assert meta['complete'] and meta['provided_clean_used_in_inference'] is False
 else:assert a.noisy.name=='noisy'
 torch.set_num_threads(4);torch.manual_seed(28);bootstrap()
 cfg=OmegaConf.load(W/'config.yaml');cfg.model.validation.enh_losses={}
 model=instantiate(cfg.model,_recursive_=False)
 # Explicit metadata allowlist; keep weights_only rather than arbitrary pickle.
 from omegaconf import ListConfig,DictConfig
 from omegaconf.base import Metadata,ContainerMetadata
 from omegaconf.nodes import AnyNode
 from typing import Any
 from collections import defaultdict
 with torch.serialization.safe_globals([ListConfig,DictConfig,Metadata,ContainerMetadata,AnyNode,Any,defaultdict,int,dict,list]):
  data=torch.load(W/'weights.ckpt',map_location='cpu',weights_only=True,mmap=True)
 print(json.dumps({'checkpoint_keys':list(data),'parameters':sum(p.numel() for p in model.parameters())}),flush=True)
 state=data['state_dict'];missing,unexpected=model.load_state_dict(state,strict=False)
 assert not missing and all(k.startswith('enh_losses.') for k in unexpected),(missing,unexpected)
 assert model.ema is not None and 'ema' in data
 model.ema.load_state_dict(data['ema']);del data,state
 model.to(a.device).eval()
 tag=a.tag;assert Path(tag).name==tag;out=R/'runs'/tag;out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
 files=sorted(a.noisy.glob('*.wav'));assert len(files)==164
 if a.benchmark_only:files=files[:1]
 started=time.time()
 with torch.inference_mode():
  for i,f in enumerate(files):
   x,sr=sf.read(f,dtype='float32');assert sr==model.fs==16000 and x.ndim==1
   y=model.enhance(torch.from_numpy(x[None]).to(a.device),n_steps=8,target=None,keep_rms=False,use_aux_signal=a.aux,rng=torch.Generator(device=a.device).manual_seed(28))[0].cpu().numpy()
   assert y.shape==x.shape and np.isfinite(y).all();y*=min(1.,.999/max(float(abs(y).max()),1e-12));sf.write(out/f.name,y,sr,subtype='PCM_16')
   if i==0 or (i+1)%10==0:print(json.dumps({'candidate':tag,'done':i+1,'seconds':time.time()-started,'rms':float(np.sqrt(np.mean(y*y)))}),flush=True)
 if a.benchmark_only:return
 (out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':[f.name for f in files],'model':'UNIVERSE++ official public pretrained, 8 diffusion steps','source_url':'https://github.com/line/open-universe','checkpoint_url':'https://huggingface.co/line-corporation/open-universe/resolve/plusplus/weights.ckpt','checkpoint_sha256':hashlib.sha256((W/'weights.ckpt').read_bytes()).hexdigest(),'state_missing_keys':missing,'state_unexpected_keys':unexpected,'ema_loaded':True,'target_argument':None,'use_aux_signal':a.aux,'parents':[a.noisy.name] if a.derived else [],'random_seed':28,'reference_gain_or_time_fitted':False,'device':a.device,'seconds':time.time()-started},indent=2))
if __name__=='__main__':main()
