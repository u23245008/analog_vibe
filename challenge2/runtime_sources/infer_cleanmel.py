"""Independent Noisy-only CleanMel runner. Supplied Clean never accessed."""
import sys
from pathlib import Path
import sys
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
sys.path.insert(0,str(R/'external/CleanMel'))
import argparse,json,time,hashlib
import numpy as np
import torch,soundfile as sf,yaml
from model.arch.cleanmel import CleanMel
from model.io.stft import InputSTFT,TargetMel
from model.vocos.offline.pretrained import Vocos

def main():
 p=argparse.ArgumentParser();p.add_argument('--noisy',type=Path,required=True);p.add_argument('--kind',choices=['map','mask'],default='map');p.add_argument('--device',default='xpu');p.add_argument('--limit',type=int,default=0);p.add_argument('--derived',action='store_true');p.add_argument('--output-name');a=p.parse_args()
 if a.derived:
  assert a.output_name and a.noisy.resolve().is_relative_to(R/'runs')
  parent_meta=json.loads((a.noisy/'inference_complete.json').read_text());assert parent_meta['complete'] and parent_meta['provided_clean_used_in_inference'] is False
 else:assert a.noisy.name=='noisy'
 torch.set_num_threads(4);torch.manual_seed(0)
 cfg=yaml.safe_load((R/'external/CleanMel/configs/model/cleanmel_offline.yaml').read_text())['model']
 model=CleanMel(**cfg['arch']['init_args']);w=R/f'external/checkpoints/CleanMel/offline_CleanMel_L_{a.kind}.ckpt'
 model.load_state_dict(torch.load(w,map_location='cpu',weights_only=True),strict=True);model.eval().to(a.device)
 vocos=Vocos.from_hparams(str(R/'external/CleanMel/configs/model/vocos_offline.yaml'))
 state=torch.load(R/'external/checkpoints/CleanMel/vocos_offline.pt',map_location='cpu',weights_only=True)
 state={k:v for k,v in state.items() if k.startswith(('backbone','feature_extractor','head'))};vocos.load_state_dict(state,strict=True);vocos.eval().to(a.device)
 stft=InputSTFT(**cfg['input_stft']['init_args']).eval().to(a.device)
 mel=TargetMel(**cfg['target_stft']['init_args']).eval().to(a.device)
 files=sorted(a.noisy.glob('*.wav'));assert len(files)==164
 tag=a.output_name or f'cleanmel_L_{a.kind}';assert Path(tag).name==tag
 out=R/'runs'/tag;out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists();start=time.time()
 with torch.inference_mode():
  for i,path in enumerate(files[:a.limit] if a.limit else files):
   x,sr=sf.read(path,dtype='float32');assert sr==16000 and x.ndim==1
   xt=torch.from_numpy(x[None]).to(a.device);X,norm=stft(xt)
   logmel=model(X,inference=False)
   if a.kind=='mask':logmel=((logmel.sigmoid()*(mel(xt,norm).sqrt()+1e-10)).square()).clamp_min(1e-5).log()
   y=vocos(logmel,norm)[0].cpu().numpy();y=np.pad(y,(0,max(0,len(x)-len(y))))[:len(x)]
   assert np.isfinite(y).all();sf.write(out/path.name,np.clip(y,-1,1-1/32768),sr,subtype='PCM_16')
   if i==0 or (i+1)%20==0 or i+1==len(files):print(json.dumps({'done':i+1,'seconds':round(time.time()-start,2)}),flush=True)
 if not a.limit:
  for f in files:
   s=sf.info(f);d=sf.info(out/f.name);assert (s.frames,s.channels,s.samplerate)==(d.frames,d.channels,d.samplerate)
  (out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':[f.name for f in files],'model':'CleanMel L '+a.kind,'checkpoint_sha256':hashlib.sha256(w.read_bytes()).hexdigest(),'source':json.loads((w.parent/'source.json').read_text()),'seconds':time.time()-start,'portable_backend':'Mamba v1 equations, full sequence, strict weights','parents':[a.noisy.name] if a.derived else [],'derived_input':a.derived},indent=2))
if __name__=='__main__':main()
