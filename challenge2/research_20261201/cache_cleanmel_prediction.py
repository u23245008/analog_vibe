"""External CleanMel predictions on provided Noisy only. No provided references."""
import sys
from pathlib import Path
import sys
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'));sys.path.insert(0,str(R/'external/CleanMel'))
import argparse,json,time,hashlib
import numpy as np,torch,soundfile as sf,yaml
from model.arch.cleanmel import CleanMel
from model.io.stft import InputSTFT,TargetMel

def main():
 p=argparse.ArgumentParser();p.add_argument('--noisy',type=Path,required=True);p.add_argument('--kind',choices=['map','mask','mask_power'],required=True);p.add_argument('--device',default='xpu');a=p.parse_args()
 assert a.noisy.name=='noisy';files=sorted(a.noisy.glob('*.wav'));assert len(files)==164
 torch.set_num_threads(4);torch.manual_seed(0);cfg=yaml.safe_load((R/'external/CleanMel/configs/model/cleanmel_offline.yaml').read_text())['model'];w=R/f'external/checkpoints/CleanMel/offline_CleanMel_L_{a.kind.removesuffix("_power")}.ckpt'
 model=CleanMel(**cfg['arch']['init_args']);model.load_state_dict(torch.load(w,map_location='cpu',weights_only=True),strict=True);model.eval().to(a.device);transform=InputSTFT(**cfg['input_stft']['init_args']).eval().to(a.device);mel=TargetMel(**cfg['target_stft']['init_args']).eval().to(a.device)
 folder=R/f'noisy_only_cache/cleanmel_mel_{a.kind}';folder.mkdir(exist_ok=True);assert not (folder/'complete.json').exists();start=time.time()
 with torch.inference_mode():
  for i,f in enumerate(files):
   x,sr=sf.read(f,dtype='float32');assert sr==16000 and x.ndim==1;t=torch.from_numpy(x[None]).to(a.device);X,norm=transform(t);pred=model(X,inference=False)
   if a.kind=='mask':pred=((pred.sigmoid()*(mel(t,norm).sqrt()+1e-10)).square()).clamp_min(1e-5).log()
   # Restore physical mel power. Only the Noisy-derived normalization is used.
   power=(((pred.sigmoid()*(mel(t,norm).sqrt()+1e-10)).square() if a.kind=='mask_power' else pred.exp())/(norm**2)[...,None]).squeeze(0).cpu().numpy();assert power.shape[0]==80 and np.isfinite(power).all()
   np.savez_compressed(folder/(f.stem+'.npz'),power=power,frames=len(x),sr=sr)
   if i==0 or (i+1)%20==0 or i+1==len(files):print(json.dumps({'kind':a.kind,'done':i+1,'seconds':round(time.time()-start,2)}),flush=True)
 (folder/'complete.json').write_text(json.dumps({'complete':True,'input_files':[f.name for f in files],'provided_clean_used':False,'model':'CleanMel L '+a.kind,'checkpoint_sha256':hashlib.sha256(w.read_bytes()).hexdigest(),'normalization':'Noisy peak, official inference preprocessing','contents':'predicted physical mel power, not supplied Clean targets','vocoder_log_floor_omitted':a.kind=='mask_power','seconds':time.time()-start},indent=2))
if __name__=='__main__':main()
