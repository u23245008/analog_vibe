"""Official public CleanUNet, supplied Noisy only; scoring is separate."""
import sys
from pathlib import Path
import sys,ast,types,json,time,hashlib,subprocess,argparse
R=Path(__file__).resolve().parent
E=R/'external/CleanUNet'
sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import numpy as np,soundfile as sf,torch
# Import only the authors' initialization function, avoiding training dependencies.
tree=ast.parse((E/'util.py').read_text())
fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='weight_scaling_init')
bridge=types.ModuleType('util');bridge.torch=torch
exec(compile(ast.Module(body=[fn],type_ignores=[]),str(E/'util.py'),'exec'),bridge.__dict__)
sys.modules['util']=bridge;sys.path.insert(0,str(E))
from network import CleanUNet

def main():
 p=argparse.ArgumentParser();p.add_argument('--noisy',type=Path,required=True);p.add_argument('--size',choices=['full','high'],required=True);a=p.parse_args()
 assert a.noisy.name=='noisy'
 torch.set_num_threads(4);torch.manual_seed(0)
 config=json.loads((E/f'configs/DNS-large-{a.size}.json').read_text())['network_config']
 weight=E/f'exp/DNS-large-{a.size}/checkpoint/pretrained.pkl'
 model=CleanUNet(**config)
 ck=torch.load(weight,map_location='cpu',weights_only=True)
 model.load_state_dict(ck['model_state_dict'],strict=True);del ck
 model.to('xpu').eval()
 out=R/'runs'/f'r4_cleanunet_{a.size}';out.mkdir(exist_ok=True)
 assert not (out/'inference_complete.json').exists()
 files=sorted(a.noisy.glob('*.wav'));assert len(files)==164
 started=time.time()
 with torch.inference_mode():
  for i,f in enumerate(files):
   x,sr=sf.read(f,dtype='float32');assert sr==16000 and x.ndim==1
   y=model(torch.from_numpy(x.copy()[None,None]).to('xpu'))[0,0].cpu().numpy()
   assert y.shape==x.shape and np.isfinite(y).all()
   y*=min(1.,.999/max(float(np.max(np.abs(y))),1e-12))
   sf.write(out/f.name,y,sr,subtype='PCM_16')
   if i==0 or (i+1)%20==0:print(json.dumps({'model':a.size,'done':i+1,'seconds':round(time.time()-started,1)}),flush=True)
 for f in files:
  x=sf.info(f);y=sf.info(out/f.name);assert (x.frames,x.channels,x.samplerate)==(y.frames,y.channels,y.samplerate)
 (out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':[f.name for f in files],'source_url':'https://github.com/NVIDIA/CleanUNet','source_revision':subprocess.check_output(['git','-C',str(E),'rev-parse','HEAD'],text=True).strip(),'checkpoint_sha256':hashlib.sha256(weight.read_bytes()).hexdigest(),'strict_state_load':True,'config':config,'normalization':'official Noisy std + 1e-3, native restoration','seconds':time.time()-started},indent=2))
 print('COMPLETE '+out.name,flush=True)
if __name__=='__main__':main()
