"""Frozen external MP-SENet speech estimates from Train Noisy only."""
import sys
from pathlib import Path
import sys,json,time,hashlib
R=Path(__file__).resolve().parent;sys.path[:0]=[str(R/'external/MP-SENet'),str(R/'model_env/Lib/site-packages')]
import torch,numpy as np,soundfile as sf
from types import SimpleNamespace
from models.model import MPNet
from external.zipenhancer.core import mag_pha_stft,mag_pha_istft
class Predictor:
 def __init__(self,device='cpu'):
  torch.set_num_threads(2);self.device=device;folder=R/'external/MP-SENet/best_ckpt';self.h=SimpleNamespace(**json.loads((folder/'config.json').read_text()));self.weight=folder/'g_best_dns';self.model=MPNet(self.h);c=torch.load(self.weight,map_location='cpu',weights_only=True,mmap=True);self.model.load_state_dict(c['generator'],strict=True);self.model.to(device).eval().requires_grad_(False)
 @torch.inference_mode()
 def run(self,x):
  h=self.h;y=torch.as_tensor(x[None],device=self.device);norm=(y.shape[-1]/y.square().sum().clamp_min(1e-12)).sqrt();y=y*norm;m,p,_=mag_pha_stft(y,h.n_fft,h.hop_size,h.win_size,compress_factor=h.compress_factor);m,p,_=self.model(m,p);v=mag_pha_istft(m,p,h.n_fft,h.hop_size,h.win_size,compress_factor=h.compress_factor)[0]/norm;v=v.cpu().numpy();assert v.shape==x.shape and np.isfinite(v).all();return v
def smoke():
 data=Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root'])/'train/noisy';model=Predictor();start=time.time();results=[]
 for p in sorted(data.glob('*.wav'))[:4]:
  x,sr=sf.read(p,dtype='float32');assert sr==16000 and x.shape==(48000,);t=time.time();y=model.run(x);results.append({'file':p.name,'seconds':time.time()-t,'rms':float(np.sqrt(np.mean(y*y)))})
 root=R/'research_r18';root.mkdir(exist_ok=True);j={'complete':True,'provided_clean_used':False,'validation_audio_used':False,'model':'Public MP-SENet DNS, original checkpoint-compatible layout','checkpoint_sha256':hashlib.file_digest(model.weight.open('rb'),'sha256').hexdigest(),'checks':results,'seconds':time.time()-start};(root/'cpu_teacher_smoke.json').write_text(json.dumps(j,indent=2));print(json.dumps(j),flush=True)
if __name__=='__main__':smoke()
