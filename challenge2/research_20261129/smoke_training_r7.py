"""One temporary backward pass on Train-Noisy-derived pseudo sources.
Checks GPU training support and finite gradients; does not save learned weights.
"""
import sys
from infer_gap_r6 import R,W,bridge,strict_constructor
from pathlib import Path
import torch,numpy as np,json,time
root=R/'noisy_adaptation_r7';m=json.loads((root/'teacher_manifest.json').read_text());assert m['provided_clean_used'] is False and m['validation_audio_used'] is False
paths=[root/m['pseudo_sources_dir']/(Path(n).stem+'.npz') for n in m['input_files'][:2]]
with np.load(paths[0]) as f:s=f['pseudo_speech'][1024:17408].copy()
with np.load(paths[1]) as f:n=f['pseudo_noise'][1024:17408].copy()
bridge();torch.set_num_threads(4);torch.manual_seed(53)
from models.predictor.tfgridnet import TFGridNet
strict_constructor(TFGridNet);model=TFGridNet.from_pretrained(W/'Predictor.pt',frozen=False).to('xpu').train();model.requires_grad_(True)
x=torch.from_numpy((s+n)[None]).to('xpu');target=torch.from_numpy(s[None]).to('xpu');scale=x.std(-1,keepdim=True);x=x/scale;target=target/scale;start=time.time();y=model(x,sr=16000);assert y.shape==target.shape
window=torch.hann_window(512,device='xpu');Y=torch.stft(y,512,128,window=window,return_complex=True);T=torch.stft(target,512,128,window=window,return_complex=True);c=lambda z:z*(z.real.square()+z.imag.square()+1e-6).pow(-.35)
loss=(c(Y)-c(T)).abs().mean()+.1*(y-target).abs().mean();assert bool(torch.isfinite(loss));loss.backward();grad=torch.nn.utils.clip_grad_norm_(model.parameters(),3.);assert bool(torch.isfinite(grad));torch.xpu.synchronize()
j={'passed':True,'provided_clean_used':False,'validation_audio_used':False,'optimizer_update_or_checkpoint_saved':False,'parameters':sum(p.numel() for p in model.parameters()),'crop_samples':16384,'batch':1,'finite_loss':float(loss.detach()),'finite_gradient_norm_before_clip':float(grad),'forward_backward_seconds_under_concurrent_teacher_load':time.time()-start}
(root/'gradient_smoke.json').write_text(json.dumps(j,indent=2));print(json.dumps(j),flush=True)
