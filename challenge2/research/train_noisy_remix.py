import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
"""Noisy-only first-stage remix self-training, inspired by RemixIT.
Inputs: cached estimates produced exclusively from Train/Noisy.
No supplied Clean, no Validation audio, no PESQ labels or critic training.
"""
from pathlib import Path
import sys
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import json,time,hashlib,random,argparse
import types
import numpy as np
import torch
from external.zipenhancer.core import ZipEnhancer,AttrDict,mag_pha_stft,mag_pha_istft

def enable_stable_activations():
 # The public inference helper masks exp overflow in forward with where(),
 # but its unused exp branch can still produce 0*inf in backward. Softplus
 # evaluates the same log(1+exp()) function without that overflow.
 from external.zipenhancer.zipenhancer_layers import scaling
 scaling.SwooshLForward=lambda x:torch.nn.functional.softplus(x-4.)-.08*x-.035
 scaling.SwooshRForward=lambda x:torch.nn.functional.softplus(x-1.)-.08*x-.313261687

class StableAngle(torch.autograd.Function):
 @staticmethod
 def forward(ctx,y,x):ctx.save_for_backward(y,x);return torch.atan2(y,x)
 @staticmethod
 def backward(ctx,grad):
  y,x=ctx.saved_tensors;den=(x.square()+y.square()).clamp_min(1e-6)
  return grad*x/den,-grad*y/den

def stable_phase_forward(self,x):
 if self.dense_block is not None:x=self.dense_block(x)
 x=self.phase_conv(x);return StableAngle.apply(self.phase_conv_i(x),self.phase_conv_r(x))

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--resume-debug',action='store_true');args=parser.parse_args()
 root=R/'noisy_selftrain';manifest=json.loads((root/'teacher_manifest.json').read_text());assert manifest['completed'] and manifest['provided_clean_used'] is False
 assert Path(manifest['input_root']).name=='noisy' and Path(manifest['input_root']).parent.name=='train'
 seed=41;random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.set_num_threads(4);rng=np.random.default_rng(seed)
 enable_stable_activations()
 names=manifest['input_files'];arrays=[]
 for name in names:
  with np.load(root/'pseudo_sources'/(Path(name).stem+'.npz')) as item:arrays.append((item['pseudo_speech'].copy(),item['pseudo_noise'].copy()))
 assert len(arrays)==192 and all(s.shape==n.shape and len(s)>=24000 for s,n in arrays)
 train_count=168;steps=128;batch=2;length=24000;checkpoints={64,128};device=torch.device('xpu')
 folder=R/'external/checkpoints/ZipEnhancer_16K';config=json.loads((folder/'configuration.json').read_text())['model'];model=ZipEnhancer(AttrDict(config));weight=folder/'pytorch_model.bin';ck=torch.load(weight,map_location='cpu',weights_only=True);state=ck['generator'] if 'generator' in ck else {k.removeprefix('model.'):v for k,v in ck['state_dict'].items()};model.load_state_dict(state,strict=True);model.to(device)
 # eval() disables unsupported fused training-only/dropout paths in the public
 # inference implementation. Autograd is enabled and Adam updates parameters.
 model.eval();optimizer=torch.optim.AdamW(model.parameters(),lr=2e-5,weight_decay=1e-4)
 # Identical forward atan2, bounded derivative near a zero complex estimate.
 # Inference uses the original decoder; no parameter/state names are changed.
 model.phase_decoder.forward=types.MethodType(stable_phase_forward,model.phase_decoder)
 output=root/'checkpoints';output.mkdir(exist_ok=True)
 record={'method':'first-stage Noisy-only pseudo-source remix adaptation (RemixIT-inspired, fixed ensemble teacher)','provided_clean_used':False,'validation_audio_used':False,'real_pesq_labels_used':False,'seed':seed,'steps':steps,'batch':batch,'crop_samples':length,'learning_rate':2e-5,'observation_residual_adding':.03,'source_checkpoint_sha256':hashlib.sha256(weight.read_bytes()).hexdigest(),'training_files':names[:train_count],'heldout_noisy_proxy_files':names[train_count:],'model_config':config,'completed':False,'training_forward_mode':'eval flags with autograd enabled; dropout disabled, model parameters updated','loss':'compressed complex L1 + .2 magnitude L1 + .05 waveform L1, against Noisy-derived pseudo speech plus 3% original residual only','references':['https://arxiv.org/abs/2202.08862','https://arxiv.org/abs/2610.20863']}
 (root/'training_manifest.json').write_text(json.dumps(record,indent=2));history=[];start=time.time()
 record['phase_backward_squared_norm_floor']=1e-6;record['phase_forward_unchanged']=True;record['activation_stability_fix']='Equivalent softplus form replaces overflow-prone log(1+exp()) forward helpers';record['resumed_safe_step56']=args.resume_debug
 first_step=1
 if args.resume_debug:
  saved=torch.load(root/'debug_resume.pt',map_location='cpu',weights_only=True);model.load_state_dict(saved['model'],strict=True);optimizer.load_state_dict(saved['optimizer']);rng.bit_generator.state=saved['numpy_rng'];torch.set_rng_state(saved['torch_rng']);torch.xpu.set_rng_state(saved['xpu_rng']);history=saved['history'];first_step=saved['step']+1
 for step in range(first_step,steps+1):
  torch.autograd.set_detect_anomaly(step==57)
  mixtures=[];targets=[]
  for _ in range(batch):
   i,j=rng.choice(train_count,size=2,replace=False);s=arrays[i][0]+.03*arrays[i][1];n=arrays[j][1];si=int(rng.integers(0,len(s)-length+1));ni=int(rng.integers(0,len(n)-length+1));target=s[si:si+length];noise=n[ni:ni+length];scale=float(np.exp(rng.uniform(-.7,.35)))
   mixture=target.copy() if step%8==0 else target+scale*noise
   mixtures.append(mixture);targets.append(target)
  x=torch.from_numpy(np.stack(mixtures)).to(device);target=torch.from_numpy(np.stack(targets)).to(device);norm=(length/x.square().sum(-1).clamp_min(1e-10)).sqrt()[:,None];x=x*norm;target=target*norm
  with torch.no_grad():tm,tp,tc=mag_pha_stft(target,400,100,400,compress_factor=.3)
  optimizer.zero_grad(set_to_none=True);m,p,_=mag_pha_stft(x,400,100,400,compress_factor=.3);pred=model(m,p);wave=mag_pha_istft(pred[0],pred[1],400,100,400,compress_factor=.3)
  loss=(pred[2]-tc).abs().mean()+.2*(pred[0]-tm).abs().mean()+.05*(wave-target).abs().mean()
  assert torch.isfinite(loss);loss.backward();grad=torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
  if not torch.isfinite(grad):
   (root/'nonfinite_gradient.json').write_text(json.dumps({'step':step,'loss':float(loss.detach().cpu()),'optimizer_step_was_skipped':True,'training_aborted':True,'provided_clean_used':False}));raise RuntimeError('Non-finite gradient; no optimizer update applied')
  optimizer.step()
  value=float(loss.detach().cpu());history.append({'step':step,'pseudo_target_loss':value,'gradient_norm':float(grad.detach().cpu())})
  if step==1 or step%8==0:print(json.dumps({'step':step,'of':steps,'pseudo_loss':value,'seconds':time.time()-start}),flush=True)
  if step==56:
   torch.save({'model':{k:v.detach().cpu() for k,v in model.state_dict().items()},'optimizer':optimizer.state_dict(),'numpy_rng':rng.bit_generator.state,'torch_rng':torch.get_rng_state(),'xpu_rng':torch.xpu.get_rng_state(),'step':step,'history':history,'provided_clean_used':False},root/'debug_resume.pt')
  if step in checkpoints:
   torch.save({'model':{k:v.detach().cpu() for k,v in model.state_dict().items()},'step':step,'provided_clean_used':False,'method':record['method'],'model_config':config},output/f'step{step}.pt')
 record['completed']=True;record['seconds']=time.time()-start;(root/'training_manifest.json').write_text(json.dumps(record,indent=2));(root/'training_loss.json').write_text(json.dumps(history,indent=2));print('Noisy-only adaptation finished; no reference scoring was run during training.',flush=True)
if __name__=='__main__':main()
