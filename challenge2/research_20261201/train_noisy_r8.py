"""Full-network Noisy-only frozen-teacher remix adaptation of public GAP Predictor.
All targets are independently generated estimates of Train/Noisy. No supplied
Clean, Validation audio, reference metrics or course answer code is accessed.
Bounded DNF/OA target correction is in prepare_teacher_r7.py; this is not a full
SNOAR replication (teacher is frozen, losses differ, EMA is a student average).
"""
import sys
from infer_gap_r6 import R,W,bridge,strict_constructor
from pathlib import Path
import torch,numpy as np,json,hashlib,time,argparse,random
def main():
 p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=256);p.add_argument('--batch',type=int,default=2);p.add_argument('--length',type=int,default=8192);p.add_argument('--lr',type=float,default=2e-5);p.add_argument('--head-only',action='store_true');a=p.parse_args();assert a.steps>=1 and a.batch>=1 and a.length%256==0
 teacher_root=R/'noisy_adaptation_r7';root=R/'noisy_adaptation_r8';root.mkdir(exist_ok=True);deadline=time.time()+2400
 while True:
  try:m=json.loads((teacher_root/'teacher_manifest.json').read_text())
  except json.JSONDecodeError:time.sleep(.2);continue
  if m['complete']:break
  assert time.time()<deadline,'Teacher not complete';time.sleep(1)
 assert m['provided_clean_used'] is False and m['validation_audio_used'] is False and Path(m['input_root']).name=='noisy' and Path(m['input_root']).parent.name=='train'
 names=m['input_files'];assert len(names)==192
 sources=[]
 for n in names:
  with np.load(teacher_root/m.get('pseudo_sources_dir','pseudo_sources')/(Path(n).stem+'.npz')) as f:sources.append((f['pseudo_speech'].copy(),f['pseudo_noise'].copy()))
 assert all(s.shape==n.shape==(48000,) and np.isfinite(s).all() and np.isfinite(n).all() for s,n in sources)
 seed=53;random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.set_num_threads(4);rng=np.random.default_rng(seed);bridge()
 from models.predictor.tfgridnet import TFGridNet
 strict_constructor(TFGridNet);model=TFGridNet.from_pretrained(W/'Predictor.pt',frozen=False).to('xpu');model.requires_grad_(True);model.train()
 if a.head_only:
  prefix=f'blocks.{model.n_layers-1}.'
  for n,p in model.named_parameters():p.requires_grad_(n.startswith('deconv.') or (n.startswith(prefix) and '.attn_' in n))
  model.eval() # Fixed recurrent backbone; gradient remains enabled for learned head.
 learned={n for n,p in model.named_parameters() if p.requires_grad};assert learned
 optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=a.lr,weight_decay=1e-5)
 ema={k:v.detach().clone() for k,v in model.state_dict().items()};out=root/'checkpoints';out.mkdir(exist_ok=True);assert not (root/'training_manifest.json').exists(),'Use an explicitly new run or resume, never overwrite training evidence'
 manifest={'complete':False,'provided_clean_used':False,'validation_audio_used':False,'reference_metric_labels_used':False,'training_files':names[:168],'heldout_noisy_proxy_files':names[168:],'targets':'Bounded-DNF/OA-corrected public-model estimates generated from Train/Noisy only','method':'Fixed predictive ensemble remix distillation with pseudo-speech identity regularization','source_checkpoint_sha256':hashlib.sha256((W/'Predictor.pt').read_bytes()).hexdigest(),'teacher_manifest_sha256':hashlib.sha256((teacher_root/'teacher_manifest.json').read_bytes()).hexdigest(),'seed':seed,'steps':a.steps,'batch':a.batch,'crop_samples':a.length,'learning_rate':a.lr,'ema_decay':.99,'identity_every_steps':4,'loss':'Multi-resolution compressed complex L1 + .1 waveform L1 + .01 speech/noise negative SI-SDR; pseudo targets only','checkpoint_selection':'Lowest heldout deterministic remixed pseudo-target loss, no true reference data','full_SNOAR_replication':False}
 (root/'training_manifest.json').write_text(json.dumps(manifest,indent=2));history=[];windows={n:torch.hann_window(n,device='xpu') for n in [256,512]};started=time.time()
 manifest.update({'head_only':a.head_only,'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),'trainable_names':sorted(learned),'fixed_backbone_eval_flags':a.head_only})
 def sisdr(pred,target):
  pred=pred-pred.mean(-1,keepdim=True);target=target-target.mean(-1,keepdim=True);proj=(pred*target).sum(-1,keepdim=True)/(target.square().sum(-1,keepdim=True)+1e-6)*target
  return -10*torch.log10((proj.square().sum(-1)+1e-6)/((pred-proj).square().sum(-1)+1e-6)).mean()
 def loss_fn(pred,target,mix,identity=False):
  loss=.1*(pred-target).abs().mean()
  for n in [256,512]:
   P=torch.stft(pred,n,n//4,window=windows[n],return_complex=True);T=torch.stft(target,n,n//4,window=windows[n],return_complex=True)
   compress=lambda z:z*(z.real.square()+z.imag.square()+1e-6).pow(-.35)
   loss=loss+.5*(compress(P)-compress(T)).abs().mean()
  loss=loss+.01*sisdr(pred,target)
  if not identity:loss=loss+.01*sisdr(mix-pred,mix-target)
  return loss
 def tensor_pair(i,j,centre=False):
  s=sources[i][0];noise=sources[j][1]
  if centre:offset=(len(s)-a.length)//2;noffset=(len(noise)-a.length)//2;gain=1.
  else:offset=int(rng.integers(256,len(s)-a.length-256));noffset=int(rng.integers(256,len(noise)-a.length-256));gain=float(np.exp(rng.uniform(-.5,.4)))
  target=s[offset:offset+a.length].copy();mix=target+gain*noise[noffset:noffset+a.length]
  return mix,target
 def heldout():
  model.eval();values=[]
  with torch.inference_mode():
   for i in range(168,192,a.batch):
    pairs=[tensor_pair(k,168+(k-168+7)%24,centre=True) for k in range(i,min(i+a.batch,192))];x=torch.from_numpy(np.stack([v[0] for v in pairs])).to('xpu');t=torch.from_numpy(np.stack([v[1] for v in pairs])).to('xpu');scale=x.std(-1,keepdim=True).clamp_min(1e-4);x=x/scale;t=t/scale;y=model(x,sr=16000);values.append(float(loss_fn(y,t,x)))
  model.train(not a.head_only);return float(np.mean(values))
 baseline_proxy=heldout();best=float('inf');bestfile=None;print(json.dumps({'step':0,'heldout_pseudo_target_loss':baseline_proxy,'not_true_reference_metric':True}),flush=True)
 for step in range(1,a.steps+1):
  identity=step%4==0;mixtures=[];targets=[]
  for _ in range(a.batch):
   i,j=rng.choice(168,size=2,replace=False);x,t=tensor_pair(int(i),int(j));x=t.copy() if identity else x;mixtures.append(x);targets.append(t)
  x=torch.from_numpy(np.stack(mixtures)).to('xpu');t=torch.from_numpy(np.stack(targets)).to('xpu');scale=x.std(-1,keepdim=True).clamp_min(1e-4);x=x/scale;t=t/scale
  optimizer.zero_grad(set_to_none=True);y=model(x,sr=16000);loss=loss_fn(y,t,x,identity);assert bool(torch.isfinite(loss));loss.backward();grad=torch.nn.utils.clip_grad_norm_(model.parameters(),3.);assert bool(torch.isfinite(grad));optimizer.step()
  with torch.no_grad():
   for k,v in model.state_dict().items():
    if k in learned:ema[k].lerp_(v,.01) if v.is_floating_point() else ema[k].copy_(v)
  entry={'step':step,'loss':float(loss.detach()),'gradient_norm_before_clip':float(grad),'seconds':time.time()-started};history.append(entry)
  if step==1 or step%8==0:print(json.dumps(entry),flush=True)
  if step in [64,128,a.steps]:
   raw={k:v.detach().clone() for k,v in model.state_dict().items()};model.load_state_dict(ema,strict=True);proxy=heldout();filename=f'ema_step{step:04d}.pt';torch.save({'model':{k:v.detach().cpu() for k,v in ema.items()},'step':step,'provided_clean_used':False,'validation_audio_used':False,'teacher_manifest_sha256':manifest['teacher_manifest_sha256']},out/filename);model.load_state_dict(raw,strict=True);del raw;entry['heldout_pseudo_target_loss']=proxy
   if proxy<best:best=proxy;bestfile=filename
   print(json.dumps({'saved':filename,'heldout_pseudo_target_loss':proxy,'not_true_reference_metric':True}),flush=True)
  (root/'training_history.json').write_text(json.dumps(history,indent=2))
 manifest.update({'complete':True,'seconds':time.time()-started,'baseline_heldout_pseudo_loss':baseline_proxy,'best_heldout_pseudo_loss':best,'selected_checkpoint':bestfile});(root/'training_manifest.json').write_text(json.dumps(manifest,indent=2));print(json.dumps({'training_complete':True,'selected':bestfile}),flush=True)
if __name__=='__main__':main()
