"""Frozen conditioned-teacher Train-Noisy-only adaptation; never loads scoring labels."""
import sys
from infer_gap_r6 import R,W,bridge,strict_constructor
from infer_student_r8 import install_exact_istft_length
from pathlib import Path
import json,time,hashlib,random,math
import torch,numpy as np,soundfile as sf

def main():
 root=R/'noisy_adaptation_r60';tm=json.loads((root/'teacher_manifest.json').read_text());assert tm['complete'] and tm['enough_reliable_proxy_examples'] and not tm['provided_clean_used'] and not tm['validation_audio_used_in_learning'];assert not set(tm['train_files'])&set(tm['proxy_files']);assert tm['reliable_train_files'];out=root/'checkpoints';out.mkdir(exist_ok=True);assert not (root/'training_manifest.json').exists();bridge();torch.set_num_threads(4);torch.manual_seed(470);rng=random.Random(470)
 from models.predictor.tfgridnet import TFGridNet
 install_exact_istft_length(TFGridNet);strict_constructor(TFGridNet);model=TFGridNet.from_pretrained(W/'Predictor.pt');source=R/'noisy_adaptation_r11/checkpoints/ema_step0192.pt';init=torch.load(source,map_location='cpu',weights_only=True,mmap=True);assert not init['provided_clean_used'] and not init['validation_audio_used'];model.load_state_dict(init['model'],strict=True);del init;prefixes=tuple(f'blocks.{i}.' for i in range(4,10))+('deconv.',);trainable=[]
 for n,p in model.named_parameters():p.requires_grad_(n.startswith(prefixes));trainable.extend([n] if p.requires_grad else [])
 assert trainable;model.to('xpu');ema={k:v.detach().clone() for k,v in model.state_dict().items()};optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=6e-6,weight_decay=1e-5);window=torch.hann_window(512,device='xpu');cache={};length=24576;steps=320;manifest={'complete':False,'provided_clean_used':False,'validation_audio_used':False,'reference_metric_labels_used':False,'new_speech_generated':False,'source_checkpoint_sha256':hashlib.file_digest(source.open('rb'),'sha256').hexdigest(),'trainable_names':trainable,'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),'steps':steps,'lr':6e-6,'crop_length':length,'train_files':tm['train_files'],'proxy_files':tm['proxy_files'],'withheld_noise_categories':tm['withheld_noise_categories'],'withheld_speakers':tm['withheld_speakers'],'target':'Bounded conditioned frozen teacher estimates made from existing Train Noisy only','loss':'0.55 complex STFT MSE + 0.25 compressed magnitude L1 + 0.15 teacher waveform MSE + 0.05 anchor waveform MSE; periodic estimated-speech identity','checkpoint_selection':'Lowest Train-only held-out conditioned-teacher proxy loss subject to <=1dB level change on excluded Train-Noisy guard; no Validation or PESQ labels','source_hashes':{n:hashlib.file_digest((R/n).open('rb'),'sha256').hexdigest() for n in ['train_conditioned_r60.py','prepare_conditioned_teacher_r60.py']}}
 (root/'training_manifest.json').write_text(json.dumps(manifest,indent=2));data=Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root']);noise_root=R/'noisy_only_cache/train_noise_bank_r9/residuals';noise_cache={};started=time.time()
 def load(name):
  if name not in cache:
   path=root/'targets'/(Path(name).stem+'.npz');entry=next(v for v in tm['rows'] if v['file']==name);assert hashlib.file_digest(path.open('rb'),'sha256').hexdigest()==entry['target_sha256'];z=np.load(path);cache[name]={k:z[k].copy() for k in z.files};z.close()
  return cache[name]
 def crop(name,start=None):
  d=load(name);start=((48000-length)//256)*128 if start is None else start;frame=start//128;parts=[torch.from_numpy(d[k][start:start+length].copy())[None].to('xpu') for k in ['original_noisy','anchor_speech','conditioned_target']];mask=torch.from_numpy(d['confidence_mask'][:,frame:frame+length//128+1].copy())[None].to('xpu');assert mask.shape[-1]==length//128+1;mask[:,:,:3]=0;mask[:,:,-3:]=0;return (*parts,mask)
 def spect(x):return torch.stft(x.float(),512,128,window=window,return_complex=True)/math.sqrt(512)
 def loss(pred,x,g,target,mask):
  scale=x.square().mean(dim=1,keepdim=True).sqrt().clamp_min(1e-4);P,T,G=[spect(v/scale) for v in [pred,target,g]];spectral=abs(P-T).square().mean();compressed=(abs(P).clamp_min(1e-5).pow(.3)-abs(T).clamp_min(1e-5).pow(.3)).abs().mean();wave=((pred-target)/scale).square().mean();anchor=((pred-g)/scale).square().mean();return .55*spectral+.25*compressed+.15*wave+.05*anchor
 @torch.no_grad()
 def evaluate():
  model.eval();scores=[];levels=[]
  for name in tm['proxy_files']:
   x,g,t,m=crop(name)
   with torch.autocast('xpu',dtype=torch.bfloat16):y=model(x,sr=16000)
   scores.append(float(loss(y.float(),x,g,t,m)))
  for name in tm['unseen_guard_files'][:6]:
   x,g,t,m=crop(name)
   with torch.autocast('xpu',dtype=torch.bfloat16):y=model(x,sr=16000)
   levels.append(float(20*torch.log10(y.float().square().mean().sqrt().clamp_min(1e-8))))
  model.train();return float(np.mean(scores)),np.array(levels)
 def save(step,score):
  name=f'ema_step{step:04d}.pt';torch.save({'model':{k:v.detach().cpu().clone() for k,v in ema.items()},'step':step,'provided_clean_used':False,'validation_audio_used':False,'reference_metric_labels_used':False,'proxy_loss':score},out/name);return name
 initial_proxy,initial_levels=evaluate();best=initial_proxy;bestfile=save(0,best);beststep=0;logs=[];print(json.dumps({'initial_proxy_loss':best,'train_files':len(tm['train_files']),'reliable_train_files':len(tm['reliable_train_files']),'trainable_parameters':manifest['trainable_parameters']}),flush=True)
 for step in range(1,steps+1):
  name=rng.choice(tm['reliable_train_files'] if step%2==0 else tm['train_files']);start=rng.randrange((48000-length)//128+1)*128;x,g,t,m=crop(name,start)
  if step%8==0:x=g.clone();t=g.clone();m=torch.ones_like(m)
  elif step%4==0:
   n=rng.choice(tm['noise_train'])
   if n not in noise_cache:noise_cache[n]=sf.read(noise_root/n,dtype='float32')[0]
   z=noise_cache[n];i=rng.randrange(len(z)-length+1);z=torch.from_numpy(z[i:i+length].copy())[None].to('xpu');gain=x.square().mean().sqrt()/(z.square().mean().sqrt().clamp_min(1e-6)*10**(rng.uniform(15,25)/20));x=x+z*gain
  lr=6e-6*min(1.,step/16)*(.2+.8*.5*(1+math.cos(math.pi*step/steps)))
  for group in optimizer.param_groups:group['lr']=lr
  optimizer.zero_grad(set_to_none=True)
  with torch.autocast('xpu',dtype=torch.bfloat16):pred=model(x,sr=16000)
  value=loss(pred.float(),x,g,t,m);assert torch.isfinite(value);value.backward();norm=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.);assert torch.isfinite(norm);optimizer.step()
  with torch.no_grad():
   state=model.state_dict()
   for n in trainable:ema[n].lerp_(state[n],.01)
  if step%16==0:print(json.dumps({'step':step,'loss':float(value.detach()),'lr':lr,'seconds':time.time()-started}),flush=True)
  if step%64==0:
   original={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};model.load_state_dict(ema,strict=True);score,levels=evaluate();drift=float(max(abs(levels-initial_levels)));candidate=save(step,score);logs.append({'step':step,'proxy_loss':score,'max_guard_level_change_db':drift,'checkpoint':candidate})
   if score<best and drift<=1.:best=score;bestfile=candidate;beststep=step
   model.load_state_dict(original,strict=True);del original;print(json.dumps({'checkpoint_step':step,'proxy_loss':score,'guard_db':drift,'selected':bestfile}),flush=True)
 manifest.update(complete=True,selected_checkpoint=bestfile,selected_step=beststep,initial_proxy_loss=initial_proxy,best_proxy_loss=best,checkpoint_comparisons=logs,seconds=time.time()-started);(root/'training_manifest.json').write_text(json.dumps(manifest,indent=2));print(json.dumps({'training_complete':True,'selected_step':beststep,'selected':bestfile,'initial_proxy':initial_proxy,'best_proxy':best,'seconds':time.time()-started}),flush=True)
if __name__=='__main__':
 from xpu_lease import exclusive_xpu
 with exclusive_xpu():main()
