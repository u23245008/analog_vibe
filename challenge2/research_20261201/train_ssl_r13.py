"""Late-block Noisy-only semantic adaptation with frozen robust SSL features.
Teacher features from original Train Noisy; waveform anchors from frozen R11.
No provided Clean, Validation audio or reference metric labels enter learning.
Inspired by latent-denoising adaptation, not a reproduction of LaDen.
"""
import sys
from ssl_teacher_r13 import R,W,bridge,load_ssl,features,load_predictor
from pathlib import Path
import torch,torch.nn.functional as F,numpy as np,soundfile as sf,json,time,hashlib,math,argparse

def main():
 p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=64);a=p.parse_args();assert a.steps>=32;root=R/'noisy_adaptation_r13';assert not (root/'training_manifest.json').exists();split=json.loads((root/'split.json').read_text());smoke=json.loads((root/'ssl_smoke.json').read_text());assert smoke['passed'] and split['complete'] and not split['provided_clean_used'] and not split['validation_audio_used'];data=Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root'])/'train/noisy';assert data.name=='noisy' and data.parent.name=='train';init_root=R/'noisy_adaptation_r11';im=json.loads((init_root/'training_manifest.json').read_text());weight=init_root/'checkpoints'/im['selected_checkpoint'];assert im['complete'] and not im['provided_clean_used'];bridge();torch.set_num_threads(4);torch.manual_seed(513);rng=np.random.default_rng(513)
 teacher=load_predictor(weight).eval().requires_grad_(False);model=load_predictor(weight);model.requires_grad_(False)
 for name,param in model.named_parameters():param.requires_grad_(name.startswith(('blocks.8.','blocks.9.','deconv.')))
 learned={name for name,param in model.named_parameters() if param.requires_grad};assert learned;model.train();ssl=load_ssl();optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=5e-6,weight_decay=1e-5);ema={k:v.detach().clone() for k,v in model.state_dict().items()};windows={n:torch.hann_window(n,device='xpu') for n in [256,512,1024]};length=16640
 speech={n:sf.read(data/n,dtype='float32')[0] for n in split['speech_train']+split['speech_proxy']};noises={n:sf.read(R/split['noise_bank_root']/'residuals'/n,dtype='float32')[0] for n in split['noise_train']};assert all(x.shape==(48000,) and np.isfinite(x).all() for x in list(speech.values())+list(noises.values()));assert all(split['category_by_file'][n] not in split['withheld_noise_categories'] for n in split['speech_train']+split['noise_train']);assert not set(split['speech_train'])&set(split['speech_proxy']);assert all(n.split('_')[0] not in split['withheld_speakers'] for n in split['speech_train']+split['noise_train']);out=root/'checkpoints';out.mkdir(exist_ok=True);started=time.time();history=[]
 manifest={'complete':False,'provided_clean_used':False,'validation_audio_used':False,'reference_metric_labels_used':False,'new_speech_generated':False,'source_checkpoint_sha256':hashlib.sha256(weight.read_bytes()).hexdigest(),'SSL_checkpoint_sha256':hashlib.sha256((W/'DeWavLM-Omni.pt').read_bytes()).hexdigest(),'SSL_source':'https://github.com/Xiaobin-Rong/gap-urgenet','SSL_frozen':True,'split_manifest_sha256':hashlib.sha256((root/'split.json').read_bytes()).hexdigest(),'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),'trainable_names':sorted(learned),'frozen_early_blocks':list(range(8)),'steps':a.steps,'learning_rate':5e-6,'ema_decay':.98,'crop_samples':length,'speech_train':split['speech_train'],'speech_proxy':split['speech_proxy'],'noise_train':split['noise_train'],'withheld_noise_categories':split['withheld_noise_categories'],'withheld_speakers':split['withheld_speakers'],'teacher_features':'Frozen DeWavLM layer24 of original Train Noisy, never supplied Clean','waveform_anchor':'Frozen own R11 prediction on the same Train Noisy','augmentation':'Extra existing Train-Noisy residual at 10..25dB relative Noisy power on half of steps; denoised-input identity on every fourth step','loss':'2*voiced feature cosine + .15 compressed multi-resolution spectral anchor + .02 waveform anchor + .05 log-envelope anchor','checkpoint_selection':'Smallest fixed Train-Noisy-heldout content+anchor proxy loss; no reference labels','inspiration':'https://arxiv.org/abs/2509.04280','full_paper_replication':False};(root/'training_manifest.json').write_text(json.dumps(manifest,indent=2))
 def tensor_crop(name,offset):return torch.from_numpy(speech[name][offset:offset+length][None].copy()).to('xpu')
 def prepare(x):
  with torch.no_grad(),torch.autocast('xpu',dtype=torch.bfloat16):anchor=teacher(x,sr=16000).float();target=features(ssl,x).detach()
  pad=(-length+80)%320;frames=F.avg_pool1d(F.pad(anchor,(0,pad)).square().unsqueeze(1),400,320).squeeze(1).sqrt();gate=(frames/(frames.max(-1,keepdim=True).values*.2+1e-5)).clamp(0,1).square();assert gate.shape==target.shape[:2];return anchor,target,gate
 def criterion(y,anchor,target,gate):
  f=features(ssl,y);content=((1-F.cosine_similarity(f,target,dim=-1))*gate).sum()/gate.sum().clamp_min(1.);scale=anchor.std(-1,keepdim=True).clamp_min(1e-4);a0=anchor/scale;y0=y/scale;spectral=0
  for n in [256,512,1024]:
   P=torch.stft(y0.float(),n,n//4,window=windows[n],return_complex=True);T=torch.stft(a0.float(),n,n//4,window=windows[n],return_complex=True);compress=lambda z:z*(z.real.square()+z.imag.square()+1e-6).pow(-.35);p,t=compress(P),compress(T);spectral=spectral+(.25*abs(p-t).mean()+.75*abs(abs(p)-abs(t)).mean())/3
  ep=F.avg_pool1d(y0.square().unsqueeze(1),320,160).clamp_min(1e-6);et=F.avg_pool1d(a0.square().unsqueeze(1),320,160).clamp_min(1e-6);envelope=(ep.log()-et.log()).abs().mean();loss=2*content+.15*spectral+.02*abs(y0-a0).mean()+.05*envelope;return loss,{'content':float(content.detach()),'spectral_anchor':float(spectral.detach()),'envelope_anchor':float(envelope.detach())}
 proxy_names=[n for n in split['speech_proxy'] if split['category_by_file'][n] in split['withheld_noise_categories']][:6];assert len(proxy_names)==6;proxy=[]
 for name in proxy_names:
  x=tensor_crop(name,(48000-length)//2);anchor,target,gate=prepare(x);proxy.append((x,anchor,target,gate))
 def evaluate():
  model.eval();rows=[]
  with torch.no_grad():
   for x,anchor,target,gate in proxy:
    with torch.autocast('xpu',dtype=torch.bfloat16):y=model(x,sr=16000).float();loss,details=criterion(y,anchor,target,gate)
    rows.append(float(loss))
  model.train();return float(np.mean(rows))
 initial_proxy=evaluate();best=float('inf');bestfile=None;print(json.dumps({'step':0,'held_category_proxy':initial_proxy,'not_true_reference_metrics':True}),flush=True)
 for step in range(1,a.steps+1):
  name=str(rng.choice(split['speech_train']));offset=int(rng.integers(256,48000-length-256));x=tensor_crop(name,offset);anchor,target,gate=prepare(x);input_audio=x
  if step%4==0:input_audio=anchor.detach()
  elif step%2==0:
   noise=noises[str(rng.choice(split['noise_train']))];start=int(rng.integers(0,48000-length));n=torch.from_numpy(noise[start:start+length][None].copy()).to('xpu');n=n-n.mean();n*=x.square().mean().sqrt()/n.square().mean().clamp_min(1e-12).sqrt()*10**(-float(rng.uniform(10,25))/20);input_audio=x+n
  lr=5e-6*min(1.,step/8)*(.25+.75*.5*(1+math.cos(math.pi*step/a.steps)))
  for group in optimizer.param_groups:group['lr']=lr
  optimizer.zero_grad(set_to_none=True)
  with torch.autocast('xpu',dtype=torch.bfloat16):y=model(input_audio,sr=16000).float();loss,details=criterion(y,anchor,target,gate)
  assert bool(torch.isfinite(loss));loss.backward();gradient=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.);assert bool(torch.isfinite(gradient));optimizer.step()
  with torch.no_grad():
   for k,v in model.state_dict().items():ema[k].lerp_(v,.02) if v.is_floating_point() else ema[k].copy_(v)
  entry={'step':step,'loss':float(loss.detach()),**details,'gradient_norm_before_clip':float(gradient),'seconds':time.time()-started};history.append(entry)
  if step==1 or step%4==0:print(json.dumps(entry),flush=True)
  if step in [32,a.steps]:
   current={k:v.detach().clone() for k,v in model.state_dict().items()};model.load_state_dict(ema,strict=True);value=evaluate();file=f'ema_step{step:04d}.pt';torch.save({'model':{k:v.detach().cpu() for k,v in ema.items()},'provided_clean_used':False,'validation_audio_used':False,'step':step},out/file);model.load_state_dict(current,strict=True);del current;entry['held_category_proxy']=value
   if value<best:best=value;bestfile=file
   print(json.dumps({'saved':file,'held_category_proxy':value,'not_true_reference_metrics':True}),flush=True)
  (root/'training_history.json').write_text(json.dumps(history,indent=2))
 manifest.update({'complete':True,'initial_held_category_proxy':initial_proxy,'best_proxy_selection_loss':best,'selected_checkpoint':bestfile,'seconds':time.time()-started});(root/'training_manifest.json').write_text(json.dumps(manifest,indent=2));print(json.dumps({'training_complete':True,'selected':bestfile}),flush=True)
if __name__=='__main__':main()
