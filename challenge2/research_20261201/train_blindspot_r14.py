"""Guarded masked-spectrogram Noisy-only adaptation.
Inspired by Noise2Self and masked spectrogram prediction, not full replication.
Targets are hidden coefficients of Train Noisy, never provided Clean.
Correlated noise violates exact independence; denoising-prior anchors constrain drift.
"""
import sys
from ssl_teacher_r13 import R,bridge,load_predictor
from pathlib import Path
import torch,torch.nn.functional as F,numpy as np,soundfile as sf,json,time,hashlib,argparse,math

def main():
 p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=128);a=p.parse_args();assert a.steps>=64;root=R/'noisy_adaptation_r14';assert not (root/'training_manifest.json').exists();split=json.loads((root/'split.json').read_text());assert split['complete'] and not split['provided_clean_used'] and not split['validation_audio_used'];train_names=split['noise_train'];proxy_names=[n for n in split['speech_proxy'] if split['category_by_file'][n] in split['withheld_noise_categories']][:6];assert len(proxy_names)==6 and not set(train_names)&set(proxy_names);assert all(split['category_by_file'][n] not in split['withheld_noise_categories'] and n.split('_')[0] not in split['withheld_speakers'] for n in train_names);data=Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root'])/'train/noisy';assert data.name=='noisy' and data.parent.name=='train';im=json.loads((R/'noisy_adaptation_r11/training_manifest.json').read_text());weight=R/'noisy_adaptation_r11/checkpoints'/im['selected_checkpoint'];assert im['complete'] and not im['provided_clean_used'];bridge();torch.set_num_threads(4);torch.manual_seed(614);rng=np.random.default_rng(614);teacher=load_predictor(weight).eval().requires_grad_(False);model=load_predictor(weight);model.requires_grad_(False)
 for name,p in model.named_parameters():p.requires_grad_(name.startswith(('blocks.8.','blocks.9.','deconv.')))
 learned={n for n,p in model.named_parameters() if p.requires_grad};assert any(n.startswith('blocks.8.') for n in learned) and any(n.startswith('blocks.9.') for n in learned);model.train();holder={};t_holder={}
 def hide(module,inputs):
  z=inputs[0];g=torch.Generator(device='xpu').manual_seed(holder['seed']);centres=torch.rand((z.shape[0],1,z.shape[2],z.shape[3]),device='xpu',generator=g)<.02;centres[:,:,:2,:]=False;centres[:,:,-2:,:]=False;centres[:,:,:,:3]=False;centres[:,:,:,-3:]=False;guard=F.max_pool2d(centres.float(),(3,5),stride=1,padding=(1,2))>0;holder['target']=z.detach();holder['centres']=centres;holder['guard']=guard;masked=z.masked_fill(guard,0.);assert not bool(masked.masked_select(guard.expand_as(masked)).any());return (masked,)
 model.conv.register_forward_pre_hook(hide);model.deconv.register_forward_hook(lambda m,i,o:holder.update({'prediction':o}));teacher.deconv.register_forward_hook(lambda m,i,o:t_holder.update({'prediction':o.detach()}));optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-5,weight_decay=1e-5);ema={k:v.detach().clone() for k,v in model.state_dict().items()};length=16640;audio={n:sf.read(data/n,dtype='float32')[0] for n in train_names+proxy_names};assert all(x.shape==(48000,) and np.isfinite(x).all() for x in audio.values());order=rng.permutation(train_names).tolist();out=root/'checkpoints';out.mkdir(exist_ok=True);started=time.time();history=[];used=[]
 manifest={'complete':False,'provided_clean_used':False,'validation_audio_used':False,'reference_metric_labels_used':False,'new_speech_generated':False,'source_checkpoint_sha256':hashlib.sha256(weight.read_bytes()).hexdigest(),'split_manifest_sha256':hashlib.sha256((root/'split.json').read_bytes()).hexdigest(),'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),'trainable_names':sorted(learned),'speech_train':train_names,'speech_proxy':proxy_names,'noise_train':[],'withheld_noise_categories':split['withheld_noise_categories'],'withheld_speakers':split['withheld_speakers'],'crop_samples':length,'steps':a.steps,'learning_rate':1e-5,'ema_decay':.99,'method':'Guarded hidden-Noisy complex coefficient prediction with frozen denoiser prior on visible coefficients','target':'Original Train Noisy STFT coefficients at concealed centres','mask_centre_probability':.02,'guard_patch_time_frequency_bins':[3,5],'loss':'.5 masked Noisy complex MSE + .1 visible frozen-denoiser complex MSE + .02 waveform anchor','source_data':'Existing 812 Train Noisy files, without replacement for first epoch','checkpoint_selection':'Fixed held-category Train-Noisy masked reconstruction/prior loss; no reference labels','theory_limitations':['Noise independence is approximate for correlated environmental noise','Global utterance normalization weakly couples all coefficients'],'references':['https://arxiv.org/abs/1901.11365','https://doi.org/10.1109/OJSP.2023.3343343'],'full_paper_replication':False};(root/'training_manifest.json').write_text(json.dumps(manifest,indent=2))
 def get(name,offset):return torch.from_numpy(audio[name][offset:offset+length][None].copy()).to('xpu')
 def loss_fn(y,anchor,teacher_spec):
  predicted=holder['prediction'].float();target=holder['target'].float();assert predicted.shape==target.shape==teacher_spec.shape;centres=holder['centres'].expand_as(predicted);visible=(~holder['guard']).expand_as(predicted);blind=((predicted-target).square()*centres).sum()/centres.sum().clamp_min(1)/512;prior=((predicted-teacher_spec).square()*visible).sum()/visible.sum().clamp_min(1)/512;scale=anchor.std(-1,keepdim=True).clamp_min(1e-4);wave=((y-anchor)/scale).abs().mean();return .5*blind+.1*prior+.02*wave,{'blind_noisy_mse':float(blind.detach()),'visible_prior_mse':float(prior.detach()),'waveform_anchor':float(wave.detach())}
 proxy=[]
 for index,name in enumerate(proxy_names):
  x=get(name,(48000-length)//2)
  with torch.no_grad(),torch.autocast('xpu',dtype=torch.bfloat16):anchor=teacher(x,sr=16000).float();spec=t_holder['prediction'].float()
  proxy.append((x,anchor,spec,9000+index))
 def evaluate():
  model.eval();losses=[]
  with torch.no_grad():
   for x,anchor,spec,seed in proxy:
    holder['seed']=seed
    with torch.autocast('xpu',dtype=torch.bfloat16):y=model(x,sr=16000).float();loss,details=loss_fn(y,anchor,spec)
    losses.append(float(loss))
  model.train();return float(np.mean(losses))
 baseline=evaluate();print(json.dumps({'step':0,'held_category_noisy_proxy':baseline,'not_true_reference_metrics':True}),flush=True);best=float('inf');bestfile=None
 for step in range(1,a.steps+1):
  name=order[(step-1)%len(order)];used.append(name);offset=int(rng.integers(256,48000-length-256));x=get(name,offset)
  with torch.no_grad(),torch.autocast('xpu',dtype=torch.bfloat16):anchor=teacher(x,sr=16000).float();spec=t_holder['prediction'].float()
  holder['seed']=10000+step;lr=1e-5*min(1.,step/8)*(.25+.75*.5*(1+math.cos(math.pi*step/a.steps)))
  for group in optimizer.param_groups:group['lr']=lr
  optimizer.zero_grad(set_to_none=True)
  with torch.autocast('xpu',dtype=torch.bfloat16):y=model(x,sr=16000).float();loss,details=loss_fn(y,anchor,spec)
  assert bool(torch.isfinite(loss));loss.backward();grad=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.);assert bool(torch.isfinite(grad));optimizer.step()
  with torch.no_grad():
   for k,v in model.state_dict().items():ema[k].lerp_(v,.01) if v.is_floating_point() else ema[k].copy_(v)
  entry={'step':step,'loss':float(loss.detach()),**details,'gradient_norm_before_clip':float(grad),'seconds':time.time()-started};history.append(entry)
  if step==1 or step%8==0:print(json.dumps(entry),flush=True)
  if step in [64,a.steps]:
   current={k:v.detach().clone() for k,v in model.state_dict().items()};model.load_state_dict(ema,strict=True);value=evaluate();file=f'ema_step{step:04d}.pt';torch.save({'model':{k:v.detach().cpu() for k,v in ema.items()},'provided_clean_used':False,'validation_audio_used':False,'step':step},out/file);model.load_state_dict(current,strict=True);del current;entry['held_category_noisy_proxy']=value
   if value<best:best=value;bestfile=file
   print(json.dumps({'saved':file,'held_category_noisy_proxy':value,'not_true_reference_metrics':True}),flush=True)
  (root/'training_history.json').write_text(json.dumps(history,indent=2))
 manifest.update({'complete':True,'selected_checkpoint':bestfile,'initial_held_category_proxy':baseline,'best_proxy_selection_loss':best,'sampled_training_files':used,'seconds':time.time()-started});(root/'training_manifest.json').write_text(json.dumps(manifest,indent=2));print(json.dumps({'training_complete':True,'selected':bestfile}),flush=True)
if __name__=='__main__':main()
