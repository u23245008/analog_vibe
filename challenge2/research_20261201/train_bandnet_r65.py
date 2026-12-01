"""Reference-free perceptual learning, using only Train-Noisy-derived estimates."""
import sys
from infer_gap_r6 import R
from bandnet_r65 import BandNet
import torch,torchaudio,numpy as np,json,hashlib,time,random
def main():
 root=R/'noisy_adaptation_r65';root.mkdir(exist_ok=True);assert not (root/'training_manifest.json').exists();pilot=json.loads((R/'research_r65/gradient_pilot.json').read_text());assert pilot['differentiable_waveform_input_verified'] and not pilot['provided_clean_used'];source=R/'noisy_adaptation_r60';tm=json.loads((source/'teacher_manifest.json').read_text());assert tm['complete'] and not tm['provided_clean_used'] and not tm['validation_audio_used_in_learning'];train=tm['train_files'];proxy=tm['proxy_files'];assert not set(train)&set(proxy);torch.set_num_threads(2);torch.manual_seed(650);rng=random.Random(650);waves={}
 for n in train+proxy:
  p=source/'targets'/(R/n).with_suffix('.npz').name;row=next(v for v in tm['rows'] if v['file']==n);assert hashlib.file_digest(p.open('rb'),'sha256').hexdigest()==row['target_sha256']
  with np.load(p) as z:waves[n]=z['conditioned_target'].copy()
 weights=R/'external/checkpoints/SQUIM/squim_objective_dns2020.pth';quality=torchaudio.models.squim_objective_base();quality.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True),strict=True);quality.eval().requires_grad_(False);model=BandNet();opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4);steps=128;length=16384;out=root/'checkpoints';out.mkdir(exist_ok=True);started=time.time();manifest={'complete':False,'provided_clean_used':False,'validation_audio_used':False,'reference_metric_labels_used':False,'source':'Existing Train-Noisy conditioned teacher estimates only','train_files':train,'proxy_files':proxy,'new_speech_generated':False,'model':'Own 64-band / 24-hidden-channel temporal convolution gain filter; zero initialized head','maximum_log_spectral_gain_db':1.,'maximum_extra_change_rms_fraction_before_level_restoration':.05,'phase_modified':False,'Noisy_derived_input_rms_preserved':True,'quality_model':'Frozen public TorchAudio SQUIM objective DNS2020, estimated values only','quality_weights_sha256':hashlib.file_digest(weights.open('rb'),'sha256').hexdigest(),'quality_model_parameters_trained':False,'quality_margin_estimated_PESQ':.05,'steps':steps,'length':length,'learning_rate':1e-3,'checkpoint_selection':'Train-only held-out estimated-quality and identity-regularized loss; no real PESQ/reference labels','sources':['https://docs.pytorch.org/audio/stable/tutorials/squim_tutorial.html','https://arxiv.org/abs/2111.03847'],'full_PESQNet_replication':False,'source_hashes':{n:hashlib.file_digest((R/n).open('rb'),'sha256').hexdigest() for n in ['bandnet_r65.py','train_bandnet_r65.py']},'trainable_parameters':sum(p.numel() for p in model.parameters())};(root/'training_manifest.json').write_text(json.dumps(manifest,indent=2))
 def clip(n,start=None):
  x=waves[n];start=(len(x)-length)//2 if start is None else start;return torch.from_numpy(x[start:start+length].copy())[None]
 def loss(y,x,mask,q0):
  q=quality(y);target=(q0[1]+.05).clamp(max=4.4);perceptual=(target-q[1]).relu().mean();intelligibility=5*(q0[0]-q[0]-.001).relu().mean();predicted_sdr=.02*(q0[2]-q[2]-.1).relu().mean();identity=2*(y-x).square().mean()/(x.square().mean()+1e-8);smooth=.02*((mask[:,:,1:]-mask[:,:,:-1]).square().mean()+(mask[:,1:]-mask[:,:-1]).square().mean())+.1*mask.square().mean();return perceptual+intelligibility+predicted_sdr+identity+smooth,q
 @torch.no_grad()
 def evaluate():
  model.eval();values=[];gains=[];relative=[]
  for n in proxy:
   x=clip(n);q0=quality(x);y,mask=model(x);v,q=loss(y,x,mask,q0);values.append(float(v));gains.append(float((q[1]-q0[1]).mean()));relative.append(float(((y-x).square().mean()/(x.square().mean()+1e-12)).sqrt()))
  model.train();return {'loss':float(np.mean(values)),'estimated_PESQ_gain_NOT_reference_PESQ':float(np.mean(gains)),'maximum_relative_waveform_change':max(relative)}
 def save(step,ev):
  name=f'step{step:04d}.pt';torch.save({'model':model.state_dict(),'provided_clean_used':False,'validation_audio_used':False,'step':step,'proxy':ev},out/name);return name
 x=clip(train[0]);identity,_=model(x);assert float(abs(identity-x).max())<1e-5;initial=evaluate();best=initial['loss'];selected=save(0,initial);logs=[]
 for step in range(1,steps+1):
  n=rng.choice(train);start=rng.randrange((48000-length)//128+1)*128;x=clip(n,start)
  with torch.no_grad():q0=quality(x)
  opt.zero_grad(set_to_none=True);y,mask=model(x);value,q=loss(y,x,mask,q0);assert torch.isfinite(value);value.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.);assert torch.isfinite(norm);opt.step()
  if step%16==0:print(json.dumps({'BandNet_step':step,'loss':float(value.detach()),'seconds':time.time()-started}),flush=True)
  if step%32==0:
   ev=evaluate();name=save(step,ev);logs.append({'step':step,**ev,'checkpoint':name})
   if ev['loss']<best and ev['maximum_relative_waveform_change']<=.051:best=ev['loss'];selected=name
   print(json.dumps({'BandNet_proxy':ev,'selected':selected}),flush=True)
 manifest.update(complete=True,initial_proxy=initial,selected_checkpoint=selected,best_proxy_loss=best,checkpoint_comparisons=logs,seconds=time.time()-started);(root/'training_manifest.json').write_text(json.dumps(manifest,indent=2))
if __name__=='__main__':main()
