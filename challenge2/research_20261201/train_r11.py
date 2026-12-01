"""Train-Noisy-only domain adaptation with balanced remixing and N2N regularization.
All speech targets are frozen-model estimates with bounded original-Noisy detail.
No supplied Clean, Validation audio, reference scores or course answer code.
Inspired by RemixIT / Remixed2Remixed, with different losses and fixed teacher.
"""
import sys
from infer_gap_r6 import R,W,bridge,strict_constructor
from pathlib import Path
import json,time,hashlib,argparse,random,math
import torch,numpy as np,soundfile as sf
from scipy.signal import stft,istft
from scipy.ndimage import gaussian_filter

def main():
 p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=256);p.add_argument('--length',type=int,default=16384);p.add_argument('--lr',type=float,default=1e-5);p.add_argument('--detail',type=float,default=.08);p.add_argument('--tag',default='noisy_adaptation_r11');a=p.parse_args();assert a.steps>=64 and a.length%256==0 and a.length<=32768 and 0<=a.detail<=.15 and Path(a.tag).name==a.tag
 root=R/a.tag;root.mkdir(exist_ok=True);assert not (root/'training_manifest.json').exists();split_root=R/'noisy_adaptation_r11';split=json.loads((split_root/'split.json').read_text());precision=json.loads((split_root/'precision_smoke.json').read_text());assert split['complete'] and not split['provided_clean_used'] and not split['validation_audio_used'] and precision['passed'];data=Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root'])/'train/noisy';assert data.name=='noisy' and data.parent.name=='train';teacher=R/split['teacher_root']/split['teacher_dir'];bank=R/split['noise_bank_root']/'residuals'
 names=split['speech_train']+split['speech_proxy'];speech={};original={};target_diagnostics=[]
 for n in names:
  x,sr=sf.read(data/n,dtype='float32');assert sr==16000 and x.shape==(48000,)
  with np.load(teacher/(Path(n).stem+'.npz')) as f:s=f['pseudo_speech'].copy();native=f['raw_consensus'].copy()
  if a.detail:
   S=stft(s,nperseg=400,noverlap=300)[2];N=stft(x-native,nperseg=400,noverlap=300)[2];ps=gaussian_filter(abs(S)**2,(1.,2.));pn=gaussian_filter(abs(N)**2,(1.,2.));mask=(ps/(ps+pn+1e-12))**2;delta=a.detail*mask*N;delta*=np.minimum(1.,.1*abs(S)/(abs(delta)+1e-12));t=istft(S+delta,nperseg=400,noverlap=300)[1][:48000];t*=np.sqrt((np.mean(s.astype('float64')**2)+1e-20)/(np.mean(t.astype('float64')**2)+1e-20));s=t.astype('float32')
  assert np.isfinite(s).all();speech[n]=s;original[n]=x;target_diagnostics.append({'file':n,'pseudo_target_rms':float(np.sqrt(np.mean(s*s)))})
 noise={}
 for n in split['noise_train']+split['noise_unseen_proxy']:
  x,sr=sf.read(bank/n,dtype='float32');assert sr==16000 and x.shape==(48000,);noise[n]=(x-x.mean()).astype('float32')
 train_names=split['speech_train'];proxy_names=split['speech_proxy'];noise_train=split['noise_train'];noise_unseen=split['noise_unseen_proxy'];assert not set(train_names)&set(proxy_names) and not set(noise_train)&set(noise_unseen)
 seed=411;random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.set_num_threads(4);rng=np.random.default_rng(seed);bridge()
 from models.predictor.tfgridnet import TFGridNet
 strict_constructor(TFGridNet);model=TFGridNet.from_pretrained(W/'Predictor.pt',frozen=False).to('xpu');model.requires_grad_(True);model.train();learned={n for n,p in model.named_parameters() if p.requires_grad};assert len(learned)==len(list(model.named_parameters()))
 optimizer=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=1e-5);ema={k:v.detach().clone() for k,v in model.state_dict().items()};out=root/'checkpoints';out.mkdir(exist_ok=True);windows={n:torch.hann_window(n,device='xpu') for n in [256,512,1024]};history=[];started=time.time()
 manifest={'complete':False,'provided_clean_used':False,'validation_audio_used':False,'reference_metric_labels_used':False,'new_speech_generated':False,'source_checkpoint_sha256':hashlib.sha256((W/'Predictor.pt').read_bytes()).hexdigest(),'split_manifest_sha256':hashlib.sha256((split_root/'split.json').read_bytes()).hexdigest(),'teacher_manifest_sha256':split['teacher_manifest_sha256'],'noise_bank_manifest_sha256':split['noise_bank_manifest_sha256'],'seed':seed,'steps':a.steps,'crop_samples':a.length,'learning_rate':a.lr,'ema_decay':.995,'trainable_parameters':sum(p.numel() for p in model.parameters()),'trainable_names':sorted(learned),'speech_train':train_names,'speech_proxy':proxy_names,'noise_train':noise_train,'noise_unseen_proxy':noise_unseen,'withheld_noise_clusters':split['withheld_noise_clusters'],'withheld_noise_categories':split['withheld_noise_categories'],'noise_sampling':'Half clip-uniform, half category/identity-uniform; whole alarm/animal/wind categories withheld','withheld_speakers':split['withheld_speakers'],'target':'Existing Train-Noisy frozen estimates with bounded speech-supported observation adding','target_detail_strength':a.detail,'target_detail_complex_bound':.1,'input_snr_db_range':[-5,25],'noise_augmentation':'Random crop/reversal, smooth spectral shelves +/-4dB, time-varying gain, and occasional two-noise mixtures; all components from existing Train Noisy','identity_every_steps':8,'original_noisy_anchor_every_steps':4,'precision':'BF16 autocast; FP32 stored parameters and gradients','checkpoint_selection':'Minimum .75 withheld-noise pseudo loss + .25 seen-noise pseudo loss + .1 identity pseudo loss; no true references','method':'Whole-category-held-out, category-balanced fixed-teacher remix adaptation with independent noisy-target regularization','references':['https://arxiv.org/abs/2202.08862','https://arxiv.org/abs/2312.16836','https://arxiv.org/abs/2406.13982'],'full_paper_replication':False}
 (root/'training_manifest.json').write_text(json.dumps(manifest,indent=2));(root/'target_diagnostics.json').write_text(json.dumps(target_diagnostics,indent=2))
 def crop(x,local,centre=False):
  offset=(len(x)-a.length)//2 if centre else int(local.integers(256,len(x)-a.length-256));return x[offset:offset+a.length].copy(),offset
 def colored_noise(name,local,augment):
  v,_=crop(noise[name],local,not augment)
  if augment:
   if local.random()<.5:v=v[::-1].copy()
   bins=np.fft.rfftfreq(len(v),1/16000);g=10**(np.interp(bins,[0,500,2500,8000],local.uniform(-4,4,4))/20);v=np.fft.irfft(np.fft.rfft(v)*g,n=len(v)).astype('float32');v*=np.interp(np.arange(len(v)),[0,len(v)//2,len(v)-1],10**(local.uniform(-4,4,3)/20)).astype('float32')
  return v-v.mean()
 def sample_name(pool,local,balanced):
  if not balanced or local.random()<.5:return str(local.choice(pool))
  cats=sorted({split['category_by_file'][n] for n in pool});cat=str(local.choice(cats));ids=sorted({split['noise_identity_by_file'][n] for n in pool if split['category_by_file'][n]==cat});identity=str(local.choice(ids));return str(local.choice([n for n in pool if split['noise_identity_by_file'][n]==identity]))
 def pair(name,pool,local,snr=None,augment=True,identity=False,anchor=False):
  s,offset=crop(speech[name],local,not augment)
  if anchor:return original[name][offset:offset+a.length].copy(),s,s.copy()
  if identity:return s.copy(),s,s.copy()
  n=colored_noise(sample_name(pool,local,augment),local,augment)
  if augment and local.random()<.35:n=n+.5*colored_noise(sample_name(pool,local,augment),local,augment)
  rms=lambda z:np.sqrt(np.mean(z.astype('float64')**2)+1e-12)
  snr=float(local.uniform(-5,25)) if snr is None else snr;n*=rms(s)/rms(n)*10**(-snr/20);other=colored_noise(sample_name(pool,local,augment),local,augment);other*=rms(s)/rms(other)*10**(-float(local.uniform(10,30))/20)
  return (s+n).astype('float32'),s,(s+other).astype('float32')
 def loss_fn(y,t,noisy_target=None):
  loss=.05*(y-t).abs().mean()
  for fft in [256,512,1024]:
   P=torch.stft(y.float(),fft,fft//4,window=windows[fft],return_complex=True);T=torch.stft(t.float(),fft,fft//4,window=windows[fft],return_complex=True);compress=lambda z:z*(z.real.square()+z.imag.square()+1e-6).pow(-.35);cp,ct=compress(P),compress(T);loss=loss+(.7*(cp-ct).abs().mean()+.3*(abs(cp)-abs(ct)).abs().mean())/3
  if noisy_target is not None:loss=loss+.05*(y-noisy_target).square().mean()
  return loss
 def proxy():
  model.eval();values={'seen':[],'withheld':[],'identity':[]}
  with torch.inference_mode():
   for mode,pool in [('seen',noise_train),('withheld',noise_unseen),('identity',noise_unseen)]:
    count=6 if mode=='identity' else 12
    for k,name in enumerate(proxy_names[:count]):
     local=np.random.default_rng(9000+k+(0 if mode=='seen' else 100));x,t,_=pair(name,pool,local,snr=[0.,10.,20.][k%3],augment=False,identity=mode=='identity');x=torch.from_numpy(x[None]).to('xpu');t=torch.from_numpy(t[None]).to('xpu');scale=x.std(-1,keepdim=True).clamp_min(1e-4);x=x/scale;t=t/scale
     with torch.autocast('xpu',dtype=torch.bfloat16):y=model(x,sr=16000)
     values[mode].append(float(loss_fn(y.float(),t)))
  model.train();means={k:float(np.mean(v)) for k,v in values.items()};means['selection_loss']=.25*means['seen']+.75*means['withheld']+.1*means['identity'];return means
 baseline=proxy();print(json.dumps({'step':0,'proxy':baseline,'not_true_reference_metrics':True}),flush=True);best=float('inf');bestfile=None
 for step in range(1,a.steps+1):
  name=str(rng.choice(train_names));identity=step%8==0;anchor=step%4==0 and not identity;x,t,n2=pair(name,noise_train,rng,identity=identity,anchor=anchor);x=torch.from_numpy(x[None]).to('xpu');t=torch.from_numpy(t[None]).to('xpu');n2=torch.from_numpy(n2[None]).to('xpu');scale=x.std(-1,keepdim=True).clamp_min(1e-4);x=x/scale;t=t/scale;n2=n2/scale;lr=a.lr*min(1.,step/16)*(.25+.75*.5*(1+math.cos(math.pi*step/a.steps)))
  for group in optimizer.param_groups:group['lr']=lr
  optimizer.zero_grad(set_to_none=True)
  with torch.autocast('xpu',dtype=torch.bfloat16):y=model(x,sr=16000)
  loss=loss_fn(y.float(),t,None if (identity or anchor) else n2);assert bool(torch.isfinite(loss));loss.backward();gradient=torch.nn.utils.clip_grad_norm_(model.parameters(),1.);assert bool(torch.isfinite(gradient));optimizer.step()
  with torch.no_grad():
   for k,v in model.state_dict().items():ema[k].lerp_(v,.005) if v.is_floating_point() else ema[k].copy_(v)
  entry={'step':step,'loss':float(loss.detach()),'gradient_norm_before_clip':float(gradient),'learning_rate':lr,'seconds':time.time()-started,'mode':'identity' if identity else ('original_noisy_anchor' if anchor else 'balanced_remix_n2n')};history.append(entry)
  if step==1 or step%8==0:print(json.dumps(entry),flush=True)
  if step in sorted({64,128,a.steps}):
   current={k:v.detach().clone() for k,v in model.state_dict().items()};model.load_state_dict(ema,strict=True);value=proxy();filename=f'ema_step{step:04d}.pt';torch.save({'model':{k:v.detach().cpu() for k,v in ema.items()},'step':step,'provided_clean_used':False,'validation_audio_used':False,'split_manifest_sha256':manifest['split_manifest_sha256']},out/filename);model.load_state_dict(current,strict=True);del current;entry['proxy']=value
   if value['selection_loss']<best:best=value['selection_loss'];bestfile=filename
   print(json.dumps({'saved':filename,'proxy':value,'not_true_reference_metrics':True}),flush=True)
  (root/'training_history.json').write_text(json.dumps(history,indent=2))
 manifest.update({'complete':True,'seconds':time.time()-started,'baseline_proxy':baseline,'best_proxy_selection_loss':best,'selected_checkpoint':bestfile});(root/'training_manifest.json').write_text(json.dumps(manifest,indent=2));print(json.dumps({'training_complete':True,'selected':bestfile}),flush=True)
if __name__=='__main__':main()
