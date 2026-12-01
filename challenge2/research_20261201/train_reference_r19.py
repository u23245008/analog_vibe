"""Own additional learning from Train-Noisy-only common-noise pseudo targets.
No supplied Clean, Validation audio, PESQ labels, or course example code.
"""
import sys
from ssl_teacher_r13 import R,bridge,load_predictor
from pathlib import Path
import torch,numpy as np,json,time,hashlib,math,random

def main():
 root=R/'noisy_adaptation_r19';tm=json.loads((root/'teacher_manifest.json').read_text());assert tm['complete'] and not tm['provided_clean_used'] and not tm['validation_audio_used'] and not tm['reference_metric_labels_used'];assert not (root/'training_manifest.json').exists();split=json.loads((R/'noisy_adaptation_r11/split.json').read_text());train=tm['speech_train'];proxy=tm['speech_proxy'][:6];assert not set(train)&set(proxy);assert all(split['category_by_file'][n] not in split['withheld_noise_categories'] and n.split('_')[0] not in split['withheld_speakers'] for n in train)
 arrays={}
 for name in train+proxy:
  with np.load(root/'targets'/(Path(name).stem+'.npz')) as z:arrays[name]={k:z[k].copy() for k in ['original_noisy','pseudo_speech','anchor_speech']}
 for row in tm['rows']:
  if row['split']=='learning':assert set(row['reference_files'])<=set(split['noise_train'])
 source=R/'noisy_adaptation_r11/checkpoints/ema_step0192.pt';bridge();torch.set_num_threads(4);torch.manual_seed(1919);random.seed(1919);rng=np.random.default_rng(1919);model=load_predictor(source);model.requires_grad_(False)
 for name,param in model.named_parameters():
  if name.startswith(tuple(f'blocks.{i}.' for i in [6,7,8,9])+('deconv.',)):param.requires_grad_(True)
 learned={n for n,p in model.named_parameters() if p.requires_grad};assert learned and all(n.startswith(tuple(f'blocks.{i}.' for i in [6,7,8,9])+('deconv.',)) for n in learned);parameters=[p for p in model.parameters() if p.requires_grad];opt=torch.optim.AdamW(parameters,lr=1e-5,weight_decay=1e-5);ema={k:v.detach().clone() for k,v in model.state_dict().items()};windows={n:torch.hann_window(n,device='xpu') for n in [256,512,1024]};steps=128;length=16640;history=[];out=root/'checkpoints';out.mkdir(exist_ok=True);start=time.time();initial_proxy_outputs={};initial_rms={};bank=R/'noisy_only_cache/train_noise_bank_r9/residuals'
 import soundfile as sf
 def loss_fn(y,t,anchor):
  loss=.7*(y-t).square().mean();spectral=0.
  for size in [256,512,1024]:
   Y=torch.stft(y.float(),size,size//4,window=windows[size],return_complex=True);T=torch.stft(t.float(),size,size//4,window=windows[size],return_complex=True);spectral+=abs(Y-T).square().mean()/size
  return loss+.3*spectral/3+.015*(torch.nn.functional.avg_pool1d(y.square()[:,None],320,160).clamp_min(1e-6).log()-torch.nn.functional.avg_pool1d(anchor.square()[:,None],320,160).clamp_min(1e-6).log()).abs().mean()
 def evaluate_proxy(initial=False):
  model.eval();values=[];identity=[];changes=[];levels=[]
  with torch.inference_mode():
   for name in proxy:
    d=arrays[name];offset=(48000-length)//2;x=torch.from_numpy(d['original_noisy'][None,offset:offset+length]).to('xpu');target=torch.from_numpy(d['pseudo_speech'][None,offset:offset+length]).to('xpu');anchor=torch.from_numpy(d['anchor_speech'][None,offset:offset+length]).to('xpu');scale=x.std(-1,keepdim=True).clamp_min(1e-4);x=x/scale;target=target/scale;anchor=anchor/scale
    with torch.autocast('xpu',dtype=torch.bfloat16):y=model(x,sr=16000);ident=model(anchor,sr=16000)
    y=y.float();values.append(float(loss_fn(y,target,anchor)));identity.append(float((ident.float()-anchor).square().mean()));rms=y.square().mean().sqrt()
    if initial:initial_proxy_outputs[name]=y.detach().clone();initial_rms[name]=rms.detach().clone()
    changes.append(float(torch.linalg.vector_norm(y-initial_proxy_outputs[name])/torch.linalg.vector_norm(initial_proxy_outputs[name]).clamp_min(1e-8)));levels.append(float(20*torch.log10(rms/initial_rms[name].clamp_min(1e-8))))
  model.train();j={'pseudo_mse':float(np.mean(values)),'identity_mse':float(np.mean(identity)),'selection_loss':float(np.mean(values)+.1*np.mean(identity)),'max_relative_change_from_initial':max(changes),'max_abs_noisy_proxy_level_change_db':max(map(abs,levels)),'not_true_reference_metrics':True};return j
 manifest={'complete':False,'provided_clean_used':False,'validation_audio_used':False,'reference_metric_labels_used':False,'new_speech_generated':False,'source_checkpoint_sha256':hashlib.file_digest(source.open('rb'),'sha256').hexdigest(),'teacher_manifest_sha256':hashlib.sha256((root/'teacher_manifest.json').read_bytes()).hexdigest(),'teacher_type':'Independent Train-Noisy common background subtraction, blended with prior Noisy teacher by uncertainty; uncertain estimates, not supplied Clean','conditional_zero_mean_error_assumption_proven':False,'steps':steps,'crop_samples':length,'trainable_names':sorted(learned),'trainable_parameters':sum(p.numel() for p in parameters),'train_files':train,'proxy_files':proxy,'withheld_noise_categories':split['withheld_noise_categories'],'withheld_speakers':split['withheld_speakers'],'learning_rate':1e-5,'ema_decay':.99,'loss':'Linear waveform/complex-STFT squared error plus weak Noisy-derived teacher energy envelope','precision':'BF16 autocast, FP32 parameters/gradients','checkpoint_selection':'Six withheld Train-Noisy pseudo-target losses plus identity; no Validation data or PESQ label','proxy_level_guard_db':1.0,'identity_every_steps':8,'extra_noise_every_steps':4,'extra_noise_source':'Other permitted Train-Noisy model residuals only','source_hashes':{n:hashlib.sha256((R/n).read_bytes()).hexdigest() for n in ['train_reference_r19.py','prepare_reference_teacher_r19.py']}}
 (root/'training_manifest.json').write_text(json.dumps(manifest,indent=2));baseline=evaluate_proxy(True);print(json.dumps({'initial_proxy':baseline}),flush=True);best=float('inf');selected=None
 for step in range(1,steps+1):
  name=str(rng.choice(train));d=arrays[name];offset=int(rng.integers(256,48000-length-256));x=d['original_noisy'][offset:offset+length].copy();t=d['pseudo_speech'][offset:offset+length].copy();anchor=d['anchor_speech'][offset:offset+length].copy();mode='original_noisy'
  if step%8==0:x=anchor.copy();t=anchor.copy();mode='own_pseudo_identity'
  elif step%4==0:
   n,sr=sf.read(bank/str(rng.choice(split['noise_train'])),dtype='float32');assert sr==16000;n=n[offset:offset+length].copy();n-=n.mean();n*=np.sqrt((np.mean(anchor.astype('float64')**2)+1e-12)/(np.mean(n.astype('float64')**2)+1e-12))*10**(-float(rng.uniform(10,25))/20);x+=n;mode='additional_train_noisy_residual'
  x=torch.from_numpy(x[None]).to('xpu');t=torch.from_numpy(t[None]).to('xpu');anchor=torch.from_numpy(anchor[None]).to('xpu');scale=x.std(-1,keepdim=True).clamp_min(1e-4);x=x/scale;t=t/scale;anchor=anchor/scale;lr=1e-5*min(1.,step/8)*(.25+.75*.5*(1+math.cos(math.pi*step/steps)))
  for group in opt.param_groups:group['lr']=lr
  opt.zero_grad(set_to_none=True)
  with torch.autocast('xpu',dtype=torch.bfloat16):y=model(x,sr=16000)
  loss=loss_fn(y.float(),t,anchor);assert torch.isfinite(loss);loss.backward();grad=torch.nn.utils.clip_grad_norm_(parameters,1.);assert torch.isfinite(grad);opt.step()
  with torch.no_grad():
   for k,v in model.state_dict().items():ema[k].lerp_(v,.01) if v.is_floating_point() else ema[k].copy_(v)
  row={'step':step,'file':name,'mode':mode,'loss':float(loss.detach()),'gradient_norm':float(grad),'seconds':time.time()-start};history.append(row)
  if step==1 or step%8==0:print(json.dumps(row),flush=True)
  if step in [64,128]:
   current={k:v.detach().clone() for k,v in model.state_dict().items()};model.load_state_dict(ema,strict=True);proxy_result=evaluate_proxy();filename=f'ema_step{step:04d}.pt';torch.save({'model':{k:v.detach().cpu() for k,v in ema.items()},'step':step,'provided_clean_used':False,'validation_audio_used':False,'teacher_manifest_sha256':manifest['teacher_manifest_sha256']},out/filename);model.load_state_dict(current,strict=True);del current;row['proxy']=proxy_result
   if proxy_result['max_abs_noisy_proxy_level_change_db']<=1 and proxy_result['selection_loss']<best:best=proxy_result['selection_loss'];selected=filename
   print(json.dumps({'saved':filename,'proxy':proxy_result}),flush=True)
  (root/'training_history.json').write_text(json.dumps(history,indent=2))
 assert selected is not None;manifest.update(complete=True,selected_checkpoint=selected,baseline_proxy=baseline,best_proxy_selection_loss=best,seconds=time.time()-start);(root/'training_manifest.json').write_text(json.dumps(manifest,indent=2));print(json.dumps({'training_complete':True,'selected':selected,'seconds':time.time()-start}),flush=True)
if __name__=='__main__':main()
