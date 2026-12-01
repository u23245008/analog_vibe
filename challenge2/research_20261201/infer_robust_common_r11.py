"""Compare new Noisy-only robust common-noise frontends with frozen or adapted GAP."""
import sys
from pathlib import Path
from infer_gap_r6 import R,W,bridge
from infer_student_r8 import install_exact_istft_length
import torch,numpy as np,soundfile as sf,json,hashlib,shutil,time
root=R/'noisy_adaptation_r11';manifest=json.loads((root/'training_manifest.json').read_text());assert manifest['complete'] and not manifest['provided_clean_used'] and not manifest['validation_audio_used'];weight=root/'checkpoints'/manifest['selected_checkpoint'];bridge();torch.set_num_threads(4)
from models.predictor.tfgridnet import TFGridNet
install_exact_istft_length(TFGridNet);initial=torch.load(W/'Predictor.pt',map_location='cpu',weights_only=True,mmap=True);model=TFGridNet(**initial['cfg']);model.load_state_dict(initial.get('generator',initial.get('model')),strict=True);del initial;model.to('xpu').eval();model.requires_grad_(False);base='r9_consensus_decoupled_a25_p100';bm=json.loads((R/'runs'/base/'inference_complete.json').read_text());names=sorted(bm['input_files']);assert len(names)==164 and bm['complete'] and not bm['provided_clean_used_in_inference'];started=time.time()
# Benchmark batching only on existing Train Noisy, before any scoring.
train_split=json.loads((root/'split.json').read_text());dataset=Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root']);inputs=[sf.read(dataset/'train/noisy'/n,dtype='float32')[0] for n in train_split['speech_train'][:2]];single=[];torch.xpu.synchronize();clock=time.time()
with torch.inference_mode(),torch.autocast('xpu',dtype=torch.bfloat16):
 for x in inputs:single.append(model(torch.from_numpy(x[None]).to('xpu'),sr=16000).float().cpu().numpy()[0])
 single_seconds=time.time()-clock;torch.xpu.synchronize();clock=time.time();batched=model(torch.from_numpy(np.stack(inputs*2)).to('xpu'),sr=16000).float().cpu().numpy();torch.xpu.synchronize();batch_seconds=time.time()-clock
relative=[float(np.linalg.norm(batched[i]-single[i%2])/(np.linalg.norm(single[i%2])+1e-12)) for i in range(4)];assert max(relative)<.02 and np.isfinite(batched).all();batch_size=4 if batch_seconds<single_seconds*2 else 1;batch_proof={'provided_clean_used':False,'validation_audio_used':False,'files':train_split['speech_train'][:2],'single_two_seconds':single_seconds,'batch_four_seconds':batch_seconds,'relative_difference':relative,'selected_batch_size':batch_size};(root/'robust_batch_precision_check.json').write_text(json.dumps(batch_proof,indent=2));print(json.dumps({'batch_benchmark':batch_proof}),flush=True)
for model_kind in ['public','student']:
 if model_kind=='student':
  ck=torch.load(weight,map_location='cpu',weights_only=True);assert not ck['provided_clean_used'] and not ck['validation_audio_used'];model.load_state_dict(ck['model'],strict=True);del ck
 for mode in (['original','u1','u3'] if model_kind=='public' else ['u1','u3']):
  front='r9consensus_trainbank_input' if mode=='original' else 'r11_robust_common_input_'+mode;fm=json.loads((R/'runs'/front/'inference_complete.json').read_text());assert fm['complete'] and not fm['provided_clean_used_in_inference'] and set(fm['input_files'])==set(names);eligible=set(fm['eligible_files']);tag='r11_common_'+mode+'_'+model_kind;out=R/'runs'/tag;out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists();done=0
  for name in names:
   if name not in eligible:shutil.copyfile(R/'runs'/base/name,out/name)
  processed=sorted(eligible)
  with torch.inference_mode():
   for offset in range(0,len(processed),batch_size):
    group=processed[offset:offset+batch_size];waves=[sf.read(R/'runs'/front/name,dtype='float32') for name in group];baselines=[sf.read(R/'runs'/base/name,dtype='float32') for name in group];assert all(sr==16000 and x.shape==(48000,) for x,sr in waves+baselines)
    with torch.autocast('xpu',dtype=torch.bfloat16):prediction=model(torch.from_numpy(np.stack([x for x,sr in waves])).to('xpu'),sr=16000)
    prediction=prediction.float().cpu().numpy()
    for name,y,(b,sr) in zip(group,prediction,baselines):
     assert y.shape==b.shape and np.isfinite(y).all();y*=np.sqrt((np.mean(b.astype('float64')**2)+1e-20)/(np.mean(y.astype('float64')**2)+1e-20));y*=min(1.,.999/max(float(abs(y).max()),1e-12));sf.write(out/name,y,sr,subtype='PCM_16');done+=1
    if offset==0 or done%16==0 or done==len(eligible):print(json.dumps({'candidate':tag,'processed':done,'eligible':len(eligible),'seconds':time.time()-started}),flush=True)
  cp=weight if model_kind=='student' else W/'Predictor.pt';(out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'provided_clean_used_in_own_additional_learning':False,'input_files':names,'parents':[base,front],'model_kind':model_kind,'checkpoint_sha256':hashlib.sha256(cp.read_bytes()).hexdigest(),'strict_state_load':True,'inference_precision':'BF16 autocast with FP32 stored weights','batch_size':batch_size,'batch_equivalence_checked_on':'Existing Train Noisy only','istft_length_explicitly_restored':True,'eligible_files':sorted(eligible),'eligibility_rule':'Noisy-only common-noise confidence, no reference metric or noise labels','unmatched_fallback':'Exact original baseline waveform','Noisy_derived_baseline_rms_preserved':True,'reference_gain_or_time_fitted':False,'fixed_global_recipe':True},indent=2));print(json.dumps({'complete':tag}),flush=True)
