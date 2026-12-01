"""Apply completed Train-Noisy-only student weights; no scoring imports.
Two complete candidates: direct Noisy prediction and optional Noisy-derived
consensus front end, with direct student fallback for unmatched inputs.
"""
import sys
from infer_gap_r6 import R,W,bridge
from infer_student_r8 import install_exact_istft_length
from pathlib import Path
import argparse,json,time,hashlib,shutil
import torch,numpy as np,soundfile as sf

def main():
 p=argparse.ArgumentParser();p.add_argument('--training-root',default='noisy_adaptation_r11');p.add_argument('--tag',default='r11_student');p.add_argument('--checkpoint');a=p.parse_args();assert Path(a.training_root).name==a.training_root and Path(a.tag).name==a.tag
 root=R/a.training_root;m=json.loads((root/'training_manifest.json').read_text());assert m['complete'] and not m['provided_clean_used'] and not m['validation_audio_used'] and not m['reference_metric_labels_used'];weight=root/'checkpoints'/(a.checkpoint or m['selected_checkpoint']);ck=torch.load(weight,map_location='cpu',weights_only=True);assert not ck['provided_clean_used'] and not ck['validation_audio_used']
 bridge();torch.set_num_threads(4)
 from models.predictor.tfgridnet import TFGridNet
 install_exact_istft_length(TFGridNet);init=torch.load(W/'Predictor.pt',weights_only=True,map_location='cpu',mmap=True);model=TFGridNet(**init['cfg']);del init;model.load_state_dict(ck['model'],strict=True);del ck;model.to('xpu').eval();model.requires_grad_(False)
 policy_data=Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root']);split=json.loads((root/'split.json').read_text());precision_checks=[]
 with torch.inference_mode():
  for name in split['speech_train'][:2]:
   sample,rate=sf.read(policy_data/'train/noisy'/name,dtype='float32');assert rate==16000 and sample.shape==(48000,);tensor=torch.from_numpy(sample[None]).to('xpu');reference=model(tensor,sr=rate)
   with torch.autocast('xpu',dtype=torch.bfloat16):approximation=model(tensor,sr=rate)
   relative=float(torch.linalg.vector_norm(approximation.float()-reference)/torch.linalg.vector_norm(reference).clamp_min(1e-12));assert relative<.02;precision_checks.append({'file':name,'relative_output_difference_vs_FP32':relative})
 (root/'full_length_inference_precision_check.json').write_text(json.dumps({'passed':True,'provided_clean_used':False,'validation_audio_used':False,'checkpoint_sha256':hashlib.sha256(weight.read_bytes()).hexdigest(),'checks':precision_checks},indent=2));print(json.dumps({'full_length_train_noisy_precision_checks':precision_checks}),flush=True)
 data=policy_data/'validation/noisy';names=sorted(f.name for f in data.glob('*.wav'));assert len(names)==164;base='r9_consensus_decoupled_a25_p100';base_dir=R/'runs'/base;bm=json.loads((base_dir/'inference_complete.json').read_text());assert bm['complete'] and not bm['provided_clean_used_in_inference'] and set(names)==set(bm['input_files']);front=R/'runs/r9consensus_trainbank_input';fm=json.loads((front/'inference_complete.json').read_text());assert fm['complete'] and not fm['provided_clean_used_in_inference'];eligible=set(fm['eligible_files'])
 direct=R/'runs'/(a.tag+'_direct');consensus=R/'runs'/(a.tag+'_consensus');native_out=R/'runs'/(a.tag+'_native')
 for out in [direct,consensus,native_out]:out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
 started=time.time();diagnostics=[]
 def predict(path,name):
  x,sr=sf.read(path,dtype='float32');b,bsr=sf.read(base_dir/name,dtype='float32');assert sr==bsr==16000 and x.shape==b.shape==(48000,);
  with torch.autocast('xpu',dtype=torch.bfloat16):prediction=model(torch.from_numpy(x[None]).to('xpu'),sr=sr)
  y=prediction[0].float().cpu().numpy();assert y.shape==x.shape and np.isfinite(y).all();raw=y.copy();raw*=min(1.,.999/max(float(abs(raw).max()),1e-12));native=float(np.sqrt(np.mean(y.astype('float64')**2)+1e-20));gain=float(np.sqrt(np.mean(b.astype('float64')**2)+1e-20)/native);y*=gain;peak=min(1.,.999/max(float(abs(y).max()),1e-12));y*=peak;return y,raw,sr,{'file':name,'native_rms':native,'Noisy_derived_output_level_gain':gain,'peak_gain':peak}
 with torch.inference_mode():
  for i,n in enumerate(names):
   y,raw,sr,d=predict(data/n,n);sf.write(direct/n,y,sr,subtype='PCM_16');sf.write(native_out/n,raw,sr,subtype='PCM_16');d['branch']='direct';diagnostics.append(d)
   if i==0 or (i+1)%16==0 or i+1==len(names):print(json.dumps({'candidate':direct.name,'done':i+1,'seconds':time.time()-started}),flush=True)
  done=0
  for n in names:
   if n not in eligible:shutil.copyfile(direct/n,consensus/n);continue
   y,raw,sr,d=predict(front/n,n);sf.write(consensus/n,y,sr,subtype='PCM_16');d['branch']='consensus';diagnostics.append(d);done+=1
   if done==1 or done%16==0 or done==len(eligible):print(json.dumps({'candidate':consensus.name,'processed_eligible':done,'eligible':len(eligible),'seconds':time.time()-started}),flush=True)
 common={'complete':True,'provided_clean_used_in_inference':False,'provided_clean_used_in_training':False,'validation_audio_used_in_training':False,'input_files':names,'model':'Public GAP Predictor with Train-Noisy-only robust additional learning','checkpoint':str(weight.relative_to(R)),'checkpoint_sha256':hashlib.sha256(weight.read_bytes()).hexdigest(),'training_manifest_sha256':hashlib.sha256((root/'training_manifest.json').read_bytes()).hexdigest(),'strict_state_load':True,'inference_precision':'BF16 autocast with FP32 stored weights; Train-Noisy-only precision smoke passed','istft_length_explicitly_restored':True,'Noisy_derived_baseline_rms_preserved':True,'reference_gain_or_time_fitted':False,'seconds':time.time()-started}
 for out,is_consensus in [(direct,False),(consensus,True)]:
  (out/'inference_complete.json').write_text(json.dumps({**common,'parents':[base,front.name] if is_consensus else [base],'parents_use':'Noisy-derived RMS; additionally Noisy-only coherent-noise front end for consensus branch','consensus_frontend':is_consensus,'eligible_files':sorted(eligible) if is_consensus else names,'unmatched_fallback':'Direct learned student, no per-file reference-metric selection' if is_consensus else None},indent=2));(out/'level_diagnostics.json').write_text(json.dumps([d for d in diagnostics if d['branch']==('consensus' if is_consensus else 'direct')],indent=2))
 (native_out/'inference_complete.json').write_text(json.dumps({**common,'parents':[],'parents_use':'None; model-native output level with output-only peak protection','consensus_frontend':False,'Noisy_derived_baseline_rms_preserved':False,'native_model_level':True,'eligible_files':names,'unmatched_fallback':None},indent=2))
if __name__=='__main__':main()
