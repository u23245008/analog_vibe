"""Stronger frozen teacher targets from existing Train Noisy; no supplied labels."""
import sys
from infer_gap_r6 import R,W,bridge,strict_constructor
from infer_student_r8 import install_exact_istft_length
from pathlib import Path
import json,time,hashlib
import torch,numpy as np,soundfile as sf
from scipy.signal import stft,istft
def main():
 root=R/'noisy_adaptation_r60';root.mkdir(exist_ok=True);assert not (root/'teacher_manifest.json').exists();out=root/'targets';out.mkdir(exist_ok=True);old=R/'noisy_adaptation_r47';tm=json.loads((old/'teacher_manifest.json').read_text());assert tm['complete'] and not tm['provided_clean_used'] and not tm['validation_audio_used_in_learning'];data=Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root'])/'train/noisy';rows=tm['rows'];cache={};fronts={};sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();enc=lambda x:stft(x,nperseg=512,noverlap=384)[2];dec=lambda z:istft(z,nperseg=512,noverlap=384)[1][:48000]
 for row in rows:
  n=row['file'];path=old/'targets'/(Path(n).stem+'.npz');assert sha(path)==row['target_sha256'];z=np.load(path);x=z['original_noisy'].astype('float64');g=z['anchor_speech'].astype('float64');p=z['physical_target'].astype('float64');m=z['confidence_mask'].astype('float64');z.close();raw,sr=sf.read(data/n,dtype='float64');assert sr==16000 and np.array_equal(x,raw) and x.shape==g.shape==p.shape==(48000,);cache[n]=(x,g,m)
  if row['mask_mean']>=.01:
   mm=m.copy();mm[:,:3]=0;mm[:,-3:]=0;f=dec((1-mm)*enc(x)+mm*enc(p));assert f.shape==x.shape and np.isfinite(f).all();fronts[n]=f.astype('float32')
 bridge();torch.set_num_threads(4)
 from models.predictor.tfgridnet import TFGridNet
 install_exact_istft_length(TFGridNet);strict_constructor(TFGridNet);model=TFGridNet.from_pretrained(W/'Predictor.pt').to('xpu').eval().requires_grad_(False);predictions={};names=sorted(fronts);started=time.time()
 with torch.inference_mode():
  for start in range(0,len(names),4):
   group=names[start:start+4]
   with torch.autocast('xpu',dtype=torch.bfloat16):pred=model(torch.from_numpy(np.stack([fronts[n] for n in group])).to('xpu'),sr=16000)
   for n,y in zip(group,pred.float().cpu().numpy()):
    g=cache[n][1];y=y.astype('float64');assert y.shape==g.shape and np.isfinite(y).all();y*=np.sqrt((np.mean(g*g)+1e-20)/(np.mean(y*y)+1e-20));d=y-g;relative=float(np.sqrt(np.mean(d*d)/(np.mean(g*g)+1e-20)));d*=min(1.,.25/max(relative,1e-12));target=g+.75*d;target*=np.sqrt((np.mean(g*g)+1e-20)/(np.mean(target*target)+1e-20));predictions[n]=target.astype('float32')
   print(json.dumps({'conditioned_Train_NoIsy_teacher':start+len(group),'total':len(names),'seconds':time.time()-started}),flush=True)
 updated=[]
 for row in rows:
  n=row['file'];x,g,m=cache[n];target=predictions.get(n,g.astype('float32'));dest=out/(Path(n).stem+'.npz');np.savez_compressed(dest,original_noisy=x.astype('float32'),anchor_speech=g.astype('float32'),conditioned_target=target,confidence_mask=m.astype('float32'));updated.append({**row,'target_sha256':sha(dest),'conditioned_teacher_applied':n in predictions})
 manifest={**tm,'rows':updated,'target_definition':'Confidence-masked independent Train-Noisy noise cancellation followed by frozen public neural restoration, bounded 75% new-teacher change; native Noisy-derived anchor elsewhere','input_source':'Existing Train Noisy only','target_archive_keys':['original_noisy','anchor_speech','conditioned_target','confidence_mask'],'teacher_prediction_checkpoint_sha256':sha(W/'Predictor.pt'),'source_physical_manifest_sha256':sha(old/'teacher_manifest.json'),'conditioned_teacher_files':len(names),'maximum_teacher_change_rms_fraction':.1875,'provided_clean_used':False,'validation_audio_used_in_learning':False,'reference_metric_labels_used':False,'new_speech_generated':False,'pseudo_targets_are_not_ground_truth':True,'seconds':time.time()-started};(root/'teacher_manifest.json').write_text(json.dumps(manifest,indent=2));print(json.dumps({'teacher_complete':True,'total_targets':len(rows),'conditioned_targets':len(names)}),flush=True)
if __name__=='__main__':
 from xpu_lease import exclusive_xpu
 with exclusive_xpu():main()
