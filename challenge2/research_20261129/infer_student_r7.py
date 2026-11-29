"""Evaluate a completed Train-Noisy-only adaptation on Validation/Noisy.
Reference data is not imported; scoring occurs in a later independent process.
"""
import sys
from infer_gap_r6 import R,W,bridge,strict_constructor
from pathlib import Path
import argparse,json,time,hashlib,torch,numpy as np,soundfile as sf
def main():
 p=argparse.ArgumentParser();p.add_argument('--noisy',type=Path,required=True);p.add_argument('--checkpoint');p.add_argument('--tag',default='r7_student_selected');a=p.parse_args();assert a.noisy.name=='noisy' and a.noisy.parent.name=='validation';assert Path(a.tag).name==a.tag
 root=R/'noisy_adaptation_r7';m=json.loads((root/'training_manifest.json').read_text());assert m['complete'] and m['provided_clean_used'] is False and m['validation_audio_used'] is False and m['reference_metric_labels_used'] is False
 weight=root/'checkpoints'/(a.checkpoint or m['selected_checkpoint']);assert weight.parent==root/'checkpoints'
 ck=torch.load(weight,map_location='cpu',weights_only=True);assert ck['provided_clean_used'] is False and ck['validation_audio_used'] is False
 bridge();torch.set_num_threads(4)
 from models.predictor.tfgridnet import TFGridNet
 init=torch.load(W/'Predictor.pt',map_location='cpu',weights_only=True,mmap=True);model=TFGridNet(**init['cfg']);del init;model.load_state_dict(ck['model'],strict=True);del ck;model.to('xpu').eval();model.requires_grad_(False)
 names=sorted(f.name for f in a.noisy.glob('*.wav'));assert len(names)==164
 out=R/'runs'/a.tag;out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists();started=time.time();base='r6_band_50_25_10'
 with torch.inference_mode():
  for i,n in enumerate(names):
   x,sr=sf.read(a.noisy/n,dtype='float32');b,bsr=sf.read(R/'runs'/base/n,dtype='float32');assert sr==bsr==16000 and x.shape==b.shape==(48000,)
   y=model(torch.from_numpy(x[None]).to('xpu'),sr=16000)[0].cpu().numpy();assert y.shape==x.shape and np.isfinite(y).all()
   y*=np.sqrt((np.mean(b.astype('float64')**2)+1e-20)/(np.mean(y.astype('float64')**2)+1e-20));y*=min(1.,.999/max(float(abs(y).max()),1e-12));sf.write(out/n,y,sr,subtype='PCM_16')
   if i==0 or (i+1)%16==0 or i+1==164:print(json.dumps({'candidate':a.tag,'done':i+1,'seconds':time.time()-started}),flush=True)
 (out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':[base],'parents_use':'Noisy-derived output RMS only','method':'Public GAP Predictor adapted on supplied Train/Noisy-derived pseudo-targets only','provided_clean_used_in_training':False,'validation_audio_used_in_training':False,'checkpoint':str(weight.relative_to(R)),'checkpoint_sha256':hashlib.sha256(weight.read_bytes()).hexdigest(),'training_manifest_sha256':hashlib.sha256((root/'training_manifest.json').read_bytes()).hexdigest(),'strict_state_load':True,'reference_gain_or_time_fitted':False,'Noisy_derived_baseline_rms_preserved':True,'source_url':'https://github.com/Xiaobin-Rong/gap-urgenet','seconds':time.time()-started},indent=2))
if __name__=='__main__':main()
