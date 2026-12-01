"""Noisy-only lattice and progressive refinement experiments; no reference IO.
Input transformations are deterministic and globally fixed. Clean scoring is isolated.
"""
import sys
from pathlib import Path
from infer_gap_r6 import R,W,bridge
from infer_student_r8 import install_exact_istft_length
import torch,numpy as np,soundfile as sf,json,time,hashlib,argparse

def main():
 p=argparse.ArgumentParser();p.add_argument('--mode',choices=['shift128','progressive35'],required=True);a=p.parse_args();root=R/'research_r12';root.mkdir(exist_ok=True);data=Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root']);base='r11_joint_r11';bm=json.loads((R/'runs'/base/'inference_complete.json').read_text());assert bm['complete'] and not bm['provided_clean_used_in_inference'];names=sorted(p.name for p in (data/'validation/noisy').glob('*.wav'));assert len(names)==164 and set(names)==set(bm['input_files']);out=R/'runs'/('r12_'+a.mode);native_out=R/'runs'/('r12_'+a.mode+'_native')
 for d in [out,native_out]:d.mkdir(exist_ok=True);assert not (d/'inference_complete.json').exists()
 bridge();torch.set_num_threads(4)
 from models.predictor.tfgridnet import TFGridNet
 install_exact_istft_length(TFGridNet);initial=torch.load(W/'Predictor.pt',map_location='cpu',weights_only=True,mmap=True);model=TFGridNet(**initial['cfg']);model.load_state_dict(initial.get('generator',initial.get('model')),strict=True);del initial;model.to('xpu').eval();model.requires_grad_(False);started=time.time();diagnostics=[]
 # Validate pad/crop and STFT length using Train Noisy only, with no reference labels.
 split=json.loads((R/'noisy_adaptation_r11/split.json').read_text());sample,sr=sf.read(data/'train/noisy'/split['speech_train'][0],dtype='float32');assert sr==16000 and sample.shape==(48000,);padded=np.pad(sample,(128,128),mode='reflect');assert np.array_equal(padded[128:48128],sample);z=torch.from_numpy(padded[None]).to('xpu');w=torch.hann_window(512,device='xpu');roundtrip=torch.istft(torch.stft(z,512,256,window=w,return_complex=True),512,256,window=w,length=len(padded));error=float(abs(roundtrip-z).max());assert error<1e-5
 with torch.inference_mode():
  for offset in range(0,len(names),4):
   group=names[offset:offset+4];xs=[];bs=[]
   for name in group:
    x,sr=sf.read(data/'validation/noisy'/name,dtype='float32');b,bsr=sf.read(R/'runs'/base/name,dtype='float32');assert sr==bsr==16000 and x.shape==b.shape==(48000,);bs.append(b)
    if a.mode=='shift128':x=np.pad(x,(128,128),mode='reflect')
    else:x=.35*x+.65*b
    xs.append(x)
   with torch.autocast('xpu',dtype=torch.bfloat16):pred=model(torch.from_numpy(np.stack(xs)).to('xpu'),sr=16000)
   pred=pred.float().cpu().numpy()
   for name,y,b in zip(group,pred,bs):
    if a.mode=='shift128':y=y[128:48128].copy()
    assert y.shape==b.shape and np.isfinite(y).all();raw=y.copy();raw*=min(1.,.999/max(float(abs(raw).max()),1e-12));rms=lambda z:np.sqrt(np.mean(z.astype('float64')**2)+1e-20);gain=float(rms(b)/rms(y));y*=gain;y*=min(1.,.999/max(float(abs(y).max()),1e-12));sf.write(out/name,y,16000,subtype='PCM_16');sf.write(native_out/name,raw,16000,subtype='PCM_16');diagnostics.append({'file':name,'Noisy_derived_output_level_gain':gain})
   (root/(a.mode+'_progress.json')).write_text(json.dumps({'completed_files':offset+len(group),'total':len(names),'seconds':time.time()-started}));print(json.dumps({'candidate':out.name,'done':offset+len(group),'seconds':time.time()-started}),flush=True)
 common={'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':[base],'mode':a.mode,'model':'Frozen public GAP Predictor, exact ISTFT length','checkpoint_sha256':hashlib.sha256((W/'Predictor.pt').read_bytes()).hexdigest(),'strict_state_load':True,'inference_precision':'BF16 autocast with FP32 stored weights','batch_size':4,'provided_clean_used_in_parameter_selection':False,'reference_gain_or_time_fitted':False,'fixed_global_recipe':True,'shift_samples':128 if a.mode=='shift128' else 0,'inverse_crop_restores_original_time_grid':True,'progressive_input_original_noisy_weight':.35 if a.mode=='progressive35' else None,'Noisy_stft_roundtrip_max_error':error,'seconds':time.time()-started}
 for d in [out,native_out]:(d/'inference_complete.json').write_text(json.dumps({**common,'Noisy_derived_baseline_rms_preserved':d==out,'native_model_level':d==native_out,'parents_use':'Level anchor and progressive input if enabled' if d==out else 'Progressive input only if enabled; native prediction level'},indent=2))
 (out/'level_diagnostics.json').write_text(json.dumps(diagnostics,indent=2))
if __name__=='__main__':main()
