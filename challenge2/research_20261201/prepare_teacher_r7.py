"""Strong frozen predictive teacher, supplied Train/Noisy ONLY.
Targets are model estimates, never supplied reference waveforms. Bounded
DNF and observation adding are inspired by Cornell & Maciejewski (2026),
arxiv:2610.20863. This is a fixed-teacher adaptation, not full SNOAR replication.
"""
import sys
from infer_gap_r6 import R,W,bridge,strict_constructor
import sys,json,time,hashlib,argparse
from pathlib import Path
sys.path[:0]=[str(R/'external/tf-locoformer'),str(R/'external/tf-locoformer/runtime_deps')]
import torch,numpy as np,soundfile as sf,yaml
from standalone.tflocoformer_separator import TFLocoformerSeparator
def main():
 p=argparse.ArgumentParser();p.add_argument('--noisy',type=Path,required=True);a=p.parse_args();assert a.noisy.name=='noisy' and a.noisy.parent.name=='train'
 old=json.loads((R/'noisy_selftrain/teacher_manifest.json').read_text());assert old['provided_clean_used'] is False and Path(old['input_root']).resolve()==a.noisy.resolve()
 names=old['input_files'];assert len(names)==192 and len(set(names))==192 and all((a.noisy/n).is_file() for n in names)
 root=R/'noisy_adaptation_r7';out=root/'pseudo_sources_fast';out.mkdir(parents=True,exist_ok=True)
 manifest={'complete':False,'provided_clean_used':False,'validation_audio_used':False,'input_root':str(a.noisy.resolve()),'input_files':names,'pseudo_sources_dir':'pseudo_sources_fast','precision':'FP16 autocast, FP32 stored weights; batch one','selection':'Reuse 192 Train/Noisy names selected by seeded SHA256 before previous adaptation; no reference-based selection','teacher':'Equal native waveform consensus of public GAP Predictor and TF-Locoformer DNS','pseudo_targets':'Noisy-derived model estimates only, not supplied Clean','dnf_coefficient_bounds':[0,.1],'observation_adding_gamma':.03,'references':['https://arxiv.org/abs/2202.08862','https://arxiv.org/abs/2610.20863'],'full_SNOAR_replication':False}
 (root/'teacher_manifest.json').write_text(json.dumps(manifest,indent=2))
 bridge();torch.set_num_threads(4);torch.manual_seed(43)
 from models.predictor.tfgridnet import TFGridNet
 strict_constructor(TFGridNet);gp=TFGridNet.from_pretrained(W/'Predictor.pt').to('xpu').eval()
 folder=R/'external/tf-locoformer/egs2/dns_ins20/enh1/exp/enh_train_enh_tflocoformer_raw';cfg=yaml.safe_load((folder/'config.yaml').read_text());weight=folder/'valid.loss.ave_5best.pth'
 loco=TFLocoformerSeparator(**cfg['separator_conf']);ck=torch.load(weight,map_location='cpu',weights_only=True,mmap=True);loco.load_state_dict({k.removeprefix('separator.'):v for k,v in ck.items()},strict=True);del ck;loco.to('xpu').eval()
 window=torch.hann_window(256,device='xpu');diagnostics=[];started=time.time()
 with torch.inference_mode():
  for i in range(0,len(names)):
   group=names[i:i+1]
   if all((out/(Path(n).stem+'.npz')).exists() for n in group):continue
   waves=[sf.read(a.noisy/n,dtype='float32') for n in group];assert all(sr==16000 and x.shape==(48000,) for x,sr in waves)
   x=torch.from_numpy(np.stack([x for x,_ in waves])).to('xpu');torch.xpu.synchronize();t0=time.time()
   with torch.autocast('xpu',dtype=torch.float16):g=gp(x,sr=16000)
   torch.xpu.synchronize();t1=time.time();scale=x.std(dim=1,keepdim=True).clamp_min(1e-8);S=torch.stft(x/scale,256,hop_length=128,window=window,return_complex=True)
   with torch.autocast('xpu',dtype=torch.float16):L=loco(S.transpose(1,2))[:,0].transpose(1,2)
   l=torch.istft(L.to(torch.complex64),256,hop_length=128,window=window,length=48000)*scale;torch.xpu.synchronize();t2=time.time()
   X=x.cpu().numpy();speech=((g+l)/2).cpu().numpy()
   for name,n,s in zip(group,X,speech):
    noise=n-s;beta=float(np.clip(np.dot(noise.astype('float64'),s)/(np.dot(noise.astype('float64'),noise)+1e-15),0.,.1))
    corrected=(.97*(s-beta*noise)+.03*n).astype('float32')
    assert corrected.shape==noise.shape==(48000,) and np.isfinite(corrected).all() and np.isfinite(noise).all()
    np.savez_compressed(out/(Path(name).stem+'.npz'),pseudo_speech=corrected,pseudo_noise=noise.astype('float32'),raw_consensus=s.astype('float32'))
    diagnostics.append({'file':name,'dnf_beta':beta})
   if i<2 or (i+1)%16==0:print(json.dumps({'teacher_files':i+len(group),'total':len(names),'seconds':time.time()-started,'gp_seconds':t1-t0,'loco_seconds':t2-t1}),flush=True)
 assert all((out/(Path(n).stem+'.npz')).exists() for n in names)
 manifest.update({'complete':True,'seconds':time.time()-started,'checkpoint_hashes':{'GAP_Predictor':hashlib.sha256((W/'Predictor.pt').read_bytes()).hexdigest(),'TF_Locoformer_DNS':hashlib.sha256(weight.read_bytes()).hexdigest()},'strict_state_load':True,'output_level':'Native Noisy-standard-deviation normalization and restoration; no reference level calibration'})
 (root/'teacher_manifest.json').write_text(json.dumps(manifest,indent=2));(root/'teacher_diagnostics.json').write_text(json.dumps(diagnostics,indent=2));print('Strong Train-Noisy-only teacher complete',flush=True)
if __name__=='__main__':main()
