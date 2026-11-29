"""Independent BSRNN Noisy-only inference using the authors' exact backbone.
STFT duration and per-channel variance normalization follow official ESPnet inference.
No supplied Clean, answer implementation or evaluation data is imported.
"""
import sys
from pathlib import Path
import sys,importlib.util
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import argparse,json,time,hashlib,subprocess
import numpy as np,torch,soundfile as sf,yaml
spec=importlib.util.spec_from_file_location('public_bsrnn_core',R/'external/se-scaling/espnet2/enh/layers/bsrnn.py');core=importlib.util.module_from_spec(spec);spec.loader.exec_module(core)

def main():
 p=argparse.ArgumentParser();p.add_argument('--noisy',type=Path,required=True);p.add_argument('--size',choices=['medium','xlarge','xlarge_dns'],required=True);p.add_argument('--device',default='xpu');p.add_argument('--limit',type=int,default=0);p.add_argument('--derived',action='store_true');p.add_argument('--output-name');p.add_argument('--level-anchor',choices=['none','baseline'],default='none');a=p.parse_args();torch.set_num_threads(4);torch.manual_seed(0)
 if a.derived:
  m=json.loads((a.noisy/'inference_complete.json').read_text());assert m['complete'] and m['provided_clean_used_in_inference'] is False and a.noisy.resolve().is_relative_to(R/'runs')
 else:assert a.noisy.name=='noisy'
 folder=R/f'external/checkpoints/BSRNN_{a.size}';cfg=yaml.safe_load((folder/'config.yaml').read_text());mc=cfg['separator_conf'];w=next(folder.glob('*.pth'));source=json.loads((folder/'source.json').read_text());expected=next(f['sha256'] for f in source['files'] if f['file']==w.name);assert hashlib.sha256(w.read_bytes()).hexdigest()==expected
 model=core.BSRNN(input_dim=cfg['encoder_conf']['n_fft']//2+1,num_channel=mc['num_channels'],num_layer=mc['num_layers'],target_fs=mc['target_fs'],causal=mc['causal']);state=torch.load(w,map_location='cpu',weights_only=True,mmap=True);assert all(k.startswith('separator.bsrnn.') for k in state);model.load_state_dict({k.removeprefix('separator.bsrnn.'):v for k,v in state.items()},strict=True);model.to(a.device).eval();del state
 files=sorted(a.noisy.glob('*.wav'));assert len(files)==164;tag=a.output_name or 'r3_bsrnn_'+a.size+('_level' if a.level_anchor=='baseline' else '');assert Path(tag).name==tag;out=R/'runs'/tag;out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists();started=time.time();nfft=cfg['encoder_conf']['n_fft']*16000//cfg['encoder_conf']['default_fs'];hop=cfg['encoder_conf']['hop_length']*16000//cfg['encoder_conf']['default_fs'];window=torch.hann_window(nfft,device=a.device)
 level_diagnostics=[]
 print(json.dumps({'model':tag,'parameters':sum(p.numel() for p in model.parameters()),'n_fft':nfft,'hop':hop,'input_files':len(files)}),flush=True)
 with torch.inference_mode():
  for i,file in enumerate(files[:a.limit] if a.limit else files):
   x,sr=sf.read(file,dtype='float32');assert sr==16000 and x.ndim==1 and np.isfinite(x).all();t=torch.from_numpy(x[None]).to(a.device);scale=t.std(dim=1,keepdim=True).clamp_min(1e-8) if cfg['model_conf'].get('normalize_variance_per_ch',False) else torch.ones(1,1,device=a.device)
   S=torch.stft(t/scale,nfft,hop_length=hop,window=window,return_complex=True);features=torch.view_as_real(S.transpose(1,2).contiguous());Z=model(features);Z=torch.view_as_complex(Z.contiguous()).transpose(1,2);y=(torch.istft(Z,nfft,hop_length=hop,window=window,length=len(x))*scale)[0].cpu().numpy();assert y.shape==x.shape and np.isfinite(y).all()
   raw_rms=float(np.sqrt(np.mean(y.astype(np.float64)**2)));gain=1.
   if a.level_anchor=='baseline':
    anchor,asr=sf.read(R/'runs/r2_safe_balanced50'/file.name,dtype='float32');assert asr==sr and anchor.shape==x.shape
    gain=float(np.sqrt((np.mean(anchor.astype(np.float64)**2)+1e-20)/(np.mean(y.astype(np.float64)**2)+1e-20)));y=y*gain
    peak=float(np.max(np.abs(y)));y*=min(1.,.999/max(peak,1e-12))
   level_diagnostics.append({'file':file.name,'raw_model_rms':raw_rms,'Noisy_derived_baseline_level_gain':gain,'peak_after_level':float(np.max(np.abs(y)))})
   sf.write(out/file.name,np.clip(y,-1,1-1/32768),sr,subtype='PCM_16')
   if i==0 or (i+1)%20==0 or i+1==len(files):print(json.dumps({'done':i+1,'seconds':round(time.time()-started,2)}),flush=True)
 if not a.limit:
  (out/'level_diagnostics.json').write_text(json.dumps(level_diagnostics,indent=2))
  for file in files:
   ainfo=sf.info(file);binfo=sf.info(out/file.name);assert (ainfo.frames,ainfo.channels,ainfo.samplerate)==(binfo.frames,binfo.channels,binfo.samplerate)
  (out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':[f.name for f in files],'model':'public BSRNN '+a.size,'checkpoint_source':source,'backbone_strictly_loaded':True,'source_revision':subprocess.check_output(['git','-C',str(R/'external/se-scaling'),'rev-parse','HEAD'],text=True).strip(),'device':a.device,'seconds':time.time()-started,'n_fft':nfft,'hop_length':hop,'variance_normalization':'Noisy per-channel std; restored after decoding','normalize_output_peak':False,'level_anchor':a.level_anchor,'level_reference_is_supplied_clean':False,'level_reference':'r2_safe_balanced50 Noisy-derived output' if a.level_anchor=='baseline' else None},indent=2))
if __name__=='__main__':main()
