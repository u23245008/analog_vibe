"""Small deterministic warm-start correction by external BSRNN-Flow, Noisy only."""
import sys
from infer_flow_r9 import R,load_model
from pathlib import Path
import argparse,json,time,hashlib,warnings
import torch,numpy as np,soundfile as sf

def main():
 p=argparse.ArgumentParser();p.add_argument('--benchmark',action='store_true');a=p.parse_args();torch.set_num_threads(2);model,cfg=load_model();model.current_fs=16000;model.eval()
 from torch.ao.quantization import quantize_dynamic
 model=quantize_dynamic(model,{torch.nn.LSTM,torch.nn.Linear},dtype=torch.qint8,inplace=True);base='r38_resolution_fusion_a10_p50';meta=json.loads((R/'runs'/base/'inference_complete.json').read_text());assert meta['complete'] and not meta['provided_clean_used_in_inference'];data=Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root']);root=R/'research_r48';root.mkdir(exist_ok=True);out=R/'runs/r48_flow_warm10';out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists();nfft=cfg.n_fft*16000//48000;hop=cfg.hop_length*16000//48000;window=torch.hann_window(nfft);fraction=.1;t0=float(cfg.T_rev)*fraction;started=time.time();diagnostics=[]
 if a.benchmark:
  names=json.loads((R/'noisy_only_cache/train_gap_native_r34/sparse_complete.json').read_text())['train_noisy_input_files'][:1];source=data/'train/noisy';anchors=R/'noisy_only_cache/train_gap_native_r34/voices'
 else:names=sorted(meta['input_files']);source=data/'validation/noisy';anchors=R/'runs'/base
 def encode(x):
  z=torch.stft(torch.from_numpy(x[None]),nfft,hop_length=hop,window=window,return_complex=True);return (z.abs()**cfg.spec_abs_exponent*torch.exp(1j*z.angle())*cfg.spec_factor).unsqueeze(1)
 def decode(z):
  z=z.squeeze(1)/cfg.spec_factor;z=z.abs()**(1/cfg.spec_abs_exponent)*torch.exp(1j*z.angle());return torch.istft(z,nfft,hop_length=hop,window=window,length=48000)[0].numpy()
 with torch.inference_mode():
  for i,name in enumerate(names):
   x,sr=sf.read(source/name,dtype='float32');b,bsr=sf.read(anchors/name,dtype='float32');assert sr==bsr==16000 and x.shape==b.shape==(48000,);Y,B=[encode(v) for v in [x,b]];error=float(abs(decode(B)-b).max());assert error<1e-5;state=(1-fraction)*B+fraction*Y;velocity=-model(torch.cat([state,Y],dim=1),torch.tensor([t0]));proposal=decode(state-t0*velocity.to(torch.complex64));finite=bool(np.isfinite(proposal).all())
   if not finite:y=b.copy();relative=0.
   else:
    delta=proposal-b;relative=float(np.sqrt(np.mean(delta.astype('float64')**2)/(np.mean(b.astype('float64')**2)+1e-20)));delta*=min(1.,.1/max(relative,1e-12));y=b+delta;y*=np.sqrt((np.mean(b.astype('float64')**2)+1e-20)/(np.mean(y.astype('float64')**2)+1e-20));y*=min(1.,.999/max(float(abs(y).max()),1e-12))
   assert y.shape==b.shape and np.isfinite(y).all();diagnostics.append({'file':name,'proposal_finite':finite,'raw_proposal_relative_change_rms':relative,'analysis_roundtrip_max_error':error});sf.write((root if a.benchmark else out)/name,y,sr,subtype='PCM_16')
   if a.benchmark or (i+1)%8==0 or i+1==len(names):print(json.dumps({'candidate':'r48_flow_warm10','done':i+1,'total':len(names),'seconds':time.time()-started,'raw_change':relative}),flush=True)
 common={'complete':not a.benchmark,'provided_clean_used_in_inference':False,'input_files':names,'parents':[base] if not a.benchmark else [],'model':'Public BSRNN-Flow EMA, CPU dynamic-int8 Linear/LSTM; small deterministic warm-start step','checkpoint_source':json.loads((R/'external/checkpoints/BSRNN_Flow2026/source.json').read_text()),'fraction_of_T_rev':fraction,'actual_time':t0,'solver':'One experimental deterministic warm-start Euler correction, not the official full stochastic sampler','maximum_change_rms_fraction':.1,'reference_gain_or_time_fitted':False,'Noisy_derived_baseline_rms_preserved':True,'fixed_global_recipe':True,'per_file_oracle_selection':False,'seconds':time.time()-started}
 if a.benchmark:(root/'benchmark.json').write_text(json.dumps({**common,'source':'One existing Train Noisy and its public-GAP estimate, no supplied labels','diagnostics':diagnostics},indent=2))
 else:(out/'inference_complete.json').write_text(json.dumps(common,indent=2));(root/'diagnostics.json').write_text(json.dumps(diagnostics,indent=2))
if __name__=='__main__':main()
