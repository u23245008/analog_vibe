"""Pinned NVIDIA RE-USE with a mathematically equivalent unfused Mamba scan.
No supplied Clean, task answers, training, or metrics are accessed here.
All learned parameters are loaded strictly. Backend recurrence is checked
against a serial reference before any actual inference is attempted.
"""
import sys
from pathlib import Path
import sys
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
sys.path.insert(0,str(R/'external/checkpoints/REUSE/runtime_deps'))
import argparse,importlib,json,time,types,hashlib
import numpy as np,soundfile as sf,torch
from torch.nn import functional as F
from safetensors.torch import load_file
from external.SEMamba.models.portable_mamba import Mamba,scan,verify_scan

SCAN_MODE='xpu'
SCAN_CHUNK=64
class ReferenceMamba(Mamba):
    def forward(self,h):
        x,z=self.in_proj(h).chunk(2,-1)
        x=F.silu(self.conv1d(x.transpose(1,2))[...,:h.shape[1]].transpose(1,2))
        dt,B,C=torch.split(self.x_proj(x),[self.dt_rank,self.d_state,self.d_state],dim=-1)
        dt=F.softplus(self.dt_proj(dt));A=-self.A_log.float().exp()
        if SCAN_MODE=='cpu':
            from external.SEMamba.models.cpu_scan import offload_scan
            y=offload_scan(x,dt,A,B,C)
        else:y=scan(x,dt,A,B,C,chunk=SCAN_CHUNK)
        return self.out_proj((y+x*self.D)*F.silu(z))

def verify_backend(device):
    cpu_error=verify_scan()
    torch.manual_seed(18)
    x=torch.randn(2,81,9);dt=torch.rand_like(x)*.3;A=-torch.rand(9,5)*30;B=torch.randn(2,81,5);C=torch.randn_like(B)
    carry=torch.zeros(2,9,5);serial=[]
    for t in range(81):
        carry=carry*torch.exp(dt[:,t,:,None]*A)+dt[:,t,:,None]*x[:,t,:,None]*B[:,t,None,:]
        serial.append((carry*C[:,t,None,:]).sum(-1))
    expected=torch.stack(serial,dim=1)
    actual=scan(*[v.to(device) for v in [x,dt,A,B,C]],chunk=SCAN_CHUNK).cpu()
    torch.testing.assert_close(actual,expected,rtol=3e-5,atol=3e-6)
    return {'cpu_parallel_vs_serial_max_error':cpu_error,'device_parallel_vs_serial_max_error':float((actual-expected).abs().max())}

def main():
    global SCAN_MODE,SCAN_CHUNK
    p=argparse.ArgumentParser();p.add_argument('--noisy',type=Path,required=True);p.add_argument('--device',default='xpu');p.add_argument('--scan',choices=['xpu','cpu'],default='xpu');p.add_argument('--scan-chunk',type=int,choices=[64,256],default=64);p.add_argument('--benchmark-only',action='store_true');a=p.parse_args();assert a.noisy.name=='noisy';SCAN_MODE=a.scan;SCAN_CHUNK=a.scan_chunk
    torch.set_num_threads(4);torch.manual_seed(0);proof=verify_backend(a.device)
    folder=R/'external/checkpoints/REUSE';cfg=json.loads((folder/'config.json').read_text());source=json.loads((folder/'source.json').read_text());weight=folder/'model.safetensors';digest=hashlib.sha256(weight.read_bytes()).hexdigest();assert digest==next(f['sha256'] for f in source['files'] if f['file']=='model.safetensors')
    # Only replace the CUDA-dependent Mamba primitive. Original model modules
    # and all checkpoint parameter names are unchanged.
    stub=types.ModuleType('mamba_ssm');stub.Mamba=ReferenceMamba;sys.modules['mamba_ssm']=stub
    pkg=types.ModuleType('reuse_models');pkg.__path__=[str(folder/'models')];sys.modules['reuse_models']=pkg
    core=importlib.import_module('reuse_models.generator_SEMamba_time_d4');stfts=importlib.import_module('reuse_models.stfts')
    model=core.SEMamba(cfg);model.load_state_dict(load_file(str(weight)),strict=True);model.to(a.device).eval()
    files=sorted(a.noisy.glob('*.wav'));assert len(files)==164
    tag='r4_reuse';out=R/('benchmarks/reuse_'+a.scan if a.benchmark_only else 'runs/'+tag);out.mkdir(parents=True,exist_ok=True)
    assert a.benchmark_only or not (out/'inference_complete.json').exists()
    sc=cfg['stft_cfg'];nfft=sc['n_fft']*16000//sc['sampling_rate'];hop=sc['hop_size']*16000//sc['sampling_rate'];win=sc['win_size']*16000//sc['sampling_rate'];compress=cfg['model_cfg']['compress_factor'];started=time.time();levels=[]
    print(json.dumps({'candidate':tag,'parameters':sum(p.numel() for p in model.parameters()),'scan':a.scan,'n_fft':nfft,'hop':hop,'backend_checks':proof}),flush=True)
    with torch.inference_mode():
        for i,file in enumerate(files[:1] if a.benchmark_only else files):
            x,sr=sf.read(file,dtype='float32');assert sr==16000 and x.ndim==1
            t=torch.from_numpy(x[None]).to(a.device)
            mag,phase,_=stfts.mag_phase_stft(t,nfft,hop,win,compress,center=True,addeps=False)
            pred_mag,pred_phase,_=model(mag,phase)
            # Exactly the authors' sweep-artifact suppression rule.
            physical_mag=torch.expm1(F.relu(pred_mag));zero_fraction=(physical_mag==0).sum(1)/physical_mag.shape[1]
            pred_mag[:,:,(zero_fraction>.5)[0]]=0
            y=stfts.mag_phase_istft(pred_mag,pred_phase,nfft,hop,win,compress)[0].cpu().numpy()
            y=np.pad(y,(0,max(0,len(x)-len(y))),constant_values=1e-8)[:len(x)]
            peak_gain=min(1.,.999/max(float(np.max(np.abs(y))),1e-12));y*=peak_gain
            assert y.shape==x.shape and np.isfinite(y).all();sf.write(out/file.name,y,sr,subtype='PCM_16');levels.append({'file':file.name,'peak_limit_gain':peak_gain})
            if i==0 or (i+1)%10==0 or i+1==len(files):print(json.dumps({'done':i+1,'seconds':round(time.time()-started,2)}),flush=True)
    if not a.benchmark_only:
        (out/'level_diagnostics.json').write_text(json.dumps(levels,indent=2))
        (out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':[f.name for f in files],'model':'NVIDIA NemotronLabs RE-USE','checkpoint_source':source,'checkpoint_sha256':digest,'strict_state_load':True,'n_fft':nfft,'hop_length':hop,'input_normalization':'None, official log1p magnitude mapping on physical Noisy waveform','official_sweep_artifact_rule':True,'mamba_backend':'Unfused original Mamba1 equations, '+a.scan,'backend_validation':proof,'official_CUDA_parity_test_available':False,'reference_gain_or_time_fitted':False,'seconds':time.time()-started,'device':a.device},indent=2))

if __name__=='__main__':main()
