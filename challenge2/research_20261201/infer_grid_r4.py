"""Official URGENT25 TFGridNetV3, Noisy-only standalone native complex bridge.
Only three ESPnet utility imports are replaced; network code is unchanged.
Only the checkpoint's PReLU/native torch-complex configuration is supported.
"""
import sys
from pathlib import Path
import sys
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import argparse,json,time,hashlib
import numpy as np,soundfile as sf,torch,yaml
from torch import nn

def load_core():
    path=R/'external/TFGridNetUrgent25/tfgridnetv3_separator.py'
    source=path.read_text()
    for line in ['from espnet2.enh.layers.complex_utils import is_complex, new_complex_like','from espnet2.enh.separator.abs_separator import AbsSeparator','from espnet2.torch_utils.get_layer_from_string import get_layer']:
        assert source.count(line)==1;source=source.replace(line,'# Native torch-only bridge supplied by the independent runner')
    def new_complex_like(ref,pair):
        assert torch.is_complex(ref)
        return torch.complex(*pair)
    def get_layer(name):
        assert name=='prelu'
        return nn.PReLU
    scope={'__name__':'official_tfgridnetv3_native','is_complex':torch.is_complex,'new_complex_like':new_complex_like,'AbsSeparator':nn.Module,'get_layer':get_layer}
    exec(compile(source,str(path),'exec'),scope)
    return scope['TFGridNetV3']

def main():
    p=argparse.ArgumentParser();p.add_argument('--noisy',type=Path,required=True);p.add_argument('--device',default='xpu');p.add_argument('--variant',choices=['normal','polarity'],default='normal');a=p.parse_args();assert a.noisy.name=='noisy'
    torch.set_num_threads(4);torch.manual_seed(0)
    folder=R/'external/checkpoints/TFGridNetUrgent25';cfg=yaml.safe_load((folder/'config.yaml').read_text());source=json.loads((folder/'source.json').read_text());weight=folder/'valid.loss.ave_5best.pth';assert hashlib.sha256(weight.read_bytes()).hexdigest()==source['sha256']
    model=load_core()(input_dim=257,**cfg['separator_conf'])
    ck=torch.load(weight,map_location='cpu',weights_only=True,mmap=True);assert all(k.startswith('separator.') for k in ck);model.load_state_dict({k.removeprefix('separator.'):v for k,v in ck.items()},strict=True);del ck
    model.to(a.device).eval();tag='r4_grid_urgent'+('_polarity' if a.variant=='polarity' else '');out=R/'runs'/tag;out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
    files=sorted(a.noisy.glob('*.wav'));assert len(files)==164
    nfft=cfg['encoder_conf']['n_fft']*16000//cfg['encoder_conf']['default_fs'];hop=cfg['encoder_conf']['hop_length']*16000//cfg['encoder_conf']['default_fs'];window=torch.hann_window(nfft,device=a.device);started=time.time();levels=[]
    print(json.dumps({'candidate':tag,'parameters':sum(p.numel() for p in model.parameters()),'n_fft':nfft,'hop':hop,'files':len(files)}),flush=True)
    with torch.inference_mode():
        for i,file in enumerate(files):
            x,sr=sf.read(file,dtype='float32');assert sr==16000 and x.ndim==1
            sign=-1. if a.variant=='polarity' else 1.;t=torch.from_numpy((x*sign)[None]).to(a.device);scale=t.std(dim=1,keepdim=True).clamp_min(1e-8)
            spec=torch.stft(t/scale,nfft,hop_length=hop,window=window,return_complex=True).transpose(1,2)
            pred=model(spec,torch.tensor([spec.shape[1]],device=a.device))[0][0].transpose(1,2)
            y=(torch.istft(pred,nfft,hop_length=hop,window=window,length=len(x))*scale)[0].cpu().numpy()*sign
            b,bsr=sf.read(R/'runs/r2_safe_balanced50'/file.name,dtype='float32');assert b.shape==x.shape and bsr==sr
            gain=float(np.sqrt((np.mean(b.astype(np.float64)**2)+1e-20)/(np.mean(y.astype(np.float64)**2)+1e-20)));y*=gain;peak_gain=min(1.,.999/max(float(np.max(np.abs(y))),1e-12));y*=peak_gain
            assert y.shape==x.shape and np.isfinite(y).all();sf.write(out/file.name,y,sr,subtype='PCM_16');levels.append({'file':file.name,'Noisy_derived_level_gain':gain,'peak_limit_gain':peak_gain})
            if i==0 or (i+1)%20==0 or i+1==len(files):print(json.dumps({'done':i+1,'seconds':round(time.time()-started,1)}),flush=True)
    (out/'level_diagnostics.json').write_text(json.dumps(levels,indent=2))
    (out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':[f.name for f in files],'model':'Official URGENT25 TFGridNetV3','variant':a.variant,'checkpoint_source':source,'implementation_source':json.loads((R/'external/TFGridNetUrgent25/source.json').read_text()),'bridge':'Only native complex constructors, nn.Module base, and checkpoint PReLU lookup; original network operations unmodified','n_fft':nfft,'hop_length':hop,'normalization':'Noisy input std; eligible Noisy-derived baseline RMS before PCM saving','reference_gain_or_time_fitted':False,'strict_state_load':True,'device':a.device,'seconds':time.time()-started},indent=2))

if __name__=='__main__':main()
