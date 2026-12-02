"""Public TF-Locoformer DNS inference. Supplied Noisy only, no scoring imports.

The authors' standalone backbone is loaded strictly, with their pinned RoPE.
Input std normalization and STFT follow the official checkpoint config.
Output scale is anchored before PCM writing using an eligible Noisy-derived
baseline, never supplied Clean. Raw scale diagnostics are retained.
"""
import sys
from pathlib import Path
import sys
R=Path(__file__).resolve().parent
E=R/'external/tf-locoformer'
sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
sys.path.insert(0,str(E));sys.path.insert(0,str(E/'runtime_deps'))
import argparse,json,time,hashlib,subprocess
import numpy as np,soundfile as sf,torch,yaml
from standalone.tflocoformer_separator import TFLocoformerSeparator

def main():
    p=argparse.ArgumentParser();p.add_argument('--noisy',type=Path,required=True);p.add_argument('--device',default='xpu');p.add_argument('--variant',choices=['normal','polarity'],default='normal');p.add_argument('--output-name');p.add_argument('--derived',action='store_true');a=p.parse_args()
    if a.derived:
        assert a.noisy.resolve().is_relative_to(R/'runs')
        m=json.loads((a.noisy/'inference_complete.json').read_text());assert m['complete'] and m['provided_clean_used_in_inference'] is False
    else:assert a.noisy.name=='noisy'
    torch.set_num_threads(4);torch.manual_seed(0)
    folder=E/'egs2/dns_ins20/enh1/exp/enh_train_enh_tflocoformer_raw'
    cfg=yaml.safe_load((folder/'config.yaml').read_text());weight=folder/'valid.loss.ave_5best.pth'
    model=TFLocoformerSeparator(**cfg['separator_conf'])
    ck=torch.load(weight,map_location='cpu',weights_only=True,mmap=True)
    assert all(k.startswith('separator.') for k in ck)
    model.load_state_dict({k.removeprefix('separator.'):v for k,v in ck.items()},strict=True)
    del ck
    model.to(a.device).eval()
    tag=a.output_name or ('r4_loco_dns'+('_polarity' if a.variant=='polarity' else ''))
    assert Path(tag).name==tag
    out=R/'runs'/tag;out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
    files=sorted(a.noisy.glob('*.wav'));assert len(files)==164
    nfft=cfg['encoder_conf']['n_fft'];hop=cfg['encoder_conf']['hop_length'];window=torch.hann_window(nfft,device=a.device)
    diagnostics=[];started=time.time()
    print(json.dumps({'candidate':tag,'parameters':sum(p.numel() for p in model.parameters()),'n_fft':nfft,'hop':hop,'files':len(files)}),flush=True)
    with torch.inference_mode():
        for i,file in enumerate(files):
            x,sr=sf.read(file,dtype='float32');assert sr==16000 and x.ndim==1 and np.isfinite(x).all()
            sign=-1. if a.variant=='polarity' else 1.
            t=torch.from_numpy((x*sign)[None]).to(a.device)
            scale=t.std(dim=1,keepdim=True).clamp_min(1e-8)
            spec=torch.stft(t/scale,nfft,hop_length=hop,window=window,return_complex=True)
            pred=model(spec.transpose(1,2))[:,0].transpose(1,2)
            y=(torch.istft(pred,nfft,hop_length=hop,window=window,length=len(x))*scale)[0].cpu().numpy()*sign
            anchor,rsr=sf.read(R/'runs/r2_safe_balanced50'/file.name,dtype='float32')
            # Expanded inputs keep the 3 s baseline in the centre.
            assert rsr==sr and len(x)>=len(anchor)
            centre=(len(x)-len(anchor))//2;target=y[centre:centre+len(anchor)]
            raw_rms=float(np.sqrt(np.mean(target.astype(np.float64)**2)+1e-20))
            gain=float(np.sqrt((np.mean(anchor.astype(np.float64)**2)+1e-20)/(np.mean(target.astype(np.float64)**2)+1e-20)))
            y=y*gain;peak=float(np.max(np.abs(y)));peak_gain=min(1.,.999/max(peak,1e-12));y*=peak_gain
            assert y.shape==x.shape and np.isfinite(y).all()
            sf.write(out/file.name,y,sr,subtype='PCM_16')
            diagnostics.append({'file':file.name,'raw_model_centre_rms':raw_rms,'Noisy_derived_level_gain':gain,'peak_limit_gain':peak_gain})
            if i==0 or (i+1)%10==0 or i+1==len(files):print(json.dumps({'done':i+1,'seconds':round(time.time()-started,1)}),flush=True)
    for file in files:
        ainfo=sf.info(file);binfo=sf.info(out/file.name);assert (ainfo.frames,ainfo.channels,ainfo.samplerate)==(binfo.frames,binfo.channels,binfo.samplerate)
    (out/'level_diagnostics.json').write_text(json.dumps(diagnostics,indent=2))
    (out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':[f.name for f in files],'model':'MERL TF-Locoformer DNS, official standalone','variant':a.variant,'derived_input':a.noisy.name if a.derived else None,'source_url':'https://github.com/merlresearch/tf-locoformer','source_revision':subprocess.check_output(['git','-C',str(E),'rev-parse','HEAD'],text=True).strip(),'checkpoint_sha256':hashlib.sha256(weight.read_bytes()).hexdigest(),'config':cfg['separator_conf'],'n_fft':nfft,'hop_length':hop,'input_normalization':'Noisy sample std','output_level_reference':'r2_safe_balanced50 Noisy-derived RMS, before PCM saving','provided_clean_level_fitting':False,'strict_state_load':True,'rotary_embedding_torch':'0.6.1','device':a.device,'seconds':time.time()-started},indent=2))

if __name__=='__main__':main()
