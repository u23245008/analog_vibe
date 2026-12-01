"""Official TUSS large speech/background separation, supplied Noisy only.
Official network and STFT helpers are retained. An unused torchaudio resampling
import is removed in-memory; actual resampling uses scipy, with output cropped
to the original exact sample count. No supplied Clean or scoring is imported.
"""
import sys
from pathlib import Path
import sys
R=Path(__file__).resolve().parent;E=R/'external/unified-source-separation'
sys.path.insert(0,str(R/'model_env/Lib/site-packages'));sys.path.insert(0,str(E));sys.path.insert(0,str(R/'external/tf-locoformer/runtime_deps'))
import argparse,json,time,types,hashlib,subprocess
import numpy as np,soundfile as sf,torch,yaml
from scipy.signal import resample_poly

def import_official():
    helper=E/'utils/audio_utils.py';source=helper.read_text();line='from torchaudio.functional import resample as torchaudio_resample';assert source.count(line)==1
    source=source.replace(line,'# Runner resamples outside the model using scipy; torchaudio is not used.')
    module=types.ModuleType('utils.audio_utils');module.__file__=str(helper)
    exec(compile(source,str(helper),'exec'),module.__dict__);sys.modules['utils.audio_utils']=module
    from nets.model_wrapper import SeparationModel
    return SeparationModel,module

def main():
    p=argparse.ArgumentParser();p.add_argument('--noisy',type=Path,required=True);p.add_argument('--device',default='xpu');p.add_argument('--validate-only',action='store_true');a=p.parse_args();assert a.noisy.name=='noisy';torch.set_num_threads(4);torch.manual_seed(0)
    core,helpers=import_official();folder=E/'pretrained_models/tuss.large.2-4src';cfg=yaml.safe_load((folder/'hparams.yaml').read_text());weight=folder/'checkpoints/model.pth'
    digest=hashlib.sha256(weight.read_bytes()).hexdigest();assert digest=='1ed66c06944ef197c9f0ff585c1643ffec25a9925641c02ad6c108a88dfe5acd'
    model=core(cfg['encoder_name'],cfg['encoder_conf'],cfg['decoder_name'],cfg['decoder_conf'],cfg['model_name'],cfg['model_conf'],cfg['css_conf'],cfg['variance_normalization'])
    ck=torch.load(weight,map_location='cpu',weights_only=True,mmap=True)
    assert isinstance(ck,dict)
    model.load_state_dict({k.removeprefix('model.'):v for k,v in ck.items()},strict=True);del ck
    files=sorted(a.noisy.glob('*.wav'));assert len(files)==164
    x,sr=sf.read(files[0],dtype='float32');assert sr==16000
    x48=resample_poly(x,3,1).astype(np.float32);t=torch.from_numpy(x48[None]);z=helpers.do_istft(helpers.do_stft(t,**cfg['encoder_conf']),**cfg['decoder_conf'])
    err=float(torch.max(torch.abs(z[:,:len(x48)]-t)));assert err<1e-5,err
    print(json.dumps({'parameters':sum(p.numel() for p in model.parameters()),'official_stft_identity_max_error':err,'checkpoint_sha256':digest,'strict_load':True}),flush=True)
    if a.validate_only:return
    tag='r4_tuss_large';out=R/'runs'/tag;out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists();model.to(a.device).eval();started=time.time();levels=[]
    with torch.inference_mode():
        for i,file in enumerate(files):
            x,sr=sf.read(file,dtype='float32');assert sr==16000 and x.ndim==1
            work=resample_poly(x,3,1).astype(np.float32)
            y=model(torch.from_numpy(work[None]).to(a.device),[['speech','sfxbg']])[0,0].cpu().numpy()[:len(work)]
            y=resample_poly(y,1,3).astype(np.float32);assert len(y)>=len(x);y=y[:len(x)]
            peak_gain=min(1.,.999/max(float(np.max(np.abs(y))),1e-12));y*=peak_gain
            assert y.shape==x.shape and np.isfinite(y).all();sf.write(out/file.name,y,sr,subtype='PCM_16');levels.append({'file':file.name,'peak_limit_gain':peak_gain})
            if i==0 or (i+1)%10==0 or i+1==len(files):print(json.dumps({'done':i+1,'seconds':round(time.time()-started,1)}),flush=True)
    (out/'level_diagnostics.json').write_text(json.dumps(levels,indent=2))
    (out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':[f.name for f in files],'model':'MERL TUSS large 2-4 source','prompts':['speech','sfxbg'],'selected_output':'speech','source_url':'https://github.com/merlresearch/unified-source-separation','source_revision':subprocess.check_output(['git','-C',str(E),'rev-parse','HEAD'],text=True).strip(),'checkpoint_sha256':digest,'normalization':'Official Noisy variance normalization and restoration; no baseline or reference level fitting','resampling':'scipy resample_poly 16k->48k->16k, exact output crop','official_stft_identity_max_error':err,'strict_state_load':True,'rotary_embedding_torch':'0.6.1','device':a.device,'seconds':time.time()-started},indent=2))

if __name__=='__main__':main()
