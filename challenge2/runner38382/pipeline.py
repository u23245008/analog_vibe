"""Only the selected generality-qualified path, using local immutable assets."""
from pathlib import Path
import hashlib,io,json,gc
import numpy as np
import soundfile as sf
import torch
from runner38365.pipeline import Pipeline as Base
from runner38365.correctors import NativeGuidedCorrector
from runner38365.models import load_reference_model
from runner38365.io import atomic
from .math import native_exact,transfer

ROOT=Path(__file__).resolve().parents[1]
ASSETS=ROOT/'assets38382'

def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def manifest():
    q=json.loads((ASSETS/'manifest.json').read_text())
    assert q['candidate']=='r261_wave_s35' and q['settings']['mode']=='wave'
    for v in q['weights'].values():
        path=ASSETS/v['path']
        if not path.is_file() or digest(path)!=v['sha256']:
            raise RuntimeError('Missing/incomplete selected weight; run git lfs pull: '+str(path))
    return q

def enhance_job(job,device='cpu'):
    """Use only intermediates derived from this job's exact current Noisy inputs."""
    job=Path(job);cfg=manifest();torch.set_num_threads(2)
    rows=json.loads((job/'input_manifest.json').read_text())
    names=[c['name'] for row in rows for c in row['chunks'] if not c.get('silent',False)]
    root=job/'selected38382';root.mkdir(exist_ok=True)
    sources=[Path(__file__),Path(__file__).with_name('math.py'),ASSETS/'manifest.json']
    signature={p.name:digest(p) for p in sources}
    state=root/'configuration.json'
    if state.exists():
        if json.loads(state.read_text())!=signature:raise RuntimeError('Selected model changed; use a fresh work directory')
    else:atomic(state,signature)
    out=root/'final38382'
    marker=out/'inference_complete.json'
    if marker.exists():
        assert {p.name for p in out.glob('*.wav')}==set(names)
        return out
    out.mkdir(exist_ok=True)
    if not names:
        atomic(marker,{'complete':True,'files':0,'reference_audio_read':False});return out
    parent=job/'selected38365'
    assert (parent/'final38365/inference_complete.json').exists(), 'Base dependency run incomplete'
    weight=lambda key:ASSETS/cfg['weights'][key]['path']
    head=NativeGuidedCorrector().eval().requires_grad_(False)
    q=torch.load(weight('head'),map_location='cpu',weights_only=True)
    assert not q['provided_course_Clean_used'];head.load_state_dict(q['model'])
    initial=load_reference_model(weight('initial_native'),device=device)
    learned=load_reference_model(weight('general_native'),device=device)
    fingerprints={}
    with torch.inference_mode():
        for index,name in enumerate(names):
            path=job/'dataset/validation/noisy'/name
            x,s=sf.read(path,dtype='float32')
            general,t=sf.read(parent/'general_parent'/name,dtype='float32')
            old=np.load(parent/'native177'/(Path(name).stem+'.npy'),allow_pickle=False).astype('float32')
            assert s==t==16000 and x.shape==general.shape==old.shape==(48000,)
            tensor=lambda v:torch.from_numpy(v)[None]
            b=head(tensor(x),tensor(general),tensor(old),cfg['head_strength'])[0].numpy()
            stream=io.BytesIO();sf.write(stream,np.clip(b,-.999969,.999969),16000,format='WAV',subtype='PCM_16');stream.seek(0);b=sf.read(stream)[0]
            tx=tensor(x).to(device)
            a=native_exact(initial,tx)[0].cpu().numpy().astype(float)
            n=native_exact(learned,tx)[0].cpu().numpy().astype(float)
            settings=cfg['settings']
            y=transfer(x.astype(float),b,a,n,settings['native_strength'],settings['whole_strength'],mode=settings['mode'],native_gate=settings['native_gate'])
            assert y.shape==(48000,) and np.isfinite(y).all()
            sf.write(out/name,y,16000,subtype='PCM_16');fingerprints[name]=digest(path)
            print(json.dumps({'selected38382_outputs':index+1,'total':len(names)}),flush=True)
    del head,initial,learned;gc.collect()
    if device=='xpu':torch.xpu.empty_cache()
    elif device=='cuda':torch.cuda.empty_cache()
    atomic(marker,{'complete':True,'candidate':cfg['candidate'],'files':len(names),'input_files':names,'input_sha256':fingerprints,'reference_audio_read':False,'course_Clean_used':False,'additional_downloads':False})
    return out

class Pipeline(Base):
    def run(self):
        manifest()  # Fail on missing new weights before starting the heavy base.
        super().run()
        return enhance_job(self.job,self.device)
