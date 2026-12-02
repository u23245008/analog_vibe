"""Noisy-only filename-adjacent context experiment; numerical scoring separate.

Filename adjacency is a hypothesis, not a claim that the clips are contiguous.
The target file is always retained exactly; 0.5 s neighbours are context only.
"""
import sys
from pathlib import Path
import sys
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import argparse,json,re,subprocess,time
import numpy as np
import soundfile as sf

def main():
    p=argparse.ArgumentParser();p.add_argument('--noisy',type=Path,required=True);p.add_argument('--context-ms',type=int,choices=[500,1500,3000],default=500);a=p.parse_args()
    assert a.noisy.name=='noisy'
    names=sorted(x.name for x in a.noisy.glob('*.wav'));assert len(names)==164
    parsed={}
    for n in names:
        m=re.fullmatch(r'(.+)_seg(\d+)_noisy\.wav',n);assert m
        parsed[(m[1],int(m[2]))]=n
    suffix='' if a.context_ms==500 else str(a.context_ms)
    expanded=R/'runs'/('r3_neighbor_input'+suffix);expanded.mkdir(exist_ok=True)
    context=a.context_ms*16
    if not (expanded/'inference_complete.json').exists():
        for n in names:
            m=re.fullmatch(r'(.+)_seg(\d+)_noisy\.wav',n);prefix,idx=m[1],int(m[2])
            x,sr=sf.read(a.noisy/n,dtype='float32');assert sr==16000 and x.shape==(48000,)
            pad=np.pad(x,(context,context),mode='reflect')
            if (prefix,idx-1) in parsed:
                prev,rs=sf.read(a.noisy/parsed[(prefix,idx-1)],dtype='float32');assert rs==sr
                pad[:context]=prev[-context:]
            if (prefix,idx+1) in parsed:
                nex,rs=sf.read(a.noisy/parsed[(prefix,idx+1)],dtype='float32');assert rs==sr
                pad[-context:]=nex[:context]
            assert np.array_equal(pad[context:-context],x)
            sf.write(expanded/n,pad,sr,subtype='PCM_16')
        (expanded/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'kind':'Noisy-derived expanded input, not final evaluation output','context_samples_each_side':context,'selection':'same filename prefix, adjacent segment integer; absent neighbour reflect fallback','reference_gain_or_time_fitted':False},indent=2))
    raw=R/'runs'/('r3_mp_neighbor_uncropped'+suffix)
    if not (raw/'inference_complete.json').exists():
        subprocess.run([str(Path(sys.executable)),str(R/'infer_public.py'),'--noisy',str(expanded),'--model','mp','--device','xpu','--derived','--output-name',raw.name],check=True)
    out=R/'runs'/('r3_mp_neighbor'+suffix);out.mkdir(exist_ok=True)
    if not (out/'inference_complete.json').exists():
        for n in names:
            y,sr=sf.read(raw/n,dtype='float32');assert sr==16000 and y.shape==(48000+2*context,)
            sf.write(out/n,y[context:context+48000],sr,subtype='PCM_16')
        (out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':[raw.name],'algorithm':'MP-SENet with filename-adjacent Noisy context, centre crop','context_ms_each_side':a.context_ms,'fixed_global_recipe':True,'reference_gain_or_time_fitted':False,'not_guaranteed_contiguous':True},indent=2))
    subprocess.run([r'C:/Users/solar/AppData/Local/Programs/Python/Python313/python.exe',str(R/'score_round.py'),out.name],check=True)

if __name__=='__main__':main()
