"""One isolated TFGridNet invocation for a selected pipeline stage."""
from contextlib import nullcontext
import argparse
import json
import shutil
import time
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from infer_gap_r6 import R, W, bridge
from infer_student_r8 import install_exact_istft_length


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--source",required=True);p.add_argument("--tag",required=True)
    p.add_argument("--base",required=True);p.add_argument("--eligible",action="store_true")
    p.add_argument("--student",action="store_true");p.add_argument("--bf16",action="store_true")
    a=p.parse_args();device=json.loads((R/"source_audit.json").read_text())["device"]
    use_bf16=a.bf16 and device in {"cuda","xpu"}
    torch.set_num_threads(4);torch.manual_seed(0);bridge()
    from models.predictor.tfgridnet import TFGridNet
    install_exact_istft_length(TFGridNet)
    ck=torch.load(W/"Predictor.pt",weights_only=True,map_location="cpu",mmap=True)
    model=TFGridNet(**ck["cfg"])
    if a.student:
        del ck
        ck=torch.load(R/"noisy_adaptation_r11/checkpoints/ema_step0192.pt",weights_only=True,map_location="cpu")
        if ck["provided_clean_used"] or ck["validation_audio_used"]: raise ValueError("Invalid student provenance")
    model.load_state_dict(ck.get("generator",ck.get("model")),strict=True);del ck
    model.to(device).eval();model.requires_grad_(False)
    source=R/"dataset/validation/noisy" if a.source=="noisy" else R/"runs"/a.source
    bm=json.loads((R/"runs"/a.base/"inference_complete.json").read_text());names=sorted(bm["input_files"])
    eligible=set(json.loads((source/"inference_complete.json").read_text())["eligible_files"]) if a.eligible else set(names)
    out=R/"runs"/a.tag;out.mkdir(exist_ok=True);started=time.time()
    with torch.inference_mode():
        for i,n in enumerate(names):
            if n not in eligible:
                shutil.copyfile(R/"runs"/a.base/n,out/n);continue
            x,sr=sf.read(source/n,dtype="float32");b,bsr=sf.read(R/"runs"/a.base/n,dtype="float32")
            if sr!=bsr or sr!=16000 or x.shape!=b.shape: raise ValueError(n)
            ctx=torch.autocast(device,dtype=torch.bfloat16) if use_bf16 else nullcontext()
            with ctx:y=model(torch.from_numpy(x[None]).to(device),sr=16000)[0].float().cpu().numpy()
            if not np.isfinite(y).all(): raise ValueError("Non-finite model output")
            y*=np.sqrt((np.mean(b.astype("float64")**2)+1e-20)/(np.mean(y.astype("float64")**2)+1e-20))
            y*=min(1.,.999/max(float(abs(y).max()),1e-12));sf.write(out/n,y,sr,subtype="PCM_16")
            if i==0 or (i+1)%16==0: print(json.dumps({"stage":a.tag,"done":i+1,"seconds":time.time()-started}),flush=True)
    (out/"inference_complete.json").write_text(json.dumps({
        "complete":True,"provided_clean_used_in_inference":False,"input_files":names,
        "parents":[a.base,a.source],"eligible_files":sorted(eligible),"student":a.student,
        "precision":"bfloat16" if use_bf16 else "float32","device":device,"strict_state_load":True,
    },indent=2))

if __name__=="__main__":main()
