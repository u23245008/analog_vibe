"""The single selected recipe. No grid search or reference-driven routing."""
from __future__ import annotations
import json
import hashlib
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import stft, istft


class Pipeline:
    def __init__(self, job: Path, device: str):
        self.job, self.device = job, device
        self.noisy = job / "dataset/validation/noisy"
        self.names = sorted(p.name for p in self.noisy.glob("*.wav"))
        self.started = time.time()

    def stage(self, script, *args, completed=None):
        if completed and (self.job / "runs" / completed / "inference_complete.json").exists():
            return
        # A resume stays inside this job; no historical research outputs are read.
        key=hashlib.sha256(json.dumps([script,*map(str,args)]).encode()).hexdigest()
        marker=self.job/"stage_done"/(key+".json")
        if marker.exists() and not completed:return
        print(f"[38005] {script} {' '.join(map(str,args))}", flush=True)
        env = os.environ.copy()
        env.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1",
                   HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
        with (self.job / "stage.log").open("a", encoding="utf-8") as log:
            subprocess.run([sys.executable, "-u", str(self.job / (script + ".py")), *map(str,args)],
                           cwd=self.job, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        marker.parent.mkdir(exist_ok=True)
        marker.write_text(json.dumps({"script":script,"args":list(map(str,args)),"complete":True}))

    def read(self, tag, n, dtype="float32"):
        x, sr = sf.read(self.job / "runs" / tag / n, dtype=dtype)
        if sr != 16000 or x.shape != (48000,) or not np.isfinite(x).all():
            raise ValueError(f"Invalid stage output: {tag}/{n}")
        return x

    def render(self, tag, parents, function, workers=1):
        out = self.job / "runs" / tag
        if (out / "inference_complete.json").exists():
            return
        out.mkdir(exist_ok=True)
        def write(n):
            y = function(n)
            if y.shape != (48000,) or not np.isfinite(y).all():
                raise ValueError(f"Invalid output: {tag}/{n}")
            sf.write(out / n, np.clip(y, -1, 1-1/32768), 16000, subtype="PCM_16")
        if workers==1:
            for n in self.names:write(n)
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:list(pool.map(write,self.names))
        (out / "inference_complete.json").write_text(json.dumps({
            "complete": True, "provided_clean_used_in_inference": False,
            "input_files": self.names, "parents": parents, "fixed_global_recipe": True,
        }, indent=2), encoding="utf-8")

    def ensembles(self, recipes):
        recipes = [r for r in recipes if not (self.job/"runs"/r["name"]/"inference_complete.json").exists()]
        if recipes:
            content=json.dumps(recipes,sort_keys=True)
            p = self.job / ("selected_recipes_"+hashlib.sha256(content.encode()).hexdigest()[:16]+".json")
            p.write_text(content, encoding="utf-8")
            self.stage("ensemble_recipe", p)

    def contrast(self, base, strength):
        name = f"pcs_{int(strength*100)}_{base}"
        self.stage("contrast_candidates", "--base", base, "--strengths", strength, completed=name)
        return name

    def decouple(self, base, expert, tag, alpha, beta, preserve=True):
        name = f"{tag}_a{int(alpha*100)}_p{int(beta*100)}"
        args = ["--base",base,"--expert",expert,"--tag",tag,"--magnitudes",alpha,"--phases",beta]
        if preserve: args += ["--preserve-rms"]
        self.stage("r4_decoupled_fusion", *args, completed=name)
        return name

    def delta(self, base, original, context, tag, mode="envelope", strength=1.):
        self.stage("r3_context_delta", "--base",base,"--original-expert",original,
                   "--context-parent",context,"--tag",tag,
                   completed=f"{tag}_{mode}{int(strength*100)}")
        return f"{tag}_{mode}{int(strength*100)}"

    def public(self, model, source=None, tag=None, variant="normal"):
        name = tag or (model + ("_"+variant if variant!="normal" else ""))
        args = ["--noisy",source or self.noisy,"--model",model,"--device",self.device,"--variant",variant]
        if source: args += ["--derived","--output-name",name]
        elif tag: args += ["--output-name",name]
        self.stage("infer_public", *args, completed=name)

    def dpdf(self):
        # Use the pinned, locally verified ONNX file; never fetch latest at inference.
        from dpdfnet.api import _enhance_with_runtime
        from dpdfnet.onnx_backend import build_runtime_model
        runtime = build_runtime_model(self.job/"external/checkpoints/DPDFNet/onnx/dpdfnet8.onnx")
        def run(n):
            x, sr = sf.read(self.noisy/n,dtype="float32")
            return _enhance_with_runtime(x,sr,runtime=runtime,model_sample_rate=16000,attn_limit_db=None)
        self.render("dpdf8",[],run,workers=4)

    def baseline(self, source=None, tag=""):
        # Sign-flip TTA of Zip/Moss/MP, power fusion, then 10% DPDF and PCS .25.
        prefix = tag + "_" if tag else ""
        for model in ["zip","moss","mp"]:
            for variant in ["normal","polarity"]:
                name=prefix+model+("_polarity" if variant=="polarity" else "")
                self.public(model,source,name,variant)
        recipes=[]
        for model in ["zip","moss","mp"]:
            recipes.append(dict(name=prefix+"tta_"+model, parents=[prefix+model,prefix+model+"_polarity"],weights=[.5,.5]))
        recipes.append(dict(name=prefix+"triple",parents=[prefix+"tta_"+m for m in ["zip","moss","mp"]],weights=[.25,.25,.5],spectral_power=2))
        if not source:
            self.dpdf()
            recipes.append(dict(name="dpdf_mix10",parents=["triple","dpdf8"],weights=[.9,.1]))
        self.ensembles(recipes)
        if not source: return self.contrast("dpdf_mix10",.25)
        # The partial recipe in the original pipeline is the same whole 3.3556 chain.
        from dpdfnet.api import _enhance_with_runtime
        from dpdfnet.onnx_backend import build_runtime_model
        runtime=build_runtime_model(self.job/"external/checkpoints/DPDFNet/onnx/dpdfnet8.onnx")
        def d(n):
            x,sr=sf.read(source/n,dtype="float32")
            return _enhance_with_runtime(x,sr,runtime=runtime,model_sample_rate=16000,attn_limit_db=None)
        self.render(prefix+"dpdf8",[],d,workers=4)
        self.ensembles([dict(name=prefix+"dpdf_mix10",parents=[prefix+"triple",prefix+"dpdf8"],weights=[.9,.1])])
        return self.contrast(prefix+"dpdf_mix10",.25)

    def run(self):
        self.baseline()
        self.stage("infer_cleanmel","--noisy",self.noisy,"--device",self.device,completed="cleanmel_L_map")
        self.stage("new_model_fusion","--expert","cleanmel_L_map",completed="new_cleanmel_L_map_basephase25")
        base=self.contrast("new_cleanmel_L_map_basephase25",.25)
        self.stage("r2_repeat_noise_probe")
        self.exclude_same_recording_references()
        self.stage("r2_shared_noise_cancel","--threshold",.35,"--tag","shared35",completed="r2_shared35_noise_input")
        # Re-run the selected baseline and CleanMel only on current eligible inputs.
        diagnostics=json.loads((self.job/"runs/r2_shared35_noise_input/noisy_only_diagnostics.json").read_text())
        eligible={x["file"] for x in diagnostics if x["applied"]}
        self.shared_baseline(base, eligible)
        self.ensembles([dict(name="r2_safe_balanced50",parents=[base,"pcs_25_r2_shared35_balanced_pre"],weights=[.5,.5])])
        self.stage("r3_neighbor_context","--noisy",self.noisy,"--context-ms",3000,completed="r3_mp_neighbor3000")
        r3=self.delta("r2_safe_balanced50","mp","r3_mp_neighbor3000","r3_context3000_delta","wave",.25)
        for variant in ["normal","polarity"]:
            self.stage("infer_loco_r4","--noisy",self.noisy,"--device",self.device,"--variant",variant,
                       completed="r4_loco_dns"+("_polarity" if variant=="polarity" else ""))
        self.ensembles([dict(name="r4_loco_tta",parents=["r4_loco_dns","r4_loco_dns_polarity"],weights=[.5,.5])])
        tta=self.decouple(r3,"r4_loco_tta","r4_tta_decoupled",.35,.5,False)
        pcs=self.contrast(tta,.13)
        self.loco_context()
        review=self.delta(pcs,"r4_loco_dns","r4_loco_ctx500","r4_review_context_delta")
        self.stage("infer_loco_r4","--noisy",self.job/"runs/r2_shared35_noise_input","--device",self.device,
                   "--derived","--output-name","r5_loco_shared",completed="r5_loco_shared")
        self.stage("infer_loco_aug_r5","--noisy",self.noisy,completed="r5_loco_preemph25")
        self.ensembles([dict(name="r5_loco_diverse5",parents=["r4_loco_dns","r4_loco_dns_polarity","r4_loco_ctx500","r5_loco_shared","r5_loco_preemph25"],weights=[.2]*5)])
        def shelf(n):
            b=self.read(review,n);B=stft(b,nperseg=400,noverlap=300)[2];f=np.arange(201)[:,None]*40.
            Z=B*10**((.5/(1+(f/350)**4)-6*(f/3000)**4/(1+(f/3000)**4))/20)
            return restore(istft(Z,nperseg=400,noverlap=300)[1][:48000],b)
        self.render("r5_high_shelf_3000_6",[review],shelf)
        diverse=self.decouple("r5_high_shelf_3000_6","r5_loco_diverse5","r5_diverse5_fusion",0,.5)
        self.delta(diverse,"r4_loco_dns","r5_loco_shared","r5_final_merge")
        self.stage("infer_gap_r6","--noisy",self.noisy,"--device",self.device,"--predictor-only",completed="r6_gap_predictor")
        self.stage("r6_band_fusion",completed="r6_band_50_25_10")
        for script in ["probe_train_noise_r8","cancel_train_noise_r8","infer_trainbank_r8"]:
            self.stage(script)
        self.stage("r6_calibrate_and_fuse","--base","r6_band_50_25_10","--expert","r8_gap_trainbank",completed="r8_gap_trainbank_wave25")
        self.stage("infer_gap_exact_r9",completed="r9_gap_exact")
        for script in ["probe_bank_r9","cancel_bank_r9","infer_bank_r9"]:
            self.stage(script)
        self.stage("r6_calibrate_and_fuse","--base","r8_gap_trainbank_wave25","--expert","r9_gap_trainbank_tf85",completed="r9_gap_trainbank_tf85_wave25")
        self.stage("probe_bank_r9","--coverage","--output-name","probe_coverage.json")
        self.stage("cancel_bank_r9","--coverage")
        self.stage("strong_input_r9")
        self.stage("infer_bank_r9","--strong",completed="r9strong_gap_trainbank_tf85")
        self.stage("consensus_input_r9")
        self.stage("infer_bank_r9","--consensus",completed="r9consensus_gap_trainbank_tf85")
        self.decouple("r9_gap_trainbank_tf85_wave25","r9consensus_gap_trainbank_tf85","r9_consensus_decoupled",.25,1.)
        self.stage("robust_common_input_r11",completed="r11_robust_common_input_u1")
        b="r9_consensus_decoupled_a25_p100"
        self.grid(None,"r11_student_direct",b,student=True,bf16=True)
        self.grid("r9consensus_trainbank_input","r11_student_consensus",b,
                  eligible=True,student=True,bf16=True,fallback='r11_student_direct')
        self.grid("r11_robust_common_input_u1","r11_common_u1_public",b,eligible=True,bf16=True)
        self.decouple(b,"r11_student_consensus","r11_learned_decoupled",.1,1.)
        self.decouple(b,"r11_common_u1_public","r11_common_u1_public_blend",.1,1.)
        self.stage("combine_routes_r11","--matched","r11_common_u1_public_blend_a10_p100",
                   "--unmatched","r11_learned_decoupled_a10_p100","--tag","r11_joint_r11",completed="r11_joint_r11")
        return self.job/"runs/r11_joint_r11"

    def exclude_same_recording_references(self):
        manifest=self.job/"input_manifest.json"
        if not manifest.exists():return
        groups={c["name"]:r["path"] for r in json.loads(manifest.read_text(encoding="utf-8")) for c in r["chunks"]}
        path=self.job/"noisy_only_cache/r2_noise_recurrence_matrix.npz"
        with np.load(path) as data:
            names=data["names"].copy();scores=data["scores"].copy();lags=data["lags"].copy()
        for i,n in enumerate(names):
            for j,m in enumerate(names):
                if i!=j and groups.get(str(n))==groups.get(str(m)):scores[i,j]=0
        np.savez_compressed(path,names=names,scores=scores,lags=lags)

    def shared_baseline(self, base, eligible):
        if not eligible:
            self.render("pcs_25_r2_shared35_balanced_pre",[base],lambda n:self.read(base,n))
            return
        source=self.job/"runs/r2_shared35_noise_input"
        subset=self.job/"runs/r2_shared35_subset/noisy";subset.mkdir(parents=True,exist_ok=True)
        for n in sorted(eligible):shutil.copy2(source/n,subset/n)
        (subset/"inference_complete.json").write_text(json.dumps({
            "complete":True,"provided_clean_used_in_inference":False,"input_files":sorted(eligible)}))
        complete_names=self.names
        try:
            self.names=sorted(eligible)
            partial=self.baseline(subset,"shared")
            self.stage("infer_cleanmel","--noisy",subset,"--device",self.device,"--derived",
                       "--output-name","r2_shared35_cm_partial",completed="r2_shared35_cm_partial")
        finally:self.names=complete_names
        self.render("r2_shared35_base",[partial,"pcs_25_dpdf_mix10"],
                    lambda n:self.read(partial if n in eligible else "pcs_25_dpdf_mix10",n))
        self.render("r2_shared35_cm",["r2_shared35_cm_partial","cleanmel_L_map"],
                    lambda n:self.read("r2_shared35_cm_partial" if n in eligible else "cleanmel_L_map",n))
        from importlib.util import spec_from_file_location, module_from_spec
        spec=spec_from_file_location("phase_runtime",self.job/"r2_tta_pipeline.py");m=module_from_spec(spec);spec.loader.exec_module(m)
        if not (self.job/"runs/r2_shared35_balanced_pre/inference_complete.json").exists():
            m.render_phase("r2_shared35_base","r2_shared35_balanced_pre","r2_shared35_cm")
        target=self.contrast("r2_shared35_balanced_pre",.25)
        for n in self.names:
            if n not in eligible: shutil.copy2(self.job/"runs"/base/n,self.job/"runs"/target/n)

    def loco_context(self):
        # Context construction is shared with MP; only 500 ms on each side.
        self.stage("r3_neighbor_context","--noisy",self.noisy,"--context-ms",500,completed="r3_mp_neighbor")
        self.stage("infer_loco_r4","--noisy",self.job/"runs/r3_neighbor_input","--device",self.device,
                   "--derived","--output-name","r4_loco_ctx500_uncropped",completed="r4_loco_ctx500_uncropped")
        def crop(n):
            y,sr=sf.read(self.job/"runs/r4_loco_ctx500_uncropped"/n,dtype="float32")
            return y[8000:56000]
        self.render("r4_loco_ctx500",["r4_loco_ctx500_uncropped"],crop)

    def grid(self, source, tag, base, eligible=False, student=False, bf16=False,fallback=None):
        # Separate process avoids the MP-SENet/GAP 'models' namespace collision.
        self.stage("grid_runtime","--source",source or "noisy","--tag",tag,"--base",base,
                   *( ["--eligible"] if eligible else []), *(["--student"] if student else []),
                   '--batch-size',4 if eligible and not student else 1,
                   *(["--bf16"] if bf16 else []),*(['--fallback',fallback] if fallback else []),completed=tag)


def restore(y,b):
    y*=np.sqrt((np.mean(b.astype(np.float64)**2)+1e-20)/(np.mean(y.astype(np.float64)**2)+1e-20))
    y*=min(1.,.999/max(float(abs(y).max()),1e-12))
    return y
