"""A fixed native-level R11 predictor on Noisy only; score after output freeze."""
from __future__ import annotations
import json,os,time,uuid,zipfile
from pathlib import Path
from bootstrap import BASE_SHA,sha
from experiment import assert_outputs,clean_free_environment,score_environment,run_command
from drive_data import save_result_files

def run(service,work,root):
    work,root=Path(work),Path(root)
    boot=json.loads((root/"bootstrap.json").read_text())
    if boot["source_commit"]!=BASE_SHA:raise ValueError("Different baseline source.")
    source=Path(boot["source"]);python=boot["python"]
    code=Path(__file__).resolve().parent
    # An independent comparison follows successful completion of the full run.
    full=json.loads((work/"output/evaluation.json").read_text())
    if full["files"]!=164 or full["excluded_files"]!=0:raise RuntimeError("Complete the full baseline first.")
    names=json.loads((code/"validation_names.json").read_text())["files"]
    job=work/"job";noisy=job/"dataset/validation/noisy"
    if (job/"dataset/validation/clean").exists():
        raise RuntimeError("Inference workspace must contain Noisy only.")
    if {p.name for p in noisy.glob("*.wav")}!=set(names):raise RuntimeError("Different Noisy input set.")
    suffix=uuid.uuid4().hex[:8];tag="cloud_r11_native_"+suffix;anchor="cloud_noisy_anchor_"+suffix
    out=job/"runs"/tag
    anchor_dir=job/"runs"/anchor;anchor_dir.mkdir(parents=True)
    for name in names:os.link(noisy/name,anchor_dir/name)
    (anchor_dir/"inference_complete.json").write_text(json.dumps({
       "complete":True,"provided_clean_used_in_inference":False,"input_files":names,
       "note":"Noisy anchor values are not used for native-level prediction; only format is checked."}))
    checkpoint=job/"noisy_adaptation_r11/checkpoints/ema_step0192.pt"
    manifest=json.loads((source/"challenge2/assets38005/manifest.json").read_text())
    expected=[r for r in manifest["files"] if "noisy_adaptation_r11" in r["path"]
              and r["path"].endswith("ema_step0192.pt")]
    if len(expected)!=1 or sha(checkpoint)!=expected[0]["sha256"]:
        raise RuntimeError("R11 weights do not match the pinned submission.")
    fixed={"source_commit":BASE_SHA,"checkpoint_sha256":sha(checkpoint),"files":len(names),
      "model":"GAP TFGridNet R11 ema_step0192.pt","source":"Noisy",
      "cloud_helper_sha256":sha(Path(__file__)),"environment":boot["versions"],
      "native_model_level":True,"reference_bank_used_for_prediction":False,
      "external_models_combined":False,"precision":"float32","device":"cuda",
      "per_file_reference_metric_routing":False,
      "noisy_sha256":{n:sha(noisy/n) for n in sorted(names)}}
    comparison=work/("single_r11_"+suffix);comparison.mkdir()
    (comparison/"fixed_configuration.json").write_text(json.dumps(fixed,indent=2))
    log=comparison/("guard_"+suffix);start=time.perf_counter()
    command=[python,str(job/"grid_runtime.py"),"--source","noisy","--tag",tag,
             "--base",anchor,"--student","--native"]
    run_command(command,job,clean_free_environment(code/"guard",log),comparison/"inference.log")
    seconds=time.perf_counter()-start
    frozen=assert_outputs(out,names)
    (comparison/"frozen_outputs.json").write_text(json.dumps(frozen,indent=2))
    reports=[json.loads(p.read_text()) for p in log.glob("*.json")]
    if not reports or any(r["denied"] for r in reports):raise RuntimeError("Noisy-only access guard failed.")
    if sha(checkpoint)!=fixed["checkpoint_sha256"]:raise RuntimeError("Checkpoint changed.")
    # No Clean waveform has been opened by this inference child. Only the scorer reads it.
    run_command([python,str(source/"challenge2/evaluate.py"),"--dataset",str(work/"dataset"),
                 "--output",str(out)],source,score_environment(),comparison/"scoring.log")
    if assert_outputs(out,names)!=frozen:raise RuntimeError("Scoring modified native outputs.")
    score=json.loads((out/"evaluation.json").read_text())
    if score["files"]!=164 or score["excluded_files"]!=0:raise RuntimeError("Incomplete native scoring.")
    summary={**{k:v for k,v in fixed.items() if k!="noisy_sha256"},
       "mean_pesq_wb":score["mean_pesq_wb"],"mean_snr_db":score["mean_snr_db"],
       "delta_pesq_vs_full":score["mean_pesq_wb"]-full["mean_pesq_wb"],
       "delta_snr_vs_full_db":score["mean_snr_db"]-full["mean_snr_db"],
       "inference_seconds_including_model_load":seconds,
       "provided_clean_used_in_inference":False,"provided_clean_used_for_scoring":True,
       "inference_forbidden_access_attempts":0,"inference_guard_processes":len(reports)}
    (comparison/"single_r11_comparison.json").write_text(json.dumps(summary,indent=2))
    archive=comparison/"single_r11_results.zip"
    with zipfile.ZipFile(archive,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for file in out.glob("*"):
            if file.is_file():z.write(file,"outputs/"+file.name)
        for file in comparison.glob("*.json"):z.write(file,file.name)
        for file in comparison.glob("*.log"):z.write(file,file.name)
        for file in log.glob("*.json"):z.write(file,"guard/"+file.name)
    saved=json.loads((work/"drive_saved.json").read_text())
    (comparison/"single_r11_evaluation.json").write_text(json.dumps(score,indent=2))
    (comparison/"single_r11_per_file_scores.json").write_bytes((out/"per_file_scores.json").read_bytes())
    uploaded=save_result_files(service,[comparison/"single_r11_comparison.json",
                   comparison/"single_r11_evaluation.json",comparison/"single_r11_per_file_scores.json",archive],
                   "single-r11-comparison",folder=saved["folder"])
    (comparison/"drive_saved.json").write_text(json.dumps(uploaded,indent=2))
    print(json.dumps(summary,indent=2),flush=True)
    return summary
