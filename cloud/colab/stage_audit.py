"""Freeze fixed pipeline checkpoints before Clean is available; score afterwards."""
from __future__ import annotations
import csv,json,os,subprocess
from pathlib import Path
from bootstrap import sha

# Fixed before observing any scores. Every candidate uses the same 164 inputs.
TAGS=(
 "pcs_25_dpdf_mix10",
 "pcs_25_new_cleanmel_L_map_basephase25",
 "r11_student_direct",
 "r11_joint_r11",
 "r59_conservative_75",
 "r72_joint_wave_q50_level50",
 "r73_view_delta_envelope50",
 "r97_cleanup_q250_refreshed_p100",
 "r99_native_ceiling150",
)

def stage_state(folder,names):
    marker=folder/"inference_complete.json"
    if not marker.is_file() or not json.loads(marker.read_text()).get("complete"):
        raise RuntimeError("Incomplete pipeline checkpoint: "+folder.name)
    paths={p.name:p for p in folder.glob("*.wav")}
    if set(paths)!=set(names):
        raise RuntimeError("Missing/extra checkpoint WAVs: "+folder.name)
    return {n:sha(paths[n]) for n in sorted(paths)}

def freeze_stages(work,names,tags=TAGS):
    work=Path(work)
    if (work/"dataset/validation/clean").exists():
        raise RuntimeError("Freeze all checkpoints before Clean is available.")
    result={"frozen_before_clean_available":True,"files":len(names),"tags":list(tags),
            "per_file_routing_from_scores":False,
            "stages":{tag:stage_state(work/"job/runs"/tag,names) for tag in tags}}
    (work/"frozen_stage_outputs.json").write_text(json.dumps(result,indent=2))
    return result

def score_stages(work,source,python):
    work,source=Path(work),Path(source)
    ledger=json.loads((work/"frozen_stage_outputs.json").read_text())
    if not ledger.get("frozen_before_clean_available"):
        raise RuntimeError("Missing pre-scoring checkpoint freeze.")
    if not (work/"dataset/validation/clean").is_dir():
        raise RuntimeError("Independent scoring references are not prepared.")
    env=os.environ.copy()
    for key in ("PYTHONPATH","ANALOG_GUARD_LOG","ANALOG_NOISY_ONLY_GUARD"):env.pop(key,None)
    summaries=[]
    root=work/"checkpoint_scores";root.mkdir(exist_ok=True)
    for tag in ledger["tags"]:
        hashes=ledger["stages"][tag];names=sorted(hashes)
        original=work/"job/runs"/tag
        if stage_state(original,names)!=hashes:raise RuntimeError("Checkpoint changed after freeze.")
        out=root/tag;out.mkdir(exist_ok=True)
        for name in names:
            target=out/name
            if target.exists():
                if sha(target)!=hashes[name]:raise RuntimeError("Scoring link mismatch.")
            else:os.link(original/name,target)
        (out/"inference_complete.json").write_text(json.dumps({
          "complete":True,"provided_clean_used_in_inference":False,"input_files":names,
          "fixed_pre_scoring_checkpoint":tag}))
        with (out/"scoring.log").open("w") as log:
            subprocess.run([python,str(source/"challenge2/evaluate.py"),"--dataset",str(work/"dataset"),
                            "--output",str(out)],cwd=source,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        score=json.loads((out/"evaluation.json").read_text())
        if score["files"]!=len(names) or score["excluded_files"]!=0:
            raise RuntimeError("Incomplete checkpoint scoring.")
        if stage_state(original,names)!=hashes:raise RuntimeError("Scoring modified checkpoint.")
        row={"stage":tag,"files":score["files"],"mean_pesq_wb":score["mean_pesq_wb"],
             "mean_snr_db":score["mean_snr_db"]}
        summaries.append(row);print(json.dumps(row),flush=True)
    with (root/"stage_comparison.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(summaries[0]));writer.writeheader();writer.writerows(summaries)
    (root/"stage_comparison.json").write_text(json.dumps({
      "source_commit":json.loads((work/"frozen_configuration.json").read_text())["source_commit"],
      "fixed_checkpoints":True,"all_outputs_frozen_before_clean":True,
      "per_file_score_based_routing":False,"results":summaries},indent=2))
    return summaries
