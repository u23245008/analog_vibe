"""Post-scoring paired summaries. Never used to route or modify audio."""
from __future__ import annotations
import csv,json,math,re,statistics
from pathlib import Path

NOISE_COLUMNS=("noise_category","noise_type","noise_source","noise_dataset","noise_name","noise_id")

def compare_records(records,baseline,groups):
    if baseline not in records:raise ValueError("Missing comparison baseline.")
    indexed={}
    for tag,rows in records.items():
        table={}
        for row in rows:
            name=row["file"]
            if name in table:raise ValueError("Duplicate score row.")
            values=(float(row["pesq_wb"]),float(row["snr_db"]))
            if not all(math.isfinite(v) for v in values):raise ValueError("Non-finite score.")
            table[name]=values
        indexed[tag]=table
    names=set(indexed[baseline])
    if not names or any(set(table)!=names for table in indexed.values()):
        raise ValueError("Paired comparison needs identical file sets.")
    results=[]
    for group,members in groups.items():
        members=set(members)
        if not members or not members<=names:raise ValueError("Invalid comparison group.")
        ordered=sorted(members)
        for tag,table in indexed.items():
            dp=[table[n][0]-indexed[baseline][n][0] for n in ordered]
            ds=[table[n][1]-indexed[baseline][n][1] for n in ordered]
            results.append({"group":group,"stage":tag,"files":len(ordered),
               "mean_pesq_wb":statistics.mean(table[n][0] for n in ordered),
               "mean_snr_db":statistics.mean(table[n][1] for n in ordered),
               "mean_pesq_delta_vs_full":statistics.mean(dp),
               "mean_snr_delta_vs_full_db":statistics.mean(ds),
               "pesq_improved_files":sum(v>1e-8 for v in dp),
               "pesq_worsened_files":sum(v< -1e-8 for v in dp)})
    return results

def analyze(work):
    work=Path(work);root=work/"checkpoint_scores"
    comparison=json.loads((root/"stage_comparison.json").read_text())
    if not comparison.get("all_outputs_frozen_before_clean"):
        raise RuntimeError("Missing pre-scoring freeze.")
    tags=[r["stage"] for r in comparison["results"]]
    baseline="r99_native_ceiling150"
    records={tag:json.loads((root/tag/"per_file_scores.json").read_text()) for tag in tags}
    names={r["file"] for r in records[baseline]}
    with (work/"dataset/validation/samples.csv").open(encoding="utf-8-sig",newline="") as f:
        reader=csv.DictReader(f);columns=list(reader.fieldnames or []);metadata=list(reader)
    metadata={Path(r["noisy_path"].replace("\\","/")).name:r for r in metadata}
    if set(metadata)!=names:raise ValueError("Metadata and scoring filenames differ.")
    groups={"all":names}
    available=[key for key in NOISE_COLUMNS if key in columns]
    for name,row in metadata.items():
        for key in available:
            value=str(row.get(key,"")).strip()
            if value:groups.setdefault(key+"="+value,set()).add(name)
        speaker=re.match(r"(speaker[0-9]+)_",name)
        if speaker:groups.setdefault("speaker="+speaker[1],set()).add(name)
    results=compare_records(records,baseline,groups)
    report={"files":len(names),"baseline":baseline,"metadata_columns":columns,
       "noise_columns_available":available,"same_weight_per_file":True,
       "audio_modified":False,"per_file_score_based_routing":False,
       "scope":"Exploratory Validation analysis; not an unseen hidden-test measurement.",
       "results":results}
    (root/"condition_comparison.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
    with (root/"condition_comparison.csv").open("w",newline="",encoding="utf-8-sig") as f:
        writer=csv.DictWriter(f,fieldnames=list(results[0]));writer.writeheader();writer.writerows(results)
    print(json.dumps({"files":len(names),"noise_columns":available,"groups":len(groups)},ensure_ascii=False))
    for row in results:
        if row["group"]=="all":print(json.dumps(row),flush=True)
    return report
