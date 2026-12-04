"""Compare the unchanged R64 PostNet equations on CPU and FP32 CUDA, all 164 files."""
from __future__ import annotations
import ast,json,time,uuid,zipfile
from pathlib import Path
from bootstrap import BASE_SHA,sha
from experiment import assert_outputs,run_command,clean_free_environment,score_environment
from drive_data import save_result_files

class CudaPostNet(ast.NodeTransformer):
    def __init__(self,tag):self.tag=tag
    def visit_Assign(self,node):
        node=self.generic_visit(node)
        if any(isinstance(t,ast.Name) and t.id=="model" for t in node.targets):
            node.value=ast.Call(ast.Attribute(node.value,"to",ast.Load()),[ast.Constant("cuda")],[])
        return node
    def visit_Call(self,node):
        node=self.generic_visit(node)
        if ast.unparse(node.func)=="torch.from_numpy":
            return ast.Call(ast.Attribute(node,"to",ast.Load()),[ast.Constant("cuda")],[])
        if isinstance(node.func,ast.Attribute) and node.func.attr=="numpy":
            node.func.value=ast.Call(ast.Attribute(node.func.value,"cpu",ast.Load()),[],[])
        return node
    def visit_Constant(self,node):
        if node.value=="runs/r64_neural_fusion":return ast.copy_location(ast.Constant("runs/"+self.tag),node)
        if node.value=="r64_neural_fusion":return ast.copy_location(ast.Constant(self.tag),node)
        if node.value=="CPU FP32":return ast.copy_location(ast.Constant("CUDA FP32; TF32 disabled"),node)
        return node

def run(service,work,root):
    import numpy as np,soundfile as sf
    work,root=Path(work),Path(root);job=work/"job"
    boot=json.loads((root/"bootstrap.json").read_text())
    if boot["source_commit"]!=BASE_SHA:raise ValueError("Different baseline.")
    if not (work/"output/evaluation.json").is_file():raise RuntimeError("Complete full baseline first.")
    source=Path(boot["source"]);python=boot["python"];code=Path(__file__).resolve().parent
    names=json.loads((code/"validation_names.json").read_text())["files"]
    cpu=job/"runs/r64_neural_fusion";cpu_frozen=assert_outputs(cpu,names)
    cpu_meta=json.loads((cpu/"inference_complete.json").read_text())
    token=uuid.uuid4().hex[:8];tag="cloud_r64_cuda_"+token;gpu=job/"runs"/tag
    folder=work/("postnet_cuda_"+token);folder.mkdir()
    original=job/"neural_fusion_r64.py"
    tree=CudaPostNet(tag).visit(ast.parse(original.read_text()))
    ast.fix_missing_locations(tree)
    script=job/("cloud_postnet_cuda_"+token+".py")
    header="import torch\ntorch.backends.cuda.matmul.allow_tf32=False\ntorch.backends.cudnn.allow_tf32=False\n"
    script.write_text(header+ast.unparse(tree)+"\n")
    compile(script.read_text(),str(script),"exec")
    fixed={"source_commit":BASE_SHA,"original_generated_source_sha256":sha(original),
      "cuda_generated_source_sha256":sha(script),"checkpoint_sha256":cpu_meta["checkpoint_sha256"],
      "input_parents":cpu_meta["parents"],"precision":"FP32, TF32 disabled",
      "algorithm_equations_changed":False,"provided_clean_used_in_inference":False}
    (folder/"fixed_configuration.json").write_text(json.dumps(fixed,indent=2))
    guard=folder/"guard";start=time.perf_counter()
    run_command([python,"-u",str(script)],job,clean_free_environment(code/"guard",guard),folder/"inference.log")
    wall=time.perf_counter()-start
    gpu_frozen=assert_outputs(gpu,names)
    (folder/"frozen_outputs.json").write_text(json.dumps({"cpu":cpu_frozen,"cuda":gpu_frozen},indent=2))
    reports=[json.loads(p.read_text()) for p in guard.glob("*.json")]
    if not reports or any(r["denied"] for r in reports):raise RuntimeError("Inference guard failed.")
    gpu_meta=json.loads((gpu/"inference_complete.json").read_text())
    if gpu_meta["checkpoint_sha256"]!=cpu_meta["checkpoint_sha256"]:raise RuntimeError("Different weights.")
    rows=[]
    for name in sorted(names):
        a,sa=sf.read(cpu/name,dtype="int16");b,sb=sf.read(gpu/name,dtype="int16")
        if sa!=sb or a.shape!=b.shape or a.shape!=(48000,):raise RuntimeError("Format mismatch.")
        diff=a.astype("float64")-b.astype("float64")
        rows.append({"file":name,"max_difference_pcm16_lsb":float(abs(diff).max()),
          "rms_difference_pcm16_lsb":float(np.sqrt(np.mean(diff*diff))),
          "exactly_equal_samples_fraction":float(np.mean(diff==0))})
    scores={}
    for label,out in [("cpu",cpu),("cuda",gpu)]:
        run_command([python,str(source/"challenge2/evaluate.py"),"--dataset",str(work/"dataset"),
                     "--output",str(out)],source,score_environment(),folder/(label+"_scoring.log"))
        scores[label]=json.loads((out/"evaluation.json").read_text())
        if scores[label]["files"]!=164 or scores[label]["excluded_files"]!=0:raise RuntimeError("Incomplete scoring.")
        (folder/(label+"_evaluation.json")).write_bytes((out/"evaluation.json").read_bytes())
        (folder/(label+"_per_file_scores.json")).write_bytes((out/"per_file_scores.json").read_bytes())
    if assert_outputs(cpu,names)!=cpu_frozen or assert_outputs(gpu,names)!=gpu_frozen:
        raise RuntimeError("Scoring modified outputs.")
    dp=scores["cuda"]["mean_pesq_wb"]-scores["cpu"]["mean_pesq_wb"]
    ds=scores["cuda"]["mean_snr_db"]-scores["cpu"]["mean_snr_db"]
    max_lsb=max(r["max_difference_pcm16_lsb"] for r in rows)
    max_rms=max(r["rms_difference_pcm16_lsb"] for r in rows)
    equivalent=max_lsb<=2 and max_rms<=.5 and abs(dp)<=.0001 and abs(ds)<=.001
    report={**fixed,"files":164,"cpu":scores["cpu"],"cuda":scores["cuda"],
       "pesq_delta":dp,"snr_delta_db":ds,"max_difference_pcm16_lsb":max_lsb,
       "max_rms_difference_pcm16_lsb":max_rms,
       "cpu_processing_seconds":cpu_meta["seconds"],"cuda_processing_seconds":gpu_meta["seconds"],
       "cuda_wall_seconds_including_model_load":wall,
       "processing_speed_ratio":cpu_meta["seconds"]/gpu_meta["seconds"],
       "conservative_equivalence_checks_passed":equivalent,
       "full_pipeline_replaced":False,"provided_clean_used_for_scoring":True}
    (folder/"postnet_cuda_comparison.json").write_text(json.dumps(report,indent=2))
    (folder/"per_file_sample_differences.json").write_text(json.dumps(rows,indent=2))
    archive=folder/"postnet_cuda_results.zip"
    with zipfile.ZipFile(archive,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for file in folder.glob("*"):
            if file.is_file() and file.suffix in {".json",".log"}:z.write(file,file.name)
        z.write(script,"cuda_inference_source.py")
        for file in guard.glob("*.json"):z.write(file,"guard/"+file.name)
        for file in gpu.glob("*.wav"):z.write(file,"cuda_outputs/"+file.name)
    saved=json.loads((work/"drive_saved.json").read_text())
    upload=save_result_files(service,[folder/"postnet_cuda_comparison.json",
        folder/"per_file_sample_differences.json",archive],"postnet-cuda-check",folder=saved["folder"])
    (folder/"drive_saved.json").write_text(json.dumps(upload,indent=2))
    print(json.dumps(report,indent=2),flush=True)
    return report
