"""Cloud-only infrastructure tests; no pretrained weights or course audio."""
import ast,contextlib,csv,importlib.util,io,json,os,subprocess,sys,tempfile,unittest,zipfile
from pathlib import Path
from unittest.mock import patch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from bootstrap import checked_member,hosted_root
from drive_data import DriveDataset,paired_rows,folder_id
from experiment import assert_outputs,run_command
from stage_audit import freeze_stages,stage_state
from condition_analysis import compare_records
import resume_backup
from resume_backup import allowed_path,pack_delta,unpack_verified,DriveCheckpoint,validate_manifest

NAMES=json.loads((HERE/"validation_names.json").read_text())["files"]
def metadata():
    f=io.StringIO();writer=csv.DictWriter(f,fieldnames=["segment_id","noisy_path","clean_path"])
    writer.writeheader()
    for name in NAMES:
        writer.writerow({"segment_id":name.removesuffix("_noisy.wav"),"noisy_path":"validation/noisy/"+name,
                         "clean_path":"validation/clean/"+name.replace("_noisy.wav","_clean.wav")})
    return f.getvalue()

class Structure(unittest.TestCase):
    def test_all_python_and_notebook_cells_parse(self):
        for path in HERE.rglob("*.py"):ast.parse(path.read_text(),filename=str(path))
        book=json.loads((HERE/"validation_38005.ipynb").read_text())
        self.assertEqual(book["nbformat"],4)
        for cell in book["cells"]:
            if cell["cell_type"]=="code":
                ast.parse("".join(cell["source"]))
                self.assertEqual(cell["outputs"],[])
                self.assertIsNone(cell["execution_count"])

    def test_pc_path_and_archive_traversal_rejected(self):
        with self.assertRaises(RuntimeError):hosted_root(Path("/tmp/not_colab"))
        for name in ["../outside.wav","a/../../outside.wav","C:/outside.wav","a\\outside.wav"]:
            with self.assertRaises(ValueError):checked_member(name)

    def test_paired_metadata_count_and_identity(self):
        self.assertEqual(len(paired_rows(metadata(),NAMES)),164)
        with self.assertRaises(ValueError):paired_rows(metadata(),NAMES[:-1]+["unexpected.wav"])
        with self.assertRaises(ValueError):paired_rows(metadata().replace("validation/clean/","validation/noisy/"),NAMES)
        self.assertEqual(folder_id("https://drive.google.com/drive/u/0/folders/abcdefghijklmnop"),"abcdefghijklmnop")

    def test_clean_download_deferred_until_output_freeze(self):
        class Fake(DriveDataset):
            def scan(self):
                mapping={"validation/samples.csv":{"name":"samples.csv","text":metadata()}}
                for row in paired_rows(metadata(),NAMES):
                    for kind in ["noisy","clean"]:mapping[row[kind+"_path"]]={"name":row[kind+"_path"]}
                return mapping
            def download(self,item,destination,max_bytes=0):
                self.downloaded.append(item["name"])
                destination.parent.mkdir(parents=True,exist_ok=True)
                destination.write_text(item.get("text","synthetic-placeholder"))
        with tempfile.TemporaryDirectory() as tmp:
            data=Fake(None,"abcdefghijklmnop",Path(tmp)/"dataset",NAMES);data.downloaded=[]
            data.prepare_noisy()
            self.assertFalse(any("/clean/" in name for name in data.downloaded))
            ledger=Path(tmp)/"frozen.json"
            with self.assertRaises(RuntimeError):data.prepare_clean_for_scoring(ledger)
            ledger.write_text(json.dumps({"all_outputs_complete":True}))
            data.prepare_clean_for_scoring(ledger)
            self.assertEqual(sum("/clean/" in n for n in data.downloaded),164)

    def test_cannot_freeze_missing_or_extra_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)
            with self.assertRaises(RuntimeError):assert_outputs(output,NAMES)
            (output/"inference_complete.json").write_text(json.dumps({"complete":True,
                 "provided_clean_used_in_inference":False,"input_files":NAMES}))
            with self.assertRaises(RuntimeError):assert_outputs(output,NAMES)

class PairedAnalysis(unittest.TestCase):
    def test_paired_condition_means_and_missing_rows(self):
        records={"full":[{"file":"a.wav","pesq_wb":3.0,"snr_db":12.0},
                         {"file":"b.wav","pesq_wb":4.0,"snr_db":18.0}],
                 "early":[{"file":"b.wav","pesq_wb":3.5,"snr_db":16.0},
                          {"file":"a.wav","pesq_wb":3.2,"snr_db":13.0}]}
        results=compare_records(records,"full",{"all":{"a.wav","b.wav"}})
        early=next(r for r in results if r["stage"]=="early")
        self.assertAlmostEqual(early["mean_pesq_delta_vs_full"],-.15)
        self.assertEqual(early["pesq_improved_files"],1)
        self.assertEqual(early["pesq_worsened_files"],1)
        records["early"].pop()
        with self.assertRaises(ValueError):compare_records(records,"full",{"all":{"a.wav","b.wav"}})

class CheckpointFreeze(unittest.TestCase):
    def test_freeze_requires_complete_checkpoints_and_absent_clean(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);folder=root/"job/runs/example";folder.mkdir(parents=True)
            with self.assertRaises(RuntimeError):freeze_stages(root,["one.wav"],("example",))
            (folder/"inference_complete.json").write_text('{"complete":true}')
            (folder/"one.wav").write_bytes(b"synthetic-checkpoint")
            result=freeze_stages(root,["one.wav"],("example",))
            self.assertTrue(result["frozen_before_clean_available"])
            self.assertEqual(result["stages"]["example"],stage_state(folder,["one.wav"]))
            (root/"dataset/validation/clean").mkdir(parents=True)
            with self.assertRaises(RuntimeError):freeze_stages(root,["one.wav"],("example",))

class ReferencePolicy(unittest.TestCase):
    def test_inference_guard_blocks_clean_and_pesq(self):
        env=os.environ.copy();env["PYTHONPATH"]=str(HERE/"guard")
        for code in ["from pathlib import Path;Path('sentinel/clean/fake.wav').read_bytes()",
                     "import soundfile; soundfile.read('sentinel/clean/fake.wav')",
                     "import pesq"]:
            result=subprocess.run([sys.executable,"-c",code],env=env,capture_output=True,text=True)
            self.assertNotEqual(result.returncode,0)
            self.assertIn("PermissionError",result.stderr)

    def test_published_scorer_does_not_fit_gain_or_time(self):
        import numpy as np,soundfile as sf
        source=HERE.parents[1]/"challenge2/evaluate.py"
        spec=importlib.util.spec_from_file_location("release_evaluator",source)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        t=np.arange(48000,dtype=np.float64)/16000
        wave=(.1*np.sin(2*np.pi*173*t)+.06*np.sin(2*np.pi*347*t)).astype("float32")
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);dataset=root/"dataset";output=root/"output";output.mkdir()
            (dataset/"validation/noisy").mkdir(parents=True);(dataset/"validation/clean").mkdir()
            rows=paired_rows(metadata(),NAMES)
            for row in rows:
                sf.write(dataset/row["noisy_path"],wave,16000,subtype="PCM_16")
                sf.write(dataset/row["clean_path"],wave,16000,subtype="PCM_16")
                sf.write(output/Path(row["noisy_path"]).name,.8*wave,16000,subtype="PCM_16")
            (dataset/"validation/samples.csv").write_text(metadata())
            args=["evaluate.py","--dataset",str(dataset),"--output",str(output)]
            with patch.object(sys,"argv",args),self.assertRaises(RuntimeError):module.main()
            (output/"inference_complete.json").write_text(json.dumps({"complete":True,
                "provided_clean_used_in_inference":False,"input_files":NAMES}))
            def fake_pesq(sr,reference,estimate,mode):
                self.assertEqual(sr,16000);self.assertEqual(mode,"wb")
                self.assertEqual(reference.shape,(48000,));return 3.25
            with patch.object(sys,"argv",args),patch.object(module,"pesq",side_effect=fake_pesq) as metric,contextlib.redirect_stdout(io.StringIO()):
                module.main()
                self.assertEqual(metric.call_count,164)
            result=json.loads((output/"evaluation.json").read_text())
            a,_=sf.read(dataset/rows[0]["clean_path"],dtype="float64")
            b,_=sf.read(output/NAMES[0],dtype="float64")
            expected=10*np.log10((np.dot(a,a)+1e-20)/(np.dot(a-b,a-b)+1e-20))
            self.assertAlmostEqual(result["mean_snr_db"],expected,places=8)
            self.assertFalse(result["reference_gain_or_time_fitted"])

    def test_native_pesq_wb_binding_with_synthetic_signal(self):
        import numpy as np
        from pesq import pesq
        t=np.arange(48000)/16000
        signal=sum(np.sin(2*np.pi*(133*k)*t)/(k+1) for k in range(1,7))
        envelope=.35+.65*np.sin(2*np.pi*2.2*t)**2
        signal=(.2*signal*envelope).astype("float32")
        value=float(pesq(16000,signal,signal,"wb"))
        self.assertTrue(np.isfinite(value));self.assertGreater(value,4.0)


class ResumeBackup(unittest.TestCase):
    def fixture(self,root):
        work=root/"20261204T000000Z_abcdef";(work/"job/runs/example").mkdir(parents=True)
        for rel,value in [
            ("frozen_configuration.json",{"source_commit":resume_backup.BASE_SHA}),
            ("job/input_manifest.json",[]),("job/runner_configuration.json",{}),
            ("job/source_audit.json",{}),("job/runs/example/inference_complete.json",{"complete":True})]:
            (work/rel).write_text(json.dumps(value))
        (work/"job/runs/example/one.wav").write_bytes(b"synthetic-output")
        return work

    def test_delta_round_trip_and_unchanged_files_reuse_archive(self):
        class MemoryCheckpoint(DriveCheckpoint):
            blobs={}
            def upload(self,path,name,file_id=None):
                identity=file_id or "file_"+str(len(self.blobs))
                self.blobs[identity]=Path(path).read_bytes()
                return identity
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);work=self.fixture(root/"runs")
            cp=MemoryCheckpoint(None,work,{"id":"private"})
            with patch.object(resume_backup,"FIXED_WORK_ROOT",work.parent):
                first=cp.capture(contextlib.nullcontext)
                self.assertTrue(first["entries"])
                count=len(cp.blobs)
                second=cp.capture(contextlib.nullcontext)
                self.assertEqual(first["entries"],second["entries"])
                self.assertEqual(len(cp.blobs),count)
                (work/"job/runs/example/one.wav").write_bytes(b"changed-output")
                (work/"job/runs/example/inference_complete.json").unlink()
                third=cp.capture(contextlib.nullcontext)
                self.assertNotIn("job/runs/example/inference_complete.json",third["entries"])
                restored=root/"restored"
                groups={}
                for name,row in third["entries"].items():groups.setdefault(row["archive_id"],{})[name]=row
                for identity,entries in groups.items():
                    unpack_verified(io.BytesIO(cp.blobs[identity]),entries,restored)
                self.assertEqual((restored/"job/runs/example/one.wav").read_bytes(),b"changed-output")
                self.assertFalse((restored/"job/runs/example/inference_complete.json").exists())
                altered=json.loads(json.dumps(third));altered["entries"]["../outside"]={"bytes":0,"sha256":"0"*64,"archive_id":"a"}
                with self.assertRaises(ValueError):validate_manifest(altered)

    def test_clean_bank_weights_and_traversal_never_selected(self):
        for path in ["job/runs/test/speaker_clean.wav","job/runs/clean/a.wav",
                     "../outside","C:/x","job/external/weights.pt",
                     "job/noisy_only_cache/train_noise_bank_r9/data.wav"]:
            with self.assertRaises(ValueError):allowed_path(path)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);work=self.fixture(root)
            (work/"job/runs/example/partial.json").write_text("{")
            current,entries,chunks=pack_delta(work,{},root)
            self.assertNotIn("job/runs/example/partial.json",current)
            archive,names=chunks[0]
            name=names[0];bad={name:{"sha256":"0"*64,"bytes":current[name]["bytes"]}}
            with self.assertRaises(ValueError):unpack_verified(archive,bad,root/"restore")

    @unittest.skipUnless(sys.platform=="linux","Hosted Linux process groups")
    def test_quiet_child_is_backed_up_and_failure_stops_process(self):
        class Counter:
            calls=0
            def capture(self,paused):
                with paused():self.calls+=1
        with tempfile.TemporaryDirectory() as tmp:
            work=self.fixture(Path(tmp));counter=Counter();counter.work=work
            run_command([sys.executable,"-c","import time;time.sleep(.15)"],work,os.environ.copy(),
                        work/"runner.log",checkpoint=counter,interval=.05)
            self.assertGreaterEqual(counter.calls,1)
            class Failure(Counter):
                def capture(self,paused):
                    with paused():raise RuntimeError("synthetic network failure")
            broken=Failure();broken.work=work
            with self.assertRaisesRegex(RuntimeError,"Cloud backup failed"):
                run_command([sys.executable,"-c","import time;print('started',flush=True);time.sleep(30)"],
                            work,os.environ.copy(),work/"failed.log",checkpoint=broken,interval=.01)

if __name__=="__main__":unittest.main(verbosity=2)
