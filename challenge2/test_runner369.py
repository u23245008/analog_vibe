"""Input-contract checks; numerical quality is tested separately on all 164 pairs."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import soundfile as sf
from denoise_369 import prepare_input
from runner369.port import prepare_scripts
from runner369.pipeline import Pipeline


class InputContract(unittest.TestCase):
    def test_rate_length_channels_and_duplicate_names(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);source=root/"source";job=root/"job";job.mkdir()
            for sub,rate,frames in [("a",44100,172021),("b",8000,799)]:
                p=source/sub/"任意.wav";p.parent.mkdir(parents=True)
                t=np.arange(frames)/rate
                sf.write(p,np.stack([.2*np.sin(1000*t),.1*np.sin(1100*t)],axis=1),rate)
            rows=prepare_input(source,job)
            self.assertEqual([r["frames"] for r in rows],[172021,799])
            self.assertEqual([r["channels"] for r in rows],[2,2])
            chunks=[c["name"] for r in rows for c in r["chunks"]]
            self.assertEqual(len(chunks),len(set(chunks)))
            for p in (job/"dataset/validation/noisy").glob("*.wav"):
                i=sf.info(p);self.assertEqual((i.samplerate,i.channels,i.frames),(16000,1,48000))

    def test_original_validation_shape_is_sample_exact(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);source=root/"source";source.mkdir();job=root/"job";job.mkdir()
            name="speaker007_utt01_seg0001_noisy.wav"
            x=np.random.default_rng(0).integers(-10000,10000,48000,dtype=np.int16)
            sf.write(source/name,x,16000,subtype="PCM_16")
            rows=prepare_input(source,job)
            self.assertEqual(rows[0]["chunks"][0]["name"],name)
            np.testing.assert_array_equal(sf.read(job/"dataset/validation/noisy"/name,dtype="int16")[0],x)

    def test_silence_excluded_from_model_normalization(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);job=root/"job";job.mkdir();source=root/"silence.wav"
            sf.write(source,np.zeros(1),48000)
            rows=prepare_input(source,job)
            self.assertTrue(rows[0]["chunks"][0]["silent"])
            self.assertFalse(list((job/"dataset/validation/noisy").glob("*.wav")))

    def test_arbitrary_batch_size_and_filename_context_port(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder);prepare_scripts(p,3,"cpu")
            compile((p/"r3_neighbor_context.py").read_text(),"context","exec")
            audit=json.loads((p/"source_audit.json").read_text())
            self.assertEqual(audit["runtime_count"],3)
            self.assertFalse(audit["historical_validation_routing_loaded"])

    def test_uppercase_extension_and_generated_name_collision(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);source=root/"source";source.mkdir();job=root/"job";job.mkdir()
            for name,length in [("new000001_seg00000_noisy.wav",48000),("z.WAV",3000)]:
                sf.write(source/name,np.ones(length)*.01,16000)
            rows=prepare_input(source,job)
            names=[c["name"] for r in rows for c in r["chunks"]]
            self.assertEqual(len(names),len(set(names)))
            self.assertTrue(all(n.endswith(".wav") for n in names))

    def test_same_recording_chunks_are_not_noise_references(self):
        with tempfile.TemporaryDirectory() as folder:
            job=Path(folder);noisy=job/"dataset/validation/noisy";noisy.mkdir(parents=True)
            (job/"noisy_only_cache").mkdir()
            rows=[{"path":"recording-A.wav","chunks":[{"name":"a.wav"},{"name":"b.wav"}]},
                  {"path":"recording-B.wav","chunks":[{"name":"c.wav"}]}]
            (job/"input_manifest.json").write_text(json.dumps(rows))
            p=job/"noisy_only_cache/r2_noise_recurrence_matrix.npz"
            np.savez(p,names=np.array(["a.wav","b.wav","c.wav"]),scores=np.ones((3,3)),lags=np.zeros((3,3)))
            Pipeline(job,"cpu").exclude_same_recording_references()
            with np.load(p) as data:
                self.assertEqual(data["scores"][0,1],0)
                self.assertEqual(data["scores"][0,2],1)

    def test_sequential_ensemble_recipes_both_execute(self):
        with tempfile.TemporaryDirectory() as folder:
            job=Path(folder);noisy=job/"dataset/validation/noisy";noisy.mkdir(parents=True)
            sf.write(noisy/"sample.wav",np.ones(48000)*.05,16000)
            prepare_scripts(job,1,"cpu")
            for tag,level in [("parent_a",.1),("parent_b",.3)]:
                out=job/"runs"/tag;out.mkdir(parents=True)
                sf.write(out/"sample.wav",np.ones(48000)*level,16000)
                (out/"inference_complete.json").write_text(json.dumps({
                    "complete":True,"provided_clean_used_in_inference":False,"input_files":["sample.wav"]}))
            pipeline=Pipeline(job,"cpu")
            for tag,parent in [("first","parent_a"),("second","parent_b")]:
                pipeline.ensembles([dict(name=tag,parents=[parent],weights=[1.])])
            first=sf.read(job/"runs/first/sample.wav")[0]
            second=sf.read(job/"runs/second/sample.wav")[0]
            self.assertGreater(second.mean()-first.mean(),.19)


if __name__=="__main__":unittest.main()
