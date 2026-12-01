"""CLI contract checks independent of the provided Clean/reference files."""
from pathlib import Path
import subprocess,sys,tempfile,unittest
import numpy as np
import soundfile as sf
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]

class InputOutputContract(unittest.TestCase):
    def test_silence_preserves_names_rate_channels_and_samples(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);source=root/'input';source.mkdir()
            cases={'mono.wav':(16000,(48000,)),'STEREO.WAV':(22050,(4321,2))}
            for name,(sr,shape) in cases.items():sf.write(source/name,np.zeros(shape),sr)
            result=subprocess.run([sys.executable,str(ROOT/'main.py'),'--input',str(source),'--output',str(root/'output'),'--work-dir',str(root/'job'),'--device','cpu'],capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertEqual({p.name for p in (root/'output').glob('*') if p.suffix.lower()=='.wav'},set(cases))
            for name,(sr,shape) in cases.items():
                x,actual_sr=sf.read(root/'output'/name,always_2d=True)
                self.assertEqual(actual_sr,sr);self.assertEqual(x.shape,(shape[0],shape[1] if len(shape)>1 else 1));self.assertFalse(x.any())
            command=[sys.executable,str(ROOT/'main.py'),'--input',str(source),'--output',str(root/'output'),'--work-dir',str(root/'job'),'--device','cpu','--resume']
            resumed=subprocess.run(command,capture_output=True,text=True)
            self.assertEqual(resumed.returncode,0,resumed.stderr)
            sf.write(source/'mono.wav',np.zeros(100),16000)
            changed=subprocess.run(command,capture_output=True,text=True)
            self.assertNotEqual(changed.returncode,0);self.assertIn('Input changed',changed.stderr)

    def test_output_cannot_overwrite_input(self):
        with tempfile.TemporaryDirectory() as folder:
            source=Path(folder);sf.write(source/'one.wav',np.zeros(100),16000)
            result=subprocess.run([sys.executable,str(ROOT/'main.py'),'--input',str(source),'--output',str(source)],capture_output=True,text=True)
            self.assertNotEqual(result.returncode,0);self.assertIn('outside the input',result.stderr)

    def test_nested_inputs_are_saved_directly_under_output(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);source=root/'input';(source/'nested').mkdir(parents=True)
            sf.write(source/'nested'/'one.wav',np.zeros(100),16000)
            result=subprocess.run([sys.executable,str(ROOT/'main.py'),'--input',str(source),'--output',str(root/'output'),'--work-dir',str(root/'job'),'--device','cpu'],capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertTrue((root/'output'/'one.wav').is_file())
            self.assertFalse((root/'output'/'nested').exists())

    def test_duplicate_basenames_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);source=root/'input';(source/'nested').mkdir(parents=True)
            for path in [source/'one.wav',source/'nested'/'ONE.WAV']:sf.write(path,np.zeros(100),16000)
            result=subprocess.run([sys.executable,str(ROOT/'main.py'),'--input',str(source),'--output',str(root/'output')],capture_output=True,text=True)
            self.assertNotEqual(result.returncode,0);self.assertIn('Duplicate WAV basenames',result.stderr)

    def test_precision_falls_back_to_fp32_on_older_cuda(self):
        from challenge2.runner38005.precision import supports_bf16
        self.assertTrue(supports_bf16('xpu'));self.assertFalse(supports_bf16('cpu'))
        for supported in [False,True]:
            with patch('torch.cuda.is_bf16_supported',return_value=supported) as check:
                self.assertEqual(supports_bf16('cuda'),supported)
                check.assert_called_once_with(including_emulation=False)

if __name__=='__main__':unittest.main()
