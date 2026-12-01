"""Fixed r99 recipe on current Noisy inputs; no stored Validation estimates."""
import json,shutil
import numpy as np
import soundfile as sf
from scipy.signal import stft,istft
from .base_pipeline import Pipeline as Base

class Pipeline(Base):
    def fusion(self,base,expert,tag,alpha,beta):
        name=f'{tag}_a{round(alpha*100)}_p{round(beta*100)}'
        self.stage('fusion_r17','--base',base,'--expert',expert,'--tag',tag,
                   '--magnitudes',alpha,'--phases',beta,completed=name)
        return name

    def blue(self,front,base,tag):
        batch=2 if tag in {'r20_instrumental_public115','r29_sparse_public115'} else 4
        self.stage('infer_blue_r17','--front',front,'--base',base,'--tag',tag,
                   '--batch-size',batch,completed=tag)

    def masked(self,base,original,new,tag,mode,strength):
        mask=tag+'_original_masked'
        eligible=set(json.loads((self.job/'runs'/new/'inference_complete.json').read_text())['eligible_files'])
        self.render(mask,[original,base,new],lambda n:self.read(original if n in eligible else base,n))
        return self.delta(base,mask,new,tag,mode,strength)

    def phase(self,base,expert,tag,fft=768):
        def transform(n):
            b=self.read(base,n,'float64');e=self.read(expert,n,'float64')
            if np.array_equal(b,e):return b
            B,E=[stft(w,nperseg=fft,noverlap=fft-fft//4)[2] for w in [b,e]]
            y=istft(abs(B)*np.exp(1j*np.angle(E)),nperseg=fft,noverlap=fft-fft//4)[1][:48000]
            y*=np.sqrt((np.mean(b*b)+1e-20)/(np.mean(y*y)+1e-20));return y*min(1.,.999/max(float(abs(y).max()),1e-12))
        self.render(tag,[base,expert],transform)

    def run(self):
        super().run()
        self.stage('expand_reference_search_r18')
        self.stage('common_expand_r18',completed='r18_expand_front115')
        base='r11_joint_r11'
        self.blue('r18_expand_front115',base,'r18_expand_public115')
        self.fusion(base,'r18_expand_public115','r18_expand_public115_fusion',.5,.5)
        self.stage('residual_coherence_r21',completed='r21_residual_b4_s150')
        self.stage('common_instrumental_r20',completed='r20_instrumental_front115')
        self.blue('r20_instrumental_front115',base,'r20_instrumental_public115')
        self.fusion(base,'r20_instrumental_public115','r20_instrumental_public115_fusion',.5,.5)
        complement=self.fusion('r21_residual_b4_s150','r20_instrumental_public115_fusion_a50_p50','r26_complement',.25,1.)
        self.stage('rate_ensemble_r27',completed='r27_gap_rate110')
        rate=self.delta(complement,'r9_gap_exact','r27_gap_rate110','r27_rate_delta','envelope',.5)
        self.stage('sparse_reference_r29',completed='r29_sparse_front115')
        self.blue('r29_sparse_front115',complement,'r29_sparse_public115')
        sparse=self.masked(complement,'r9_gap_exact','r29_sparse_public115','r30_sparse_delta','envelope',.5)
        joint=self.delta(rate,complement,sparse,'r33_joint_delta','wave',1.)
        self.stage('resolution_front_r38',completed='r38_resolution_front115')
        self.blue('r38_resolution_front115',joint,'r38_resolution_public115')
        resolution=self.fusion(joint,'r38_resolution_public115','r38_resolution_fusion',.1,.5)
        self.stage('conditioned_loco_r40',completed='r40_conditioned_loco')
        loco=self.masked(resolution,'r4_loco_dns','r40_conditioned_loco','r40_loco_delta','envelope',.5)
        self.stage('conditioned_variation_r49','--mode','agc',completed='r49_agc')
        self.delta(resolution,'r49_original','r49_agc','r49_agc_delta','wave',.25)
        self.stage('conditioned_variation_r49','--mode','polarity',completed='r49_polarity')
        self.delta(loco,'r49_original','r49_polarity','r56_polarity_delta','envelope',.25)
        self.stage('consensus_protection_r52',completed='r52_consensus_f50')
        self.stage('tonal_residual_guard_r55',completed='r55_tonal_f50')
        self.stage('joint_refinement_r58',completed='r58_joint_wave_a50_p100')
        self.stage('conservative_mix_r59',completed='r59_conservative_75')
        self.stage('neural_fusion_r64',completed='r64_neural_fusion')
        b='r59_conservative_75'
        self.delta(b,b,'r64_neural_fusion','r64_neural_delta','wave',.25)
        self.stage('context_variation_r61',completed='r61_context4096')
        self.delta(b,'r49_original','r61_context4096','r61_context_delta','envelope',.25)
        self.stage('sample_rate_view_r62',completed='r62_model_rate24k')
        self.delta(b,'r49_original','r62_model_rate24k','r62_model_rate_delta','envelope',.5)
        self.stage('infer_bandnet_r65',completed='r65_bandnet')
        self.delta(b,b,'r65_bandnet','r65_bandnet_delta','wave',.25)
        self.stage('grid_runtime','--source','noisy','--tag','r11_student_native',
                   '--base','r9_consensus_decoupled_a25_p100','--student','--bf16','--native',completed='r11_student_native')
        self.stage('joint_views_r72',completed='r72_joint_wave_q50_level50')
        self.stage('infer_grid_r4','--noisy',self.noisy,'--device',self.device,completed='r4_grid_urgent')
        self.stage('conditioned_grid_r73',completed='r73_conditioned_grid')
        preferred=self.delta('r72_joint_wave_q50_level50','r4_grid_urgent','r73_conditioned_grid','r73_view_delta','envelope',.5)
        self.stage('reference_debias_r82',completed='r82_diverse_front100')
        self.blue('r82_diverse_front100',preferred,'r82_diverse_public')
        self.stage('reference_refresh_r94',completed='r94_ggvoice_front100')
        self.blue('r94_ggvoice_front100',preferred,'r94_ggvoice_public')
        self.phase(preferred,'r82_diverse_public','r92_diverse_phase_n768')
        self.stage('cascade_dpdf_r95',completed='r95_dpdf_wave25')
        self.stage('cleanup_quality_joint_r96',completed='r96_r95_dpdf_wave25_q250_level50')
        self.stage('phase_cleanup_joint_r97',completed='r97_cleanup_q250_refreshed_p100')
        self.stage('native_level_refine_r99',completed='r99_native_ceiling150')
        return self.job/'runs/r99_native_ceiling150'
