"""Avoid repeatedly penalising the same split-reference uncertainty.
For independent reference errors, quarter split-difference power estimates the
mean-estimate error variance; use one Wiener-style uncertainty term with a
conservative coherence guard. Independence remains an approximation, not proof.
"""
import sys
from common_blue_r17 import estimate,main,R
import numpy as np
def estimate_wiener(x,g,refs):
 r=estimate(x,g,refs,minimum_references=4,return_untrusted=True)
 if r is None:return None
 p=r['common_power'];u=r['uncertainty'];coherence=r['reference_coherence'];confidence=p/(p+u+1e-20)*np.sqrt(coherence)*r['effective_reference_gate'];confidence*=np.clip((coherence-.1)/.3,0,1);noise=r['raw_template']*confidence;noise*=np.minimum(1.,1.75*abs(r['X']-r['G'])/(abs(noise)+1e-15));trusted=float(np.sum(confidence*p)/(np.sum(p)+1e-20))
 if trusted<.18 or confidence.mean()<.025:return None
 r.update(noise=noise,confidence=confidence,trusted=trusted,mean_confidence=float(confidence.mean()));return r
estimate_wiener.description='Split-reference Wiener-style common-noise confidence, single uncertainty term and conservative square-root coherence guard; minimum four independent references; approximate independence assumption'
if __name__=='__main__':main(estimate_wiener,prefix='r22_wiener',root_name='research_r22',diagnostic_name='wiener_diagnostics.json',probe_path=R/'research_r18/expanded_probe.json',top_threshold=.6,reference_threshold=.35)
