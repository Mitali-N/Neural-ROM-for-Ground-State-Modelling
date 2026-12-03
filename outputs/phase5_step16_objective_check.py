"""Step 16: validation-only finite-difference and variational audits."""
import csv
from pathlib import Path
import numpy as np
from h4_neural import StateNetwork
from h4_latent_energy import energy_gradient
from h4_latent_initialization import latent_start
from h4_model_metrics import score_state

HERE = Path(__file__).parent

def main():
    with np.load(HERE / "Phase_2_Step_9_Training_View.npz") as d:
        tq=d["aspect_ratio_q"]; ts=d["aligned_fci_ground_coefficients"].reshape(len(tq),-1)
    with np.load(HERE / "Phase_2_Step_9_Validation_View.npz") as d:
        q=d["aspect_ratio_q"]; hs=d["total_hamiltonian_hartree"]
        refs=d["aligned_fci_ground_coefficients"].reshape(len(q),-1); es=d["fci_ground_energy_hartree"]
    rows=[]
    for r in (2,4,8):
        for seed in (11,23,37):
            model=StateNetwork.load(HERE / f"models/ae_r{r}_h16_seed{seed}.npz")
            codes=model.encode(ts)
            for i in (0,4,8):
                z=latent_start("interpolated_training_codes",float(q[i]),model,tq,ts,codes)
                for offset in (0.0,0.07):
                    point=z.copy(); point[0]+=offset
                    energy,grad=energy_gradient(model,point,hs[i])
                    eps=1e-6
                    numeric=np.array([(energy_gradient(model,point+eps*np.eye(r)[k],hs[i])[0]
                                      -energy_gradient(model,point-eps*np.eye(r)[k],hs[i])[0])/(2*eps)
                                      for k in range(r)])
                    difference=float(np.max(np.abs(grad-numeric)))
                    independent=score_state(hs[i],refs[i],es[i],model.decode(point[None,:]))
                    consistency=abs(energy-independent["predicted_energy_hartree"])
                    if difference>1e-6 or consistency>1e-10: raise RuntimeError((r,seed,q[i],difference,consistency))
                    rows.append(dict(r=r,seed=seed,q=f"{q[i]:.2f}",offset=offset,
                                     max_gradient_absolute_difference=difference,
                                     independent_energy_difference_hartree=consistency,
                                     energy_above_fci_millihartree=independent["absolute_energy_error_millihartree"]))
    path=HERE/"Phase_5_Step_16_Objective_Audit.csv"
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    (HERE/"Phase_5_Step_16_Objective_Report.md").write_text(f"""# Phase 5 Step 16: Normalized energy objective

For decoder raw vector $v_\\theta(z)$, the total molecular energy is $E(z)=v^T H v/(v^T v)$. The stored 36×36 Hamiltonian already includes nuclear repulsion exactly once. The analytic derivative starts with $\\partial E/\\partial v=2(Hv-Ev)/(v^Tv)$ and backpropagates through the decoder. A raw norm below $10^{{-10}}$ causes an error.

At 54 validation-only points (three dimensions, three seeds, three geometries, two offsets), maximum componentwise finite-difference disagreement was **{max(x['max_gradient_absolute_difference'] for x in rows):.2e} Ha** and maximum disagreement with the independent normalized-state scorer was **{max(x['independent_energy_difference_hartree'] for x in rows):.2e} Ha**. Every trial energy was at or above the FCI value within the scorer's $10^{{-8}}$ Ha tolerance.

## Your manual check

Run `bash outputs/run_phase5_6.sh step16`. Inspect [the audit CSV](Phase_5_Step_16_Objective_Audit.csv) and compare one objective value against the corresponding decoder state in `h4_model_metrics.py`. A negative variational gap would signal an inconsistent basis or Hamiltonian.

**Caveat:** A good gradient check verifies the local derivative, not optimizer convergence. Test references remain sealed.
""")
    print("Step 16 passed; maximum gradient difference",max(x['max_gradient_absolute_difference'] for x in rows))

if __name__=="__main__": main()
