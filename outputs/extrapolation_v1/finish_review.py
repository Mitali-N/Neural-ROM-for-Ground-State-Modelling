"""Reporting-only refinements; consumes saved scores, never changes predictions."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent

def main():
    with (HERE/"per_geometry.csv").open(newline="") as f:rows=list(csv.DictReader(f))
    fig,axes=plt.subplots(2,3,figsize=(13,7))
    colors={"latent":"#238b45","linear":"#225ea8","direct":"#df7600"}
    for col,region in enumerate(("interpolation","near_square","elongated")):
        for method,r in (("latent",2),("linear",2),("direct",0)):
            group=[a for a in rows if a["region"]==region and a["method"]==method and int(a["r"])==r]
            qs=np.array(sorted({float(a["q"]) for a in group}))
            # Break curves and bands where no test geometries were evaluated.
            segments=np.split(np.arange(len(qs)),np.flatnonzero(np.diff(qs)>.025)+1)
            for panel,key in ((0,"absolute_error_mHa"),(1,"fidelity")):
                values=[[float(a[key]) for a in group if float(a["q"])==q] for q in qs]
                if panel==1:values=[[1-v for v in vals] for vals in values]
                med=np.maximum([np.median(v) for v in values],1e-15)
                low=np.maximum([min(v) for v in values],1e-15)
                high=np.maximum([max(v) for v in values],1e-15)
                for k,seg in enumerate(segments):
                    axes[panel,col].plot(qs[seg],med[seg],color=colors[method],label=method if k==0 else None)
                    axes[panel,col].fill_between(qs[seg],low[seg],high[seg],alpha=.18,color=colors[method])
                axes[panel,col].set_yscale("log");axes[panel,col].grid(alpha=.2)
        axes[0,col].set_title(region.replace("_"," "));axes[1,col].set_xlabel("Aspect ratio q")
    axes[0,0].set_ylabel("Absolute energy error (mHa)");axes[1,0].set_ylabel("State infidelity 1 − F")
    axes[0,0].legend();fig.suptitle("Fresh models: r=2 comparison; lines = seed medians, bands = seed ranges")
    fig.tight_layout();fig.savefig(HERE/"accuracy_by_region.png",dpi=180);plt.close(fig)
    report=HERE/"REPORT.md"
    if report.exists():
        text=report.read_text()
        if "<!-- interpretation-start -->" not in text:
            introduction="""
<!-- interpretation-start -->
## Main finding

The stronger test exposes a transfer limitation. At r=2, latent optimization is highly accurate inside the training range (0.000817 mHa), but its median seed mean error rises to 6.443 mHa near the square and 0.428 mHa in the elongated region. Worst r=2 latent fidelity drops to 0.87138 near the square, versus 0.99929 in the elongated region.

On near-square configurations, direct prediction has lower mean error (3.177 mHa) than latent optimization, while the r=2 linear solver is similar to the latent method (6.645 mHa). On elongated configurations, latent optimization greatly improves on direct prediction (5.111 mHa), but is close to the linear r=2 solver (0.436 mHa). The small near-square median advantage over linear r=2 is not consistent across every seed. With r=4, the linear errors are only 0.00767 mHa near-square and 0.000157 mHa elongated; r=8 is at numerical precision. This experiment does not support a broad nonlinear advantage.

Energy optimization still helps: it reduces the endpoint-initialized r=2 mean errors from 17.14 to 6.44 mHa near-square and from 2.83 to 0.428 mHa elongated. This demonstrates useful physics-based refinement while showing that low interpolation error does not guarantee extrapolation. The test alone does not separate manifold approximation error from the possibility of latent local minima.

The sole unsuccessful optimizer termination occurred at q=2.16, r=2, seed=11 (line-search termination, final gradient norm about 9.51e-9). Its result is retained and flagged. No restart or test-based tuning was used to replace it. The FCI ground state is nondegenerate at the 1e-8 Ha diagnostic tolerance throughout this test, so the observed fidelity loss is not an arbitrary choice within an exactly degenerate ground eigenspace.

The final accuracy figure breaks the interpolation control into its two sampled segments. This display refinement and interpretation were added after scoring; the frozen scientific source, prediction states, and metrics are unchanged. `finish_review.py` reproduces these reporting additions.
<!-- interpretation-end -->

"""
            first,rest=text.split("\n",1)
            report.write_text(first+"\n"+introduction+rest)

if __name__=="__main__":main()
