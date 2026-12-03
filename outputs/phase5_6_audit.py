"""Read-only audit of frozen inputs, saved predictions, metrics, and traces."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).parent
def rows(name):
    with (HERE/name).open(newline="") as f:return list(csv.DictReader(f))
def main():
    frozen=json.loads((HERE/"Phase_5_Step_18_Frozen_Protocol.json").read_text())
    for name,expected in frozen["input_and_code_sha256"].items():
        actual=hashlib.sha256((HERE/name).read_bytes()).hexdigest()
        if actual!=expected:raise RuntimeError(f"Frozen input changed: {name}")
    with np.load(HERE/"Phase_2_Step_9_Test_Inputs.npz",allow_pickle=False) as d:
        if any("fci" in k.lower() or "reference" in k.lower() for k in d.files):raise RuntimeError("Test input leak")
    with np.load(HERE/"Phase_5_Step_18_Test_Predictions.npz",allow_pickle=False) as d:
        states=d["states"]
        if states.shape!=(270,36) or not np.allclose(np.linalg.norm(states,axis=1),1,atol=1e-9):raise RuntimeError("Prediction archive invalid")
    scored=rows("Phase_6_Step_19_Test_Per_Geometry.csv")
    if len(scored)!=270:raise RuntimeError("Score count")
    if any(float(a["absolute_energy_error_millihartree"]) < -1e-8 or not 0<=float(a["fidelity"])<=1 for a in scored):raise RuntimeError("Invalid metric")
    traces=rows("Phase_5_Step_17_Traces.csv")
    groups={}
    for a in traces:groups.setdefault((a["q"],a["policy"],a["start"]),[]).append(float(a["energy_hartree"]))
    increases=max(max(np.diff(v),default=0) for v in groups.values())
    if increases>1e-8:raise RuntimeError(f"Nondecreasing trace by {increases}")
    print(f"Audit passed: {len(frozen['input_and_code_sha256'])} frozen hashes, 270 normalized predictions and scored rows, max trace rise {increases:.2e} Ha")
if __name__=="__main__":main()
