"""Audit Phase 3 and 4 artifacts without opening test FCI references.

Run: bash outputs/run_phase3_4.sh audit
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from h4_neural import StateNetwork


HERE = Path(__file__).parent
VALIDATION = HERE / "Phase_2_Step_9_Validation_View.npz"
TEST_INPUTS = HERE / "Phase_2_Step_9_Test_Inputs.npz"
VALIDATION_RESULT_FILES = (
    "Phase_3_Step_10_Validation_Baselines.csv",
    "Phase_3_Step_11_Linear_Validation.csv",
    "Phase_3_Step_12_Direct_Validation.csv",
    "Phase_4_Step_14_Oracle_Validation.csv",
    "Phase_4_Step_15_Initialization_Validation.csv",
)


def main() -> None:
    with np.load(VALIDATION, allow_pickle=False) as data:
        validation_q = set(np.round(data["aspect_ratio_q"], 2))
        validation_states = data["aligned_fci_ground_coefficients"].reshape(9, 36)
    for filename in VALIDATION_RESULT_FILES:
        with (HERE / filename).open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        q_values = {round(float(row["q"]), 2) for row in rows}
        if q_values != validation_q:
            raise RuntimeError(f"{filename} has non-validation or missing q values")
        print(f"{filename}: {len(rows)} validation rows only")

    with np.load(TEST_INPUTS, allow_pickle=False) as data:
        forbidden = [key for key in data.files
                     if "fci" in key.lower() or "reference" in key.lower()]
        if forbidden:
            raise RuntimeError(f"Test input file contains references: {forbidden}")
        print(f"Test input view: {len(data['aspect_ratio_q'])} rows, no FCI labels")

    direct = json.loads((HERE / "Phase_3_Step_12_Direct_Selected.json").read_text())
    latent = json.loads((HERE / "Phase_4_Step_15_Selected_Protocol.json").read_text())
    for filename in direct["selected_model_files"]:
        model = StateNetwork.load(HERE / "models" / filename)
        prediction = model.predict(np.array([[0.0]]))[0]
        if not np.isclose(np.linalg.norm(prediction), 1.0, atol=1e-10):
            raise RuntimeError(f"Direct model {filename} does not reload correctly")
    for r in latent["apply_selected_rule_to_dimensions"]:
        for seed in latent["training_seeds"]:
            filename = f"ae_r{r}_h16_seed{seed}.npz"
            model = StateNetwork.load(HERE / "models" / filename)
            prediction = model.predict(validation_states[:1])[0]
            if not np.isclose(np.linalg.norm(prediction), 1.0, atol=1e-10):
                raise RuntimeError(f"Autoencoder {filename} does not reload correctly")
    print("Selected direct models and all nine autoencoders reload with unit-norm outputs")
    print("Phase 3 and 4 audit passed")


if __name__ == "__main__":
    main()
