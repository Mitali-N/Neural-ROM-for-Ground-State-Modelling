"""Staged benchmark CLI. Pilot measurements precede datasets and model fitting."""
import json
from pathlib import Path
import sys
from engine import pilot
HERE=Path(__file__).resolve().parent
if __name__=="__main__":
    if sys.argv[1]=="pilot":
        if any(HERE.glob("*/frozen.json")):
            raise RuntimeError("Pilot measurements are part of a frozen experiment; read pilot.json or use a new study version")
        rows=[pilot(s) for s in ("h4_chain","h6_chain","water")]
        (HERE/"pilot.json").write_text(json.dumps(rows,indent=2)+"\n")
        print(json.dumps(rows,indent=2))
