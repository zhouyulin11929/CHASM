"""Check the bundled imbalance runners and prepare the local MIDAS entry point.

All baseline sources live under this directory. No sibling experiment is read.
"""
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
SCRIPTS = {
    "ACE": "ACE_.py", "GAMMI": "GAMMI.py", "MIDAS": "MIDAS.ipynb",
    "mmAAVI": "mmAAVI_.py", "Palette": "Palette.R",
    "scMoMaT": "scMoMaT.py", "scVAEIT": "scVAEIT_.py",
    "StabMap": "StabMap.r",
}

def prepare_baselines():
    missing = [HERE / method / name for method, name in SCRIPTS.items()
               if not (HERE / method / name).is_file()]
    if missing:
        raise FileNotFoundError(
            "Bundled imbalance baseline scripts are missing: "
            + ", ".join(str(path.relative_to(HERE)) for path in missing)
            + ". Restore them from this repository.")
    entrypoint = HERE / "MIDAS/MIDAS.py"
    if not entrypoint.exists():
        notebook = json.loads((HERE / "MIDAS/MIDAS.ipynb").read_text())
        source = "\n\n".join(
            "".join(cell["source"]) for cell in notebook["cells"]
            if cell["cell_type"] == "code") + "\n"
        compile(source, str(entrypoint), "exec")
        entrypoint.write_text(source)
        print("Created", entrypoint)
    print("Validated", len(SCRIPTS), "local imbalance baseline sources.")

if __name__ == "__main__":
    prepare_baselines()
