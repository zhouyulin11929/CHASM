"""Extract the selected day-7 GEO raw files and write the notebook's sample sheet."""
import csv
from pathlib import Path
import shutil
import tarfile

HERE = Path(__file__).resolve().parent
# Ordered as in the original benchmark selection. Donor 27678 is excluded.
SAMPLES = (
    ("GSM9170315", "cite", "13176"),
    ("GSM9170316", "cite", "32606"),
    ("GSM9170318", "cite", "31800"),
    ("GSM9170355", "multiome", "13176"),
    ("GSM9170356", "multiome", "32606"),
    ("GSM9170358", "multiome", "31800"),
)


def prepare(archive, out, sheet):
    out.mkdir(parents=True, exist_ok=True)
    expected = {gsm for gsm, _, _ in SAMPLES}
    found = set()
    with tarfile.open(archive, "r|*") as tar:
        for member in tar:
            name = Path(member.name).name
            gsm = name.split("_", 1)[0]
            if gsm not in expected or not name.endswith("_filtered_feature_bc_matrix.h5"):
                continue
            if gsm in found or not member.isfile():
                raise ValueError(f"Unexpected archive member: {member.name}")
            temp = out / (name + ".tmp")
            with tar.extractfile(member) as source, temp.open("wb") as dest:
                shutil.copyfileobj(source, dest)
            temp.replace(out / name)
            found.add(gsm)
    if missing := expected - found:
        raise FileNotFoundError(f"Missing GEO samples: {', '.join(sorted(missing))}")
    with sheet.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("GSM", "tech", "modality", "donor", "day"))
        writer.writerows((gsm, tech, "rna", donor, "7") for gsm, tech, donor in SAMPLES)


if __name__ == "__main__":
    prepare(HERE / "GSE305370/GSE305370_RAW.tar", HERE / "GSE305370_RAW", HERE / "sample.csv")
