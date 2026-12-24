"""Restore only missing reference CSVs from the release next to this script."""
from zipfile import ZipFile
from pathlib import Path
def restore():
    base=Path(__file__).resolve().parent
    archive=base/'qubit-branch-switching-1.1.0.zip'
    if not archive.exists():
        if (base/'results'/'delay_profile.csv').exists(): return
        raise FileNotFoundError('Extract the release archive including its results folder.')
    dest=base/'results'
    dest.mkdir(exist_ok=True)
    with ZipFile(archive) as source:
        for name in source.namelist():
            if not name.startswith('results/') or not name.endswith('.csv'): continue
            target=dest/Path(name).name
            if not target.exists():target.write_bytes(source.read(name))
if __name__=='__main__':restore()
