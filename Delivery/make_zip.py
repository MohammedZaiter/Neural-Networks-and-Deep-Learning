"""Package the delivery zip: the presentation, the two notebooks and Project_Info.txt.

Run from the repository root after build_notebooks.py:  python Delivery/make_zip.py
The zip is named <first student ID>_<second student ID>.zip and written to Delivery/.
"""
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ZIP = REPO / 'Delivery' / '9663_9644.zip'
FILES = [
    REPO / 'Presentation' / 'SafeSight_PPE_Deep_Learning.pptx',
    REPO / 'Notebooks' / '1_SafeSight_CNN_From_Scratch.ipynb',
    REPO / 'Notebooks' / '2_SafeSight_Transfer_Learning_Fine_Tuning.ipynb',
    REPO / 'Delivery' / 'Project_Info.txt',
]
# Optional: another copy of the deck to package instead (e.g. while the repository copy is open in PowerPoint)
if len(sys.argv) > 1:
    FILES[0] = Path(sys.argv[1])

with zipfile.ZipFile(ZIP, 'w', zipfile.ZIP_DEFLATED) as z:
    for f in FILES:
        z.write(f, f.name)
print(ZIP)
for info in zipfile.ZipFile(ZIP).infolist():
    print(f'  {info.filename}  {info.file_size / 1e6:.2f} MB')
