import hashlib,json,platform,sys
from pathlib import Path
import numpy,scipy,threadpoolctl
p=Path(__file__).resolve().parent
files=['data.npz','paper.pdf','prepare.py','experiment.py','selection.json']
m={'python':sys.version,'numpy':numpy.__version__,'scipy':scipy.__version__,'platform':platform.platform(),'processor':platform.processor(),'blas_threads_requested':2,'files':{f:hashlib.sha256((p/f).read_bytes()).hexdigest() for f in files},'test_loss_access':'Only evaluate stage, after selection.json was fully written','scouts':{'model':'gpt-6-luna','reasoning_effort':'high','fork_turns':'none','count':4,'scope':'read-only evidence'}}
(p/'manifest.json').write_text(json.dumps(m,indent=2))
print(json.dumps(m,indent=2))
