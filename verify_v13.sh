#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
python3 verification/v14/check_v13_manifest.py
python3 -c "import sys; sys.exit(int(not __debug__))"
python3 - <<'PY'
from pathlib import Path
import tempfile,subprocess,hashlib
with tempfile.TemporaryDirectory() as t:
 for line in Path('SHA256SUMS.txt').read_text().splitlines():
  h,name=line.split('  ',1)
  p=Path(t)/name
  p.parent.mkdir(parents=True,exist_ok=True)
  data=(Path('verification/v13/'+name[:-3]+'_v120.md') if name in ['README.md','CHANGELOG.md'] else Path('verification/v13/CITATION_v120.cff') if name=='CITATION.cff' else Path(name)).read_bytes()
  if name.endswith('.csv') and hashlib.sha256(data).hexdigest()!=h:data=data.replace(b'\r\n',b'\n').replace(b'\n',b'\r\n')
  assert hashlib.sha256(data).hexdigest()==h,name
  p.write_bytes(data)
 Path(t,'SHA256SUMS.txt').write_bytes(Path('SHA256SUMS.txt').read_bytes())
 result=subprocess.run(['bash','verify_all_cpu_and_replay.sh'],cwd=t,stdout=subprocess.PIPE,text=True)
 print(result.stdout.replace('ALL CHECKS PASSED','legacy tables verified').replace('FULL CPU RELEASE VERIFICATION PASS','legacy replay verified'))
 result.check_returncode()
PY
python3 analysis/v13/tests.py
python3 analysis/v13/check_raw.py
python3 analysis/v13/verify.py
python3 analysis/v13/claims.py --check
echo 'ALL CHECKS PASSED'
echo 'FULL CPU RELEASE VERIFICATION PASS'
