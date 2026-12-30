#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
echo '== BASELINE v1.3.0 =='
bash verify_v13.sh
echo '== ADDENDUM v1.3.1 =='
(cd extensions/experimental_v1.3.1 && bash delta/verify.sh)
echo '== TITAN MAXWELL =='
(cd extensions/titan_maxwell && bash audit.sh)
echo '== POLICY AGGREGATE =='
python3 - <<'PYTEST'
import json,pathlib
p=pathlib.Path('extensions/human_policy_aggregate/POLICY_RESULTS.json')
d=json.loads(p.read_text())
assert d['agreement']['n']==94
assert d['agreement']['agreements']==68
assert d['new_misses']['n']==40
assert d['new_misses']['labels']['Clear policy violation']==14
print('Policy aggregate arithmetic PASS (cannot independently re-unblind private linkage)')
PYTEST
echo 'CONSOLIDATED CPU VERIFICATION PASS'
