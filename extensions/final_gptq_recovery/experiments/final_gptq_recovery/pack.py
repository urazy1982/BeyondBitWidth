"""Export only the enumerated results. Run in the private experiment directory after CPU checks."""
from pathlib import Path as P
import hashlib,zipfile,subprocess,sys,os
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert int(subprocess.check_output(['du','-sb','.']).split()[0])<19*2**30
files=sorted([p for p in P('.').iterdir() if p.is_file() and p.suffix in {'.md','.json','.jsonl','.log','.loss','.peak','.csv','.sh'} and p.name!='B_retry_pre.jsonl']+list(P('experiments/final_gptq_recovery').glob('*.py')))
assert all(p.stat().st_size<10**7 for p in files)
m=P('SHA256SUMS');m.write_text(''.join(digest(p)+'  '+str(p)+'\n' for p in files))
out=P(sys.argv[1]);out.mkdir()
archive=out/'BeyondBitWidth_Final_GPTQ_Recovery.zip'
with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED,compresslevel=8) as z:
 for p in [*files,m]:z.write(p)
with zipfile.ZipFile(archive) as z:
 assert z.testzip() is None
 z.extractall(out/'fresh')
(out/(archive.name+'.sha256')).write_text(digest(archive)+'  '+archive.name+'\n')
with (out/'VERIFY.log').open('w') as f:subprocess.run(['bash','VERIFY.sh'],cwd=out/'fresh',stdout=f,stderr=subprocess.STDOUT,check=True)
print(len(files),archive.stat().st_size,digest(archive))
