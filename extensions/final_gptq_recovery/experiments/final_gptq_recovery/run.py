import csv,subprocess as sp,time,sys,os,signal,fcntl
from pathlib import Path as P
from datetime import datetime,timezone
lock=open('.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def disk():return int(sp.check_output(['du','-sb','.']).split()[0])
def now():return datetime.now(timezone.utc).isoformat()
log=P('GPU_RESOURCE_LOG.csv')
if not log.exists():log.write_text('phase,start_utc,end_utc,seconds,peak_allocated_bytes,peak_device_MiB,disk_bytes,exit\n')
assert P('audit.json').exists()
for phase in sys.argv[1:]:
 rows=list(csv.DictReader(log.open()))
 left=3300-sum(float(x['seconds']) for x in rows)
 assert left>10 and disk()<19*2**30 and not P(phase+'.log').exists()
 assert sp.check_output(['nvidia-smi','--id=0','--query-gpu=name','--format=csv,noheader'],text=True).strip()=='NVIDIA GeForce RTX 5090'
 t=time.monotonic();start=now();peak=0
 os.environ['DEADLINE']=str(t+left-6)
 with open(phase+'.log','x') as f:
  p=sp.Popen([sys.executable,'-u',str(P(__file__).with_name('phase.py')),phase],stdout=f,stderr=sp.STDOUT,start_new_session=True)
  try:
   while p.poll() is None:
    if time.monotonic()-t>=left-4 or disk()>=19*2**30:break
    peak=max(peak,int(sp.check_output(['nvidia-smi','--id=0','--query-gpu=memory.used','--format=csv,noheader,nounits'],timeout=2)))
    time.sleep(.6)
  finally:
   if p.poll() is None:os.killpg(p.pid,signal.SIGKILL)
   rc=p.wait();mem=P(phase+'.peak')
   row=[phase,start,now(),round(time.monotonic()-t,3),mem.read_text() if mem.exists() else '',peak,disk(),rc]
   with log.open('a') as h:csv.writer(h).writerow(row)
   print(row,flush=True)
 if rc:sys.exit(1)
