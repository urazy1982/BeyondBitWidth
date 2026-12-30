import time,subprocess as sp,sys,csv,json,os,signal,fcntl
from pathlib import Path as P
from datetime import datetime,timezone
lock=open('tmp/gpu.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def now():return datetime.now(timezone.utc).isoformat()
log=P('GPU_RESOURCE_LOG.csv')
if not log.exists():log.write_text('phase,attempt,start_utc,end_utc,seconds,peak_allocated,exit\n')
def records(phase):
 p=P(phase+'.jsonl');return list(map(json.loads,p.read_text().splitlines())) if p.exists() else []
for task,n in [('pilot',40),('full0',430),('full1',1480)]:
 for arm in ('nf4','fp4'):
  phase=arm+'_'+task
  if len(records(phase))==n:continue
  rows=list(csv.DictReader(log.open()))
  for a in range(1+sum(z['phase']==phase for z in rows),3):
   left=1800-sum(float(z['seconds']) for z in csv.DictReader(log.open()))
   if left<=4:sys.exit('budget')
   begin=now();t=time.monotonic();os.environ['END']=str(t+left-2)
   with open('tmp/'+phase+str(a)+'.log','x') as f:
    p=sp.Popen([sys.executable,'-u','predict.py',arm,phase,str(a)],stdout=f,stderr=sp.STDOUT,start_new_session=True)
    try:rc=p.wait(timeout=left-1)
    except sp.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);rc=p.wait()
   peak=P(phase+str(a)+'.peak')
   row=[phase,a,begin,now(),round(time.monotonic()-t,6),peak.read_text() if peak.exists() else '',rc]
   with log.open('a') as h:csv.writer(h).writerow(row)
   print(row,flush=True)
   if len(records(phase))==n:break
   if rc==0:sys.exit('incomplete')
  if len(records(phase))!=n:sys.exit('arm stopped')
 if task=='pilot' and not all(z['valid'] for arm in ('nf4','fp4') for z in records(arm+'_pilot')):sys.exit('pilot invalid')
