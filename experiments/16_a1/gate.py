from common import *
def passed(g,cal,arm):
 k=f'{g}-{cal}-{arm}'
 m=read(O/('ppl-'+k+'.json'))
 if m['passed']:return True
 r=read(O/(k+'.recheck.json'))
 assert all(z[1]==0 for z in r['details']) and r['max_loss_diff']<=1e-5
 i=read(O/(k+'.inspection.json'));assert i['sha']==read(O/(k+'.json'))['sha']
 assert len(i['matrices'])==(224 if g=='L' else 252)
 report=O/(k+'.diagnostic.md')
 assert report.is_file() and str(m['ppl']) in report.read_text()
 return True
if __name__=='__main__':assert passed(*sys.argv[1:])
