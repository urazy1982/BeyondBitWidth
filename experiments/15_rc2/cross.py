from common import *
import torch,transformers as t
from gptqmodel import GPTQModel,GPTQConfig,CalibrationConfig
g=sys.argv[1]
m=meta(g,'gptqmodel');t.set_seed(131)
a=read(R/'ultra.json')
ids=[x['ids'][g] for x in a]
assert len(ids)==256 and [[len(z),sha(json.dumps(z).encode())] for z in ids]==[r['render'][g] for r in read(O/'ultra.json')['samples']]
cfg=GPTQConfig(bits=4,group_size=128,sym=False,damp_percent=.01,desc_act=False,act_group_aware=False,offload_to_disk=False,lm_head=False,format='gptq_v2')
folder=R/('cross-'+g)
model=GPTQModel.load(path(g),cfg,device='cuda:0',dtype=torch.bfloat16,trust_remote_code=False)
model.quantize(CalibrationConfig(dataset=[{'input_ids':z,'attention_mask':[1]*len(z)} for z in ids],batch_size=1,sort=None,min_length=0,attention_sink=()))
model.save(str(folder))
files={}
for f in folder.glob('*.safetensors'):
 with f.open('rb') as h:files[f.name]=hashlib.file_digest(h,'sha256').hexdigest()
assert files
save(O/f'cross-{g}.json',dict(m,end=time.time(),files=files,input_sha=sha((O/'ultra.json').read_bytes()),batch=1,maxlen=2048,peak=torch.cuda.max_memory_allocated()))
