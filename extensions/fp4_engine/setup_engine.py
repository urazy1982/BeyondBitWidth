from common import *
import threading
base=P(__file__).resolve().parent
os.chdir(base/'tmp/tool');sys.path.insert(0,os.getcwd())
arm=sys.argv[1];root=P(path('L'));sys.argv=['textgen','--model-dir',str(root.parent),'--loader','Transformers','--load-in-4bit','--compute_dtype','bfloat16','--quant_type',arm,'--bf16','--attn-implementation','sdpa']
from modules import shared,models,text_generation
from modules.api.completions import completions,process_parameters
from modules.api.typing import CompletionRequest
shared.generation_lock=threading.Lock()
def req(s):
 return CompletionRequest(prompt=s,max_tokens=16,temperature=0,do_sample=False,repetition_penalty=1,seed=131,logprobs=2,truncation_length=8192,add_bos_token=False,skip_special_tokens=True,stream=False).model_dump()
if __name__=='__main__':
 from modules.transformers_loader import load_tokenizer
 from modules.models_settings import get_model_metadata
 from modules import sampler_hijack
 get_model_metadata(root.name)
 shared.tokenizer=load_tokenizer(root.name)
 state=process_parameters(req(''))
 assert not state['do_sample'] and not state['add_bos_token'] and state['max_new_tokens']==16
 for d,refs in read(base/'reference.json').items():
  for r,b in zip(get('L',d),refs,strict=True):
   s=shared.tokenizer.apply_chat_template(r['messages'],tokenize=False,add_generation_prompt=False)
   ids=text_generation.encode(s,add_bos_token=False)[0].tolist()
   assert sha(json.dumps(ids).encode())==b['ids_sha']
  print(len(refs),'checked')
