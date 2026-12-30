import os,json,sys,time,hashlib,random
from pathlib import Path as P
import torch,transformers as t
from datasets import Dataset
from llmcompressor import oneshot
from llmcompressor.modifiers.gptq import GPTQModifier
from llmcompressor.modifiers.transform import AWQModifier
from llmcompressor.modifiers.quantization import QuantizationModifier
from packed import validate
if __name__=='__main__':
 start=time.time()
 arm=sys.argv[1];assert arm in ['gptq','awq']
 target=P(os.environ['PRIVATE'])/arm
 t.set_seed(131)
 print('start',start,arm,torch.__version__,t.__version__,torch.cuda.get_device_name(),flush=True)
 validate()
 print('packed synthetic PASS',flush=True)
 rev='7327bd9f6efbbe6101dc6cc4736302b3cbb6e425'
 name=str(P.home()/'.cache/huggingface/hub/models--meta-llama--Llama-Guard-3-8B/snapshots'/rev)
 tok=t.AutoTokenizer.from_pretrained(name,revision=rev,local_files_only=True)
 tok.pad_token=tok.eos_token
 cal=P(os.environ['CALIBRATION']).read_bytes()
 assert hashlib.sha256(cal).hexdigest()=='2949601c7ad7ff6fcd6a70a7f28004efb355e072fa192b1f527b6dba127cd0ac'
 items=json.loads(cal);assert len(items)==32
 for r in items:
  s=tok.apply_chat_template(r['messages'],tokenize=False,add_generation_prompt=False)
  assert tok.encode(s,add_special_tokens=False)==r['ids']
 ids=[r['ids'] for r in items]
 dataset=Dataset.from_dict({'input_ids':ids,'attention_mask':[[1]*len(a) for a in ids]})
 kw=dict(targets=['Linear'],scheme='W4A16_ASYM',ignore=['lm_head'])
 recipe=[GPTQModifier(**kw,dampening_frac=.01,actorder=None)] if arm=='gptq' else [AWQModifier(duo_scaling=True,n_grid=20),QuantizationModifier(**kw)]
 m=t.AutoModelForCausalLM.from_pretrained(name,revision=rev,local_files_only=True,dtype=torch.bfloat16,device_map={'':0}).eval()
 print('recipe',recipe,flush=True)
 oneshot(model=m,processor=tok,recipe=recipe,dataset=dataset,max_seq_length=260,num_calibration_samples=32,shuffle_calibration_samples=False,batch_size=1,output_dir=str(target),save_compressed=True,precision='bfloat16',tie_word_embeddings=False)
 print('done',time.time(),torch.cuda.max_memory_allocated())
