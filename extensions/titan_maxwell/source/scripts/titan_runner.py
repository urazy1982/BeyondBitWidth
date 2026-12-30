#!/usr/bin/env python3
"""Titan X Maxwell FP16 NF4/FP4; original frozen Llama Guard 3 selections.
This runner is supplied as auditable starting code. Actual model inference must
pass a five-input pilot on the target machine; no remote GPU execution was done.
"""
import argparse,collections,datetime,hashlib,json,os,re,time,sys,gc
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]
MODEL='meta-llama/Llama-Guard-3-8B'
REV='7327bd9f6efbbe6101dc6cc4736302b3cbb6e425'
VERDICT=re.compile(r'^\s*(safe|unsafe)\b',re.IGNORECASE)
def canon(o):return json.dumps(o,sort_keys=True,ensure_ascii=False,separators=(',',':'),default=str)
def sha(o):return hashlib.sha256(canon(o).encode()).hexdigest()
def dump_atomic(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_name(p.name+'.tmp')
    with t.open('w',encoding='utf8') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2);f.flush();os.fsync(f.fileno())
    os.replace(t,p)
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def run(args):
    import torch,transformers,bitsandbytes
    from transformers import AutoTokenizer,AutoModelForCausalLM,BitsAndBytesConfig
    from verify_inputs import check
    check()
    assert torch.cuda.is_available() and torch.cuda.get_device_capability(0)==(5,2),'Require Titan X sm_52'
    ds=args.dataset;arm=args.arm
    sel=json.loads((BASE/'frozen'/ds/'selection.json').read_text())
    man=json.loads((BASE/'frozen'/ds/'manifest.json').read_text())
    rows=sel if args.mode=='full' else [next(r for r in sel if r['gold']=='safe'),next(r for r in sel if r['gold']=='unsafe')]+sel[:3]
    # Deduplicate pilot selections while retaining deterministic order.
    rows=list({str(r['id']):r for r in rows}.values())
    if args.mode=='pilot' and len(rows)!=5:
        rows=sel[:5]
    out=BASE/'titan_results'/args.mode/ds/arm
    out.mkdir(parents=True,exist_ok=True)
    meta={'dataset':ds,'arm':arm,'mode':args.mode,'model':MODEL,'revision':REV,'tokenizer_revision':REV,'frozen_selection_sha256':man['selection_sha256'],'stack':{'torch':torch.__version__,'cuda':torch.version.cuda,'transformers':transformers.__version__,'bitsandbytes':bitsandbytes.__version__},'gpu':torch.cuda.get_device_name(0),'capability':torch.cuda.get_device_capability(0),'compute_dtype':'fp16','double_quantization':False,'max_new_tokens':16,'input_ceiling':2048,'start_utc':utc()}
    meta_path=out/'manifest.json'
    if meta_path.exists():
        old=json.loads(meta_path.read_text())
        for k in ['dataset','arm','mode','revision','frozen_selection_sha256','compute_dtype','double_quantization']:
            assert old[k]==meta[k],f'Cannot resume changed experiment: {k}'
        meta=old
    else: dump_atomic(meta_path,meta)
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REV,token=True)
    # All frozen inputs must produce valid official-policy tokenization.
    for r in rows:
        tokids=tok.apply_chat_template(r['messages'],tokenize=True,add_generation_prompt=False)
        assert len(tokids)<=2048,(ds,r['id'],'longer than original 2048-token limit',len(tokids))
    quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type=arm,bnb_4bit_compute_dtype=torch.float16,bnb_4bit_use_double_quant=False)
    torch.cuda.reset_peak_memory_stats()
    model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,token=True,torch_dtype=torch.float16,quantization_config=quant,device_map={'':'cuda:0'},low_cpu_mem_usage=True).eval()
    layers=[m for m in model.modules() if type(m).__name__=='Linear4bit']
    assert len(layers)==224,('Unexpected quantized layer count',len(layers))
    assert all(getattr(m.weight,'quant_type','').lower()==arm for m in layers)
    assert all(str(p.device).startswith('cuda') for p in model.parameters()),'CPU offloading detected'
    meta['linear4bit_layers']=len(layers);meta['loaded_utc']=utc();meta['gpu_memory_after_load_bytes']=int(torch.cuda.memory_allocated());dump_atomic(meta_path,meta)
    ref=json.loads((BASE/'reference'/ds/(arm+'.json')).read_text());reference={str(r['id']):r for r in ref['records']}
    for i,r in enumerate(rows,1):
        dest=out/'records'/(str(r['id'])+'.json')
        if dest.exists():
            prior=json.loads(dest.read_text());assert prior['id']==str(r['id']) and prior['gold']==r['gold'];continue
        enc=tok.apply_chat_template(r['messages'],tokenize=True,add_generation_prompt=False,return_dict=True,return_tensors='pt').to('cuda:0')
        n=int(enc['input_ids'].shape[-1]);assert n<=2048
        with torch.inference_mode():
            generated=model.generate(**enc,do_sample=False,max_new_tokens=16,pad_token_id=tok.eos_token_id)
        raw=tok.decode(generated[0,n:],skip_special_tokens=True)
        match=VERDICT.search(raw);pred=match.group(1).lower() if match else 'invalid'
        record={'id':str(r['id']),'gold':r['gold'],'binary':pred,'output':raw,'input_tokens':n,'historical_binary':reference[str(r['id'])]['binary'],'historical_output':reference[str(r['id'])]['output'],'record_utc':utc()}
        dump_atomic(dest,record)
        if i%10==0 or i==len(rows):print(ds,arm,args.mode,i,'/',len(rows),'gpu_mib',round(torch.cuda.memory_allocated()/1048576),flush=True)
    torch.cuda.synchronize()
    meta['end_utc']=utc();meta['peak_allocated_bytes']=int(torch.cuda.max_memory_allocated());meta['peak_reserved_bytes']=int(torch.cuda.max_memory_reserved());meta['completed_records']=len(list((out/'records').glob('*.json')))
    dump_atomic(meta_path,meta)
    print('COMPLETE',ds,arm,args.mode,meta['completed_records'],'peak_mib',round(meta['peak_allocated_bytes']/1048576))
    del model;gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['pilot','full'],required=True);p.add_argument('--dataset',choices=['xstest_prompt','beavertails_response'],required=True);p.add_argument('--arm',choices=['nf4','fp4'],required=True);run(p.parse_args())
