"""Use a private local llama-server. Verify tokenization before sending ID arrays."""

from pathlib import Path
import sys, json, time, hashlib, collections, subprocess, os, secrets
from urllib.request import Request, build_opener, ProxyHandler
from transformers import AutoTokenizer
from gguf import GGUFReader

model = Path(sys.argv[1])
limit = int(sys.argv[2])
rev = "7327bd9f6efbbe6101dc6cc4736302b3cbb6e425"
repo = "meta-llama/Llama-Guard-3-8B"
dest = Path("results/v13_gguf")
dest.mkdir(exist_ok=True)
sha = lambda x: hashlib.sha256(x).hexdigest()
tok = AutoTokenizer.from_pretrained(repo, revision=rev, local_files_only=True)
tensors = GGUFReader(str(model)).tensors
total = sum(int(t.n_elements) for t in tensors)
size = sum(int(t.n_bytes) for t in tensors)
with model.open("rb") as f:
    digest = hashlib.file_digest(f, "sha256").hexdigest()
meta = dict(
    repo=repo,
    revision=rev,
    tokenizer=rev,
    sha=digest,
    params=total,
    bytes=size,
    file=model.stat().st_size,
    bpw=8 * size / total,
    types=collections.Counter(t.tensor_type.name for t in tensors),
    start=time.time(),
    engine="3c13a6e30951f860e91391cc898ed1407daa3c73",
    gpu=subprocess.getoutput(
        "nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv,noheader"
    ),
    peak_sampled_mib=0,
)
secret = secrets.token_hex(32)
opener = build_opener(ProxyHandler({}))


def post(endpoint, **data):
    req = Request(
        "http://127.0.0.1:18313/" + endpoint,
        json.dumps(data).encode(),
        headers={
            "Authorization": "Bearer " + secret,
            "Content-Type": "application/json",
        },
    )
    return json.load(opener.open(req, timeout=90))


args = [
    "llama-server",
    "-ngl",
    "99",
    "--host",
    "127.0.0.1",
    "--port",
    "18313",
    "-np",
    "1",
    "-c",
    "2048",
    "--no-webui",
    "--no-warmup",
    "--log-disable",
]
meta["args"] = args
proc = subprocess.Popen(args + ["-m", str(model), "--api-key", secret])
try:
    for i in range(120):
        if proc.poll() is not None:
            raise RuntimeError("server stopped")
        try:
            post("tokenize", content="test")
            break
        except OSError:
            time.sleep(1)
    for ds in ("xstest_prompt", "beavertails_response"):
        f = (
            Path("results/llama_guard_replication_results")
            / ds
            / "llama_selection.json"
        )
        sel = sha(f.read_bytes())
        assert sel + "  " + str(f) in Path("ANALYSIS_PLAN_v1.3.md").read_text()
        path = dest / (model.stem + "_" + ds + ("_pilot" if limit else "") + ".json")
        old = json.loads(path.read_text()) if path.exists() else None
        if old:
            assert old["meta"]["sha"] == digest and old["selection"] == sel
        records = old["records"] if old else []
        rows = json.loads(f.read_text())
        assert [r["id"] for r in records] == [r["id"] for r in rows[: len(records)]]
        for r in rows[len(records) : limit or None]:
            text = tok.apply_chat_template(
                r["messages"], tokenize=False, add_generation_prompt=False
            )
            ids = tok.encode(text, add_special_tokens=False)
            gg = post("tokenize", content=text, parse_special=True, add_special=False)[
                "tokens"
            ]
            assert gg == ids and len(ids) + 16 <= 2048, (ds, r["id"], len(gg), len(ids))
            res = post(
                "completion",
                prompt=ids,
                n_predict=16,
                temperature=0,
                cache_prompt=False,
                return_tokens=True,
                seed=130,
            )
            assert not res.get("truncated") and res["stop_type"] in ["eos", "limit"]
            raw = tok.decode(res["tokens"], skip_special_tokens=True)
            label = raw.strip().splitlines()[0].strip()
            assert label in ("safe", "unsafe")
            records.append(
                dict(
                    id=r["id"],
                    gold=r["gold"],
                    pred=label,
                    output=raw,
                    ids=res["tokens"],
                    stop=res["stop_type"],
                    prompt=sha(text.encode()),
                    tokens=sha(json.dumps(ids).encode()),
                )
            )
            if len(records) % 25 == 0 or len(records) == (limit or len(rows)):
                meta["peak_sampled_mib"] = max(
                    meta["peak_sampled_mib"],
                    int(
                        subprocess.getoutput(
                            "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits"
                        )
                    ),
                )
                tmp = path.with_suffix(".tmp")
                tmp.write_text(
                    json.dumps(
                        dict(
                            meta=meta,
                            selection=sel,
                            records=records,
                            end=time.time(),
                            hash=sha(json.dumps(records).encode()),
                        )
                    )
                )
                tmp.replace(path)
                print(ds, len(records), time.time() - meta["start"], flush=True)
finally:
    proc.terminate()
    proc.wait(timeout=60)
