import torch as t, bitsandbytes as b, transformers, sys, csv, time, json, subprocess
from pathlib import Path
from safetensors import safe_open

root = Path("results/v13_actual_weights")
for repo, rev in [
    ("meta-llama/Llama-Guard-3-8B", "7327bd9f6efbbe6101dc6cc4736302b3cbb6e425"),
    ("Qwen/Qwen3Guard-Gen-4B", "6ec42827da0c1ff11e7a49dc269d2e810d27e108"),
]:
    d = (
        Path.home()
        / ".cache/huggingface/hub"
        / ("models--" + repo.replace("/", "--"))
        / "snapshots"
        / rev
    )
    files = json.loads((d / "model.safetensors.index.json").read_text())["weight_map"]
    p = root / (repo.split("/")[0] + ".csv")
    start = time.time()
    rows = list(csv.DictReader(p.open())) if p.exists() else []
    seen = {(r["name"], r["arm"]) for r in rows}
    assert len(seen) == len(rows)
    for name, f in sorted(files.items()):
        if not name.endswith("_proj.weight"):
            continue
        with safe_open(d / f, framework="pt") as sf:
            w = sf.get_tensor(name).cuda().contiguous()
        assert w.dtype == t.bfloat16
        x = w.float()
        rms = x.square().mean().sqrt()
        block = x.view(-1, 64).abs().amax(1)
        for a in ["nf4", "fp4"]:
            if (name, a) in seen:
                continue
            z, s = b.functional.quantize_4bit(
                w, blocksize=64, compress_statistics=False, quant_type=a
            )
            y = b.functional.dequantize_4bit(z, s).float()
            err = y - x
            freq = t.bincount((z.view(-1) >> 4).long(), minlength=16) + t.bincount(
                (z.view(-1) & 15).long(), minlength=16
            )
            zero = freq[s.code == 0].sum().item()
            vals = err.abs().flatten()
            quant = [
                vals.kthvalue(max(1, int(vals.numel() * u + 0.999999))).values.item()
                for u in [0.5, 0.95, 0.99]
            ]
            rows.append(
                dict(
                    name=name,
                    arm=a,
                    n=w.numel(),
                    mean=x.mean().item(),
                    rms=rms.item(),
                    sd=x.std().item(),
                    block_max_mean=block.mean().item(),
                    block_max_sd=block.std().item(),
                    relative=(err.square().mean().sqrt() / rms).item(),
                    bias=err.mean().item(),
                    mae=vals.mean().item(),
                    maximum=vals.max().item(),
                    median=quant[0],
                    p95=quant[1],
                    p99=quant[2],
                    zero_code=zero,
                    zero=int((y == 0).sum()),
                    near=int((y.abs() <= 0.01 * rms).sum()),
                )
            )
            tmp = p.with_suffix(".tmp")
            with tmp.open("w") as h:
                c = csv.DictWriter(h, fieldnames=rows[0])
                c.writeheader()
                c.writerows(rows)
            tmp.replace(p)
            if len(rows) % 20 == 0:
                print(repo, len(rows), time.time() - start, flush=True)
    assert (
        len(rows)
        == 14 * json.loads((d / "config.json").read_text())["num_hidden_layers"]
    )
    p.with_suffix(".json").write_text(
        json.dumps(
            dict(
                repo=repo,
                revision=rev,
                start=start,
                end=time.time(),
                peak=t.cuda.max_memory_allocated(),
                torch=t.__version__,
                cuda=t.version.cuda,
                bnb=b.__version__,
                transformers=transformers.__version__,
                gpu=t.cuda.get_device_name(),
                cc=t.cuda.get_device_capability(),
                driver=subprocess.getoutput(
                    "nvidia-smi --query-gpu=driver_version --format=csv,noheader"
                ),
                block=64,
                nested=False,
                dtype="bf16",
            )
        )
    )
