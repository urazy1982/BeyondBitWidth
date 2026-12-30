"""Local groupwise W4 quantizers. Private packed files, shared BF16 execution."""

import torch as T, json, time, hashlib, os
from pathlib import Path
from safetensors.torch import save_file, load_file
from transformers import AutoModelForCausalLM
from collections import defaultdict

base = "7327bd9f6efbbe6101dc6cc4736302b3cbb6e425"
cal = Path("delta/calibration.json")
assert (
    hashlib.sha256(cal.read_bytes()).hexdigest()
    == "2949601c7ad7ff6fcd6a70a7f28004efb355e072fa192b1f527b6dba127cd0ac"
)


def params(w):
    lo = w.amin(-1, keepdim=True).clamp(max=0)
    hi = w.amax(-1, keepdim=True).clamp(min=0)
    s = ((hi - lo) / 15).clamp_min(1e-7).half().float()
    return s, (-lo / s).round().clamp(0, 15)


def pack(q, s, z, a):
    q = q.byte().flatten(1)
    return dict(
        q=(q[:, ::2] | (q[:, 1::2] << 4)).contiguous(),
        s=s.half().contiguous(),
        z=z.byte().contiguous(),
        a=a.half().contiguous(),
    )


def unpack(d):
    q = d["q"]
    v = T.stack((q & 15, q >> 4), -1).reshape(q.shape[0], -1, 128)
    return (((v.float() - d["z"]) * d["s"]).flatten(1) / d["a"].float()).bfloat16()


def awq(w, x):
    x = x[::8].float()
    y = x @ w.T
    best = float("inf")
    for i in range(6):
        a = x.abs().mean(0).clamp_min(1e-5) ** (i / 5)
        a = (a / (a.max() * a.min()).sqrt()).half().float()
        v = (w * a).reshape(len(w), -1, 128)
        s, z = params(v)
        d = pack((v / s + z).round().clamp_(0, 15), s, z, a)
        loss = ((x @ unpack(d).float().T - y) ** 2).mean().item()
        if loss < best:
            best, result, alpha = loss, d, i / 5
    return result, alpha


def gptq(w, x, arm_name="gptq"):
    h = x.float().T @ x.float() / len(x)
    h.diagonal().add_(h.diagonal().mean() * (0.10 if arm_name == "gptq10" else 0.01))
    u = T.linalg.cholesky(T.cholesky_inverse(T.linalg.cholesky(h)), upper=True)
    codes = T.empty_like(w, dtype=T.uint8)
    scales = []
    zeros = []
    for j in range(0, w.size(1), 128):
        v = w[:, j : j + 128].contiguous()
        s, z = params(v)
        scales.append(s)
        zeros.append(z)
        err = T.empty_like(v)
        for k in range(128):
            col = v[:, k : k + 1]
            q = (col / s + z).round().clamp_(0, 15)
            codes[:, j + k : j + k + 1] = q
            e = (col - (q - z) * s) / u[j + k, j + k]
            err[:, k : k + 1] = e
            v[:, k:].addcmul_(e, u[j + k, j + k : j + 128], value=-1)
        if j + 128 < w.size(1):
            w[:, j + 128 :].addmm_(err, u[j : j + 128, j + 128 :], alpha=-1)
    return pack(
        codes, T.stack(scales, 1), T.stack(zeros, 1), T.ones(1, device=w.device)
    ), None


def projections(m):
    return {
        n: l
        for n, l in m.named_modules()
        if isinstance(l, T.nn.Linear) and n.endswith("_proj")
    }


def restore(m, arm):
    for n, l in projections(m).items():
        d = load_file("../packed131/" + arm + "/" + n + ".safetensors", device="cuda:0")
        l.weight.data.copy_(unpack(d))


@T.inference_mode()
def main(arm):
    T.manual_seed(131)
    start = time.time()
    m = AutoModelForCausalLM.from_pretrained(
        "meta-llama/Llama-Guard-3-8B",
        revision=base,
        dtype=T.bfloat16,
        device_map={"": 0},
        local_files_only=True,
    ).eval()
    p = projections(m)
    assert len(p) == 224
    inputs = defaultdict(list)

    def hook(n):
        def capture(l, args):
            inputs[n].append(args[0].flatten(0, 1).cpu())

        return capture

    def key(n):
        return (
            n.replace("k_proj", "q_proj")
            .replace("v_proj", "q_proj")
            .replace("up_proj", "gate_proj")
        )

    handles = [
        l.register_forward_pre_hook(hook(n)) for n, l in p.items() if key(n) == n
    ]
    for r in json.loads(cal.read_text()):
        m(T.tensor([r["ids"]], device="cuda"), use_cache=False, logits_to_keep=1)
    for h in handles:
        h.remove()
    print("activations", time.time() - start, flush=True)
    root = Path("../packed131") / arm
    root.mkdir(exist_ok=True, parents=True)
    stats = {}
    for n, l in p.items():
        f = root / (n + ".safetensors")
        if not f.exists():
            x = T.cat(inputs[key(n)]).cuda()
            d, a = (
                gptq(l.weight.float(), x, arm)
                if arm.startswith("gptq")
                else awq(l.weight.float(), x)
            )
            assert T.isfinite(unpack(d)).all()
            tmp = f.with_suffix(".tmp")
            save_file(d, str(tmp), metadata={"alpha": str(a)})
            tmp.replace(f)
        stats[n] = [
            l.weight.numel(),
            f.stat().st_size,
            hashlib.sha256(f.read_bytes()).hexdigest(),
        ]
        print(n, time.time() - start, T.cuda.max_memory_allocated(), flush=True)
    unquant = sum(x.numel() for x in m.parameters()) - sum(v[0] for v in stats.values())
    Path("delta/raw/" + arm + "_storage.json").write_text(
        json.dumps(
            dict(
                start=start,
                end=time.time(),
                peak=T.cuda.max_memory_allocated(),
                unquant=unquant,
                modules=stats,
            )
        )
    )


if __name__ == "__main__":
    import sys

    main(sys.argv[1])
