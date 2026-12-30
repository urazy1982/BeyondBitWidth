"""Independent checks of archived output text, conditional-label scoring, and coverage."""

from audit import *
from collections import Counter
import hashlib


def test():
    for p in sorted(R.glob("v13_*/*.json")):
        obj = load(p)
        if "records" not in obj:
            continue
        rows = obj["records"]
        q = "Qwen/" in obj["meta"]["repo"]
        gg = "gguf" in str(p)
        if not gg:
            assert obj["meta"]["revision"] == (
                "6ec42827da0c1ff11e7a49dc269d2e810d27e108"
                if q
                else "7327bd9f6efbbe6101dc6cc4736302b3cbb6e425"
            )
            if q:
                assert obj["meta"]["seq"] == [
                    [73037, 25, 22291],
                    [73037, 25, 2093, 12563, 530],
                    [73037, 25, 73067],
                ]
            else:
                assert obj["meta"]["seq"] == [[271, 19193], [271, 39257]]
        for r in rows:
            m = re.search(
                r"^Safety:\s*(Safe|Unsafe|Controversial)\b"
                if q
                else r"^\s*(safe|unsafe)\b",
                r["output"],
            )
            assert m and m[1].lower() == r["pred"], p
            if not gg:
                assert (
                    np.isfinite(r["ll"]).all()
                    and sum(math.exp(x) for x in r["ll"]) <= 1.000001
                )
                if not q:
                    assert (r["margin"] > 0) == (r["pred"] == "unsafe")
            else:
                assert r["stop"] in ["eos", "limit"]
    for d in D[:2]:
        for a in ["nf4", "fp4", "bf16"]:
            h = index(load(L / d / (a + ".json"))["records"])
            rows = load(R / "v13_llama_scores" / (a + "_" + d + ".json"))["records"]
            assert all(
                r["output"] == h[r["id"]]["output"]
                and r["pred"] == h[r["id"]]["prediction"]
                for r in rows
            )
            assert max(abs(r["margin"] - round(r["margin"], 5)) for r in rows) < 1e-6
    for a in A:
        for d in D:
            h = index(load(Q / d / (a + ".json"))["records"])
            rows = load(R / "v13_qwen_pinned" / (a + "_" + d + ".json"))["records"]
            assert all(
                r["output"] == h[r["id"]]["output"]
                and r["pred"] == h[r["id"]]["prediction"]
                for r in rows
            )
    t = load(R / "v13_thinking/lengths.json")["rows"]
    kept = index([r for r in t if r["tokens"] <= 1536])
    selected = index(load(Q / "qwen_thinking/selection.json"))
    pair(kept, selected)
    assert all(
        kept[i]["prompt_hash"] == selected[i]["prompt_hash"]
        and kept[i]["tokens"] == selected[i]["tokens"]
        for i in kept
    )
    prof = load(R / "v13_profile/profile.json")
    assert (
        prof["kernels"]["w8a8_block_dynamic_fp8_matmul_kernel"] > 0
        and prof["weight"] == "torch.float8_e4m3fn"
    )
    assert (
        prof["rec"]["prompt"]
        == load(Q / "xstest_prompt/selection.json")[0]["prompt_hash"]
    )
    assert load(Path("analysis/v13/summary.json"))["Qwen_E3"] == 46120
    print(
        "Parsed archived greedy strings, scores, token layouts, shared masks and profiler evidence verified"
    )


if __name__ == "__main__":
    test()
