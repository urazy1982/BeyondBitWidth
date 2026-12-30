from scores import *
import subprocess, sys


def verify():
    for p in sorted(R.glob("v13_*/*.json")):
        obj = load(p)
        if "records" not in obj:
            continue
        rows = obj["records"]
        index(rows)
        assert hashlib.sha256(json.dumps(rows).encode()).hexdigest() == obj["hash"], p
        if "gguf" in str(p):
            assert (
                obj["meta"]["bpw"] == 8 * obj["meta"]["bytes"] / obj["meta"]["params"]
            )
            ds = p.stem.split("_", 2)[2].removesuffix("_pilot")
            hashes = load(R / "v13_llama_scores/lengths.json")[ds]
            assert all(hashes[r["id"]][1] == r["prompt"] for r in rows)
            continue
        meta = obj["meta"]
        seq = meta["seq"]
        k = meta["k"]
        assert meta["revision"] == meta["tokenizer"] and len(meta["revision"]) == 40
        assert obj["end"] >= meta["start"] and obj["peak"] > 0
        assert np.allclose(
            softmax([r["ll"] for r in rows], axis=1), [r["p"] for r in rows]
        )
        assert all(
            r["ids"][:k] == seq[0][:k]
            and math.isclose(r["margin"], r["ll"][-1] - r["ll"][0])
            for r in rows
        )
        a, ds = p.stem.removesuffix("_pilot").split("_", 1)
        if "excluded" in str(p):
            gold = {
                r["id"]: r
                for r in load(R / "v13_thinking/lengths.json")["rows"]
                if r["tokens"] > 1536
            }
            assert len(rows) == 306
        else:
            llama = "llama" in meta["repo"]
            f = (
                (L if llama else Q)
                / ds
                / ("llama_selection.json" if llama else "selection.json")
            )
            assert hashlib.sha256(f.read_bytes()).hexdigest() == obj["selection"]
            gold = index(load(f))
            assert len(rows) == (4 if "pilot" in p.stem else len(gold)), p
            if llama:
                h = load(R / "v13_llama_scores/lengths.json")[ds]
                for i in gold:
                    gold[i]["prompt_hash"] = h[i][1]
        assert all(
            gold[r["id"]]["prompt_hash"] == r["prompt"]
            and gold[r["id"]]["gold"] == r["gold"]
            for r in rows
        )
    for f, args in [
        ("audit", []),
        ("length", []),
        ("scores", []),
        ("raw", ["raw"]),
        ("extended", ["extended"]),
        ("weights", []),
        ("qwen", []),
        ("sensitivity", []),
        ("gguf", []),
        ("summary", []),
        ("details", []),
        ("tiers", []),
        ("power", []),
    ]:
        path = Path("analysis/v13") / (f + ".json")
        script = path.with_name(("scores" if args else f) + ".py")
        assert path.is_file(), path
        value = json.loads(
            subprocess.check_output([sys.executable, str(script), *args])
        )

        def check(a, b):
            if isinstance(a, dict):
                assert a.keys() == b.keys()
                for k in a:
                    check(a[k], b[k])
            elif isinstance(a, list):
                for x, y in zip(a, b, strict=True):
                    check(x, y)
            elif isinstance(a, float):
                assert math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-13), (a, b)
            else:
                assert a == b

        check(value, load(path))
        print("verified", path)


if __name__ == "__main__":
    verify()
