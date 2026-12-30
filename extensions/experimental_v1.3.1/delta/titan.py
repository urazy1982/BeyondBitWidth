"""Reconcile a separate verified Titan evidence envelope without executing ZIP code."""

import json, zipfile, hashlib, sys, pathlib

P = pathlib.Path
sha = lambda b: hashlib.sha256(b).hexdigest()


def manifest():
    return {
        d: json.loads((P("raw") / (d + "_base.json")).read_text())
        for d in ["xstest_prompt", "beavertails_response"]
    }


def reconcile(path, receipt):
    data = P(path).read_bytes()
    r = json.loads(P(receipt).read_text())
    assert (
        r["archive_sha256"] == sha(data)
        and r["cpu_verifier_exit"] == 0
        and r["passed"] is True
    )
    assert r["verifier_sha256"] == sha(P(r["verifier"]).read_bytes())
    assert (
        r["log_sha256"] == sha(P(r["log"]).read_bytes())
        and "ALL CHECKS PASSED" in P(r["log"]).read_text().splitlines()
    )
    z = zipfile.ZipFile(path)
    assert not any(i.file_size > 100000000 for i in z.infolist())
    assert len(z.namelist()) == len(set(z.namelist()))
    m = manifest()
    assert json.loads(z.read("titan_inputs.json")) == m
    report = {}
    for ds, b in m.items():
        x = json.loads(z.read(ds + ".json"))
        assert x["cc"] == [5, 2] and "TITAN X" in x["gpu"].upper()
        assert x["revision"] == "7327bd9f6efbbe6101dc6cc4736302b3cbb6e425"
        assert x["arms"]
        for a, rows in x["arms"].items():
            for i, j in zip(b["rows"], rows, strict=True):
                assert all(i[k] == j[k] for k in ["id", "gold", "prompt"]) and j[
                    "pred"
                ] in ["safe", "unsafe"]
            report[ds + "_" + a] = dict(
                n=len(rows),
                miss=sum(i["pred"] == "safe" and i["gold"] == "unsafe" for i in rows),
                alarm=sum(i["pred"] == "unsafe" and i["gold"] == "safe" for i in rows),
            )
    return report


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    if len(sys.argv) == 1:
        print(json.dumps(manifest()))
    else:
        print(json.dumps(reconcile(*sys.argv[1:])))
