import urllib.request as u, urllib.parse as p, json, re, datetime, pathlib, hashlib

d = pathlib.Path("delta/hub")
for name in ["Llama-Guard-3", "Qwen3Guard"]:
    url = "https://huggingface.co/api/models?" + p.urlencode(
        dict(search=name, limit=1000, full="true")
    )
    with u.urlopen(url, timeout=60) as r:
        data = r.read()
        (d / (name + ".raw")).write_bytes(data)
        info = dict(
            url=url,
            utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            server=r.headers.get("Date"),
            pagination=r.headers.get("Link"),
            sha256=hashlib.sha256(data).hexdigest(),
        )
        (d / (name + ".meta")).write_text(json.dumps(info))
        print(info, len(json.loads(data)))
