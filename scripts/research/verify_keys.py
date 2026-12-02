"""Re-fetch every answer-key source and check its verbatim quote is on the page (independent of the
research agents' own claims). Prints per-source status; writes benchmarks/keys/verify_report.json."""
import json, re, sys, glob, html
from concurrent.futures import ThreadPoolExecutor
import httpx
sys.path.insert(0, "scripts/research")
from web import UA, SEC_UA, to_text

def norm(s):
    s = html.unescape(s or "").replace(" ", " ").replace("’", "'").replace("‘", "'")
    s = s.replace("“", '"').replace("”", '"').replace("–", "-").replace("—", "-")
    return re.sub(r"\s+", " ", s).strip().lower()

def srcs(k):
    out = [(k["id"], s) for s in k.get("sources", [])]
    for i, r in enumerate(k.get("rows") or []):
        out += [(f'{k["id"]}/row{i}', s) for s in r.get("sources", [])]
    return out

keys = [k for f in sorted(glob.glob("benchmarks/keys/part_*.json")) for k in json.load(open(f))]
jobs = [x for k in keys for x in srcs(k)]
cache = {}
def get(url):
    if url not in cache:
        try:
            r = httpx.get(url, headers=SEC_UA if "sec.gov" in url else UA, timeout=45, follow_redirects=True)
            cache[url] = (r.status_code, norm(to_text(r.text)) + " " + norm(r.text))
        except Exception as e:
            cache[url] = (f"ERR {type(e).__name__}", "")
    return cache[url]

def check(job):
    kid, s = job
    status, text = get(s["url"])
    q = norm(s.get("quote", ""))
    # tolerate quotes the agent trimmed with ellipses: every fragment must be present
    frags = [f.strip() for f in re.split(r"\.\.\.|…", q) if len(f.strip()) > 8]
    found = bool(frags) and all(f in text for f in frags)
    return kid, s["url"], status, found
with ThreadPoolExecutor(8) as ex:
    res = list(ex.map(check, jobs))
ok = sum(r[3] for r in res)
print(f"{len(keys)} keys, {len(res)} sources; quote found on page: {ok}/{len(res)}")
for kid, url, st, found in res:
    if not found:
        print(f"  NOT FOUND  {kid:<9} [{st}] {url[:100]}")
json.dump([dict(id=a, url=b, status=str(c), found=d) for a, b, c, d in res], open("benchmarks/keys/verify_report.json", "w"), indent=1)
