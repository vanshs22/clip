"""A pool of FREE HTTP proxies, tested against what actually matters (YouTube media), used only as a fallback when a direct download is refused (HTTP 403 / 429).
Honest limits, read before using:
  * free proxies are almost all datacenter IPs, not residential: YouTube blocks most of them too. Expect few survivors and short lifetimes (re-test before every use).
  * a proxy sees which hosts you contact and can drop or slow traffic. TLS still protects the content (yt-dlp verifies certificates; never use --no-check-certificate),
    but NEVER send your Google cookies through a free proxy: they are dropped from proxied attempts unless CLIPPER_COOKIES_VIA_PROXY=1 (then it is your risk).
  * so age-restricted / login-only videos cannot be fetched through the pool: use the PO-token route, a paid residential proxy (CLIPPER_PROXY), or download locally.
  * this tool tests and rotates proxies for the user's OWN downloads; respect each site's terms and the owner's permission to clip.
Scoring follows the user's checker (anonymity + speed) with one addition: a proxy only counts as GOOD when a real YouTube media range request succeeds through it."""
import json
import os
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

SOURCES = [
    "https://raw.githubusercontent.com/TheSpeedX/PROXY-List/master/http.txt",
    "https://raw.githubusercontent.com/proxmint/free-proxy-list/main/proxies/http.txt",
    "https://api.proxyscrape.com/v2/?request=displayproxies&protocol=http&timeout=10000&country=all&ssl=all&anonymity=all",
    "https://raw.githubusercontent.com/clarketm/proxy-list/master/proxy-list-raw.txt",
    "https://raw.githubusercontent.com/ShiftyTR/Proxy-List/master/http.txt",
]
HOSTPORT = re.compile(r"^(?:\d{1,3}\.){3}\d{1,3}:\d{2,5}$")
SUSPICIOUS = ("Via", "X-Forwarded-For", "X-Real-Ip", "Forwarded", "Client-Ip")
MAX_AGE_S = 3 * 3600      # a free proxy older than this is re-tested before use
TEST_VIDEO = os.environ.get("CLIPPER_PROXY_TEST_VIDEO", "https://www.youtube.com/watch?v=jNQXAC9IVRw")  # the first YouTube video: public, tiny, never age-gated


def pool_path():
    return Path(os.environ.get("CLIPPER_PROXY_POOL") or Path.home() / ".clipper" / "proxies.json")


def parse_list(text):
    """Lines like '1.2.3.4:8080' or 'http://1.2.3.4:8080' -> set of 'ip:port' (comments and malformed lines dropped, ports validated)."""
    out = set()
    for line in (text or "").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        line = line.split("://", 1)[1] if "://" in line else line
        line = line.split()[0].rstrip("/")
        if HOSTPORT.match(line) and all(0 <= int(x) <= 255 for x in line.split(":")[0].split(".")) and 0 < int(line.split(":")[1]) < 65536:
            out.add(line)
    return out


def scrape(sources=SOURCES, timeout=12, get=None):
    """-> (proxies, {source_host: count or error})."""
    import requests
    get = get or (lambda u: requests.get(u, timeout=timeout))
    found, report = set(), {}
    for u in sources:
        host = u.split("/")[2]
        try:
            r = get(u)
            if r.status_code == 200:
                p = parse_list(r.text)
                found |= p
                report[host] = len(p)
            else:
                report[host] = f"HTTP {r.status_code}"
        except Exception as e:
            report[host] = f"failed: {type(e).__name__}"
    return found, report


def score_basic(latency_ms, headers, origin):
    """The user's scoring: anonymity (Transparent 15 / Anonymous 40 / Elite 70) + speed (<400 ms 40 ... >=3500 ms 0). -> (anonymity, score)."""
    if "," in (origin or "") or any(h in (headers or {}) for h in SUSPICIOUS):
        anon, a = "Transparent", 15
    else:
        anon, a = "Elite", 70
    s = 40 if latency_ms < 400 else 30 if latency_ms < 900 else 20 if latency_ms < 1800 else 10 if latency_ms < 3500 else 0
    return anon, a + s


def check_basic(proxy, timeout=7, requests_get=None):
    """Cheap first test through httpbin. -> dict(proxy, latency, anonymity, score) or None."""
    import requests
    get = requests_get or requests.get
    px = {"http": f"http://{proxy}", "https": f"http://{proxy}"}
    try:
        t = time.time()
        r = get("http://httpbin.org/get", proxies=px, timeout=timeout, headers={"User-Agent": "Mozilla/5.0"})
        lat = round((time.time() - t) * 1000)
        if r.status_code != 200:
            return None
        d = r.json()
        anon, sc = score_basic(lat, d.get("headers", {}), d.get("origin", ""))
        return {"proxy": proxy, "latency": lat, "anonymity": anon, "score": sc}
    except Exception:
        return None


def check_youtube(proxy, video=TEST_VIDEO, timeout=60, runner=None, ytdlp=None):
    """The test that matters: ask yt-dlp (through THIS proxy, no cookies) for a media URL of a public video, then read 1 KB of it through the same proxy
    (googlevideo URLs are bound to the requesting IP, so the same proxy must fetch them). -> True only if bytes came back."""
    import requests
    ytdlp = ytdlp or ["yt-dlp"]
    run = runner or (lambda cmd, **k: subprocess.run(cmd, capture_output=True, text=True, **k))
    try:
        r = run([*ytdlp, "--no-warnings", "--proxy", f"http://{proxy}", "-f", "worst[height>=144]/worst", "--get-url", "--", video], timeout=timeout)
        url = (r.stdout or "").strip().splitlines()[0] if r.returncode == 0 and (r.stdout or "").strip() else None
        if not url:
            return False
        rr = requests.get(url, proxies={"http": f"http://{proxy}", "https": f"http://{proxy}"}, headers={"Range": "bytes=0-1023", "User-Agent": "Mozilla/5.0"}, timeout=20)
        return rr.status_code in (200, 206) and len(rr.content) > 100
    except Exception:
        return False


def build(proxies, workers=60, keep_basic=55, yt_top=40, log=print, basic=check_basic, yt=check_youtube):
    """Stage 1 (cheap, parallel): connectivity + anonymity + speed, keep score >= keep_basic. Stage 2 (expensive): the best `yt_top` must pass the YouTube media test.
    -> list of dicts sorted by score, each with checked_at and yt_ok."""
    stage1 = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for f in as_completed([ex.submit(basic, p) for p in proxies]):
            r = f.result()
            if r and r["score"] >= keep_basic:
                stage1.append(r)
    stage1.sort(key=lambda x: (-x["score"], x["latency"]))
    log(f"stage 1: {len(stage1)} of {len(proxies)} proxies work and score >= {keep_basic}")
    out = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(yt, r["proxy"]): r for r in stage1[:yt_top]}
        for f in as_completed(futs):
            r = futs[f]
            if f.result():
                out.append({**r, "yt_ok": True, "checked_at": int(time.time())})
    out.sort(key=lambda x: (-x["score"], x["latency"]))
    log(f"stage 2: {len(out)} proxies fetched real YouTube media")
    return out


def save(entries, path=None):
    p = Path(path or pool_path())
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"saved_at": int(time.time()), "proxies": entries}, indent=1))
    return p


def load(path=None, now=None, max_age=MAX_AGE_S):
    """-> proxies still fresh enough to try (re-test older ones with `clipper proxies --scan`)."""
    try:
        d = json.loads(Path(path or pool_path()).read_text())
    except (OSError, ValueError):
        return []
    now = now or time.time()
    return [e for e in d.get("proxies", []) if now - e.get("checked_at", 0) <= max_age]


def strip_cookies(cmd):
    """Remove --cookies FILE / --cookies-from-browser NAME from a yt-dlp command (free proxies must not carry a login)."""
    out, skip = [], False
    for a in cmd:
        if skip:
            skip = False
            continue
        if a in ("--cookies", "--cookies-from-browser"):
            skip = True
            continue
        out.append(a)
    return out


REFUSED = re.compile(r"HTTP Error (403|429)|Forbidden|Too Many Requests|confirm you.re not a bot", re.I)


def run_with_fallback(cmd, run, max_tries=6, pool=None, **kw):
    """Run a yt-dlp command directly; if it fails with a 403/429/bot-check, retry through the fresh pool proxies (best first), WITHOUT cookies unless CLIPPER_COOKIES_VIA_PROXY=1.
    `run` is util.run (or a fake). -> the last result."""
    r = run(cmd, **kw)
    if getattr(r, "returncode", 0) == 0 or not REFUSED.search(getattr(r, "stderr", "") or ""):
        return r
    pool = load() if pool is None else pool
    if not pool:
        return r
    c = cmd if os.environ.get("CLIPPER_COOKIES_VIA_PROXY") == "1" else strip_cookies(cmd)
    for e in pool[:max_tries]:
        i = next((k for k, a in enumerate(c) if str(a).startswith("-")), len(c))   # insert before the first option (the launcher may be several words: python -m yt_dlp)
        r2 = run([*c[:i], "--proxy", f"http://{e['proxy']}", *c[i:]], **kw)
        if getattr(r2, "returncode", 1) == 0:
            return r2
    return r


HOSTING = re.compile(r"amazon|aws|google|gcp|digitalocean|hetzner|ovh|contabo|linode|akamai|vultr|microsoft|azure|oracle|cloudflare|choopa|leaseweb|scaleway|m247|datacamp|colocrossing|hostinger|ionos|upcloud", re.I)


def _curl(args, runner, timeout=25):
    r = runner(["curl", "-sS", "-m", str(timeout), *args], timeout=timeout + 5)
    return r.returncode, (r.stdout or "").strip(), (r.stderr or "").strip()


def check_proxy_url(proxy, video=TEST_VIDEO, runner=None, ytdlp=None):
    """Step-by-step test of ONE proxy URL (http://, https://, socks5://, socks5h://) the way a download would use it; no cookies. -> [{"step", "ok", "detail"}], stops at the first failure.
    (1) the proxy carries HTTPS to youtube.com, (2) the exit IP and who owns it (a hosting company = no better than the VPS), (3) yt-dlp gets a media URL through it,
    (4) 1 KB of that media comes back through the same proxy (googlevideo URLs are bound to the requesting IP)."""
    run = runner or (lambda cmd, **k: subprocess.run(cmd, capture_output=True, text=True, **k))
    steps = []

    def add(step, ok, detail):
        steps.append({"step": step, "ok": ok, "detail": detail})
        return ok
    rc, out, err = _curl(["-x", proxy, "-o", "/dev/null", "-w", "%{http_code}", "https://www.youtube.com/generate_204"], run)
    if not add("proxy carries HTTPS to youtube.com", rc == 0 and out in ("204", "200"), f"HTTP {out}" if rc == 0 else (err.splitlines() or ["no answer"])[-1][:140]):
        return steps
    rc, ip, _ = _curl(["-x", proxy, "https://api.ipify.org"], run)
    rc0, ip0, _ = _curl(["https://api.ipify.org"], run)
    org = _curl(["-x", proxy, f"https://ipinfo.io/{ip}/org"], run)[1] if rc == 0 and ip else ""
    same = bool(ip and ip == ip0)
    host = bool(HOSTING.search(org))
    add("exit IP", rc == 0 and bool(ip) and not same, f"{ip or '?'} ({org or 'owner unknown'})" + (" = the VPS's own IP: the proxy is not being used" if same else "") +
        (" - a hosting company: YouTube treats it like the VPS" if host and not same else "") + (" - residential/ISP-looking" if ip and not host and not same else ""))
    if same:
        return steps
    ytdlp = ytdlp or ["yt-dlp"]
    r = run([*ytdlp, "--no-warnings", "--proxy", proxy, "-f", "worst[height>=144]/worst", "--get-url", "--", video], timeout=90)
    url = (r.stdout or "").strip().splitlines()[0] if r.returncode == 0 and (r.stdout or "").strip() else None
    if not add("yt-dlp gets a media URL through it", bool(url), "ok" if url else ((r.stderr or "").strip().splitlines() or ["no output"])[-1][:160]):
        return steps
    rc, out, err = _curl(["-x", proxy, "-r", "0-1023", "-o", "/dev/null", "-w", "%{http_code} %{size_download}", url], run)
    code, _, size = out.partition(" ")
    ok = rc == 0 and code in ("200", "206") and int(size or 0) > 100
    add("1 KB of video data comes back", ok, f"HTTP {code} {size} bytes" if rc == 0 else (err.splitlines() or ["failed"])[-1][:140])
    return steps


def tunnel_help(vps="USER@YOUR-VPS", port=1080):
    """The exact commands for a home/phone exit through an SSH reverse SOCKS tunnel (OpenSSH >= 7.6) or Tailscale."""
    return f"""HOME COMPUTER (stays on while clipping; Windows/Mac/Linux with OpenSSH):
  ssh -N -R 127.0.0.1:{port} -o ServerAliveInterval=30 -o ExitOnForwardFailure=yes {vps}
  # reconnects forever (Linux/Mac, pip/apt install autossh):
  autossh -M 0 -N -R 127.0.0.1:{port} -o ServerAliveInterval=30 -o ExitOnForwardFailure=yes {vps}
ON THE VPS:
  export CLIPPER_PROXY=socks5h://127.0.0.1:{port}
  clipper proxies --check          # must pass all four steps, and the exit IP must be your HOME IP
  clipper run URL --review --lite  # every yt-dlp call now exits through your home connection
TAILSCALE ALTERNATIVE: install Tailscale on the VPS and on your PC/phone, set the PC/phone as an exit node, then on the VPS: tailscale up --exit-node=<name>
  (this routes ALL VPS traffic through it, so prefer the SSH tunnel for just yt-dlp).
SECURITY: the tunnel listens on 127.0.0.1 only (never 0.0.0.0): anyone who can reach that port can use your home connection. The proxy is your own machine, so the cookies are safe to use with it.
"""
