"""YouTube PO tokens (proof of origin): web clients now need one for video data, and a datacenter IP without it gets HTTP 403 on the media even when metadata works.
Two supported ways (both documented by yt-dlp), neither needs an account:
  1. the `bgutil-ytdlp-pot-provider` plugin + its small server (auto-detected by yt-dlp at http://127.0.0.1:4416): pip install bgutil-ytdlp-pot-provider, then run the
     provider (docker run -d -p 4416:4416 brainicism/bgutil-ytdlp-pot-provider, or its Node server). yt-dlp then fetches tokens by itself.
  2. a token you generated yourself: CLIPPER_PO_TOKEN='web.gvs+TOKEN' (and CLIPPER_VISITOR_DATA) -> --extractor-args youtube:po_token=...;visitor_data=...
This module only builds arguments and reports status; it never generates or fetches tokens itself."""
import os
from pathlib import Path
import urllib.request

PROVIDER_URL = os.environ.get("CLIPPER_POT_URL", "http://127.0.0.1:4416")


def extractor_args(env=None):
    """-> list of yt-dlp args for a manually supplied token (empty when none is set)."""
    env = os.environ if env is None else env
    tok = (env.get("CLIPPER_PO_TOKEN") or "").strip()
    if not tok:
        return []
    parts = [f"po_token={tok}"]
    if env.get("CLIPPER_VISITOR_DATA"):
        parts.append(f"visitor_data={env['CLIPPER_VISITOR_DATA'].strip()}")
    return ["--extractor-args", "youtube:" + ";".join(parts)]


def plugin_installed():
    try:
        import importlib.metadata as md
        md.version("bgutil-ytdlp-pot-provider")
        return True
    except Exception:
        return False


def provider_up(url=None, timeout=3):
    try:
        with urllib.request.urlopen((url or PROVIDER_URL).rstrip("/") + "/ping", timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


SERVER_DIR = Path(__file__).resolve().parent.parent / "potoken_server"


def start(port=4416, wait=25):
    """Start our loopback provider (potoken_server/server.mjs, Node 20+) if nothing answers on `port`; installs its two pinned npm packages with --ignore-scripts first.
    -> (ok, message). The server binds 127.0.0.1 only and never sees cookies."""
    import shutil
    import subprocess
    import time
    url = f"http://127.0.0.1:{port}"
    if provider_up(url):
        return True, f"already running at {url}"
    if not shutil.which("node") or not shutil.which("npm"):
        return False, "node/npm not found (Node 20+ needed)"
    if not (SERVER_DIR / "node_modules").is_dir():
        r = subprocess.run(["npm", "ci", "--ignore-scripts", "--no-audit", "--no-fund"], cwd=SERVER_DIR, capture_output=True, text=True, timeout=300)
        if r.returncode:
            return False, "npm ci failed: " + (r.stderr or r.stdout)[-200:]
    env = {**os.environ, "NODE_USE_ENV_PROXY": "1", "POT_PORT": str(port)}  # so the server's fetch() honours the sandbox/HTTPS proxy
    subprocess.Popen(["node", "server.mjs", str(port)], cwd=SERVER_DIR, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    for _ in range(wait):
        time.sleep(1)
        if provider_up(url):
            return True, f"started at {url}"
    return False, "provider did not answer /ping in time"


def status():
    """-> {"manual_token": bool, "plugin": bool, "provider_server": bool, "ready": bool, "next": [steps]}."""
    manual, plug, srv = bool(extractor_args()), plugin_installed(), provider_up()
    nxt = []
    if not manual and not (plug and srv):
        if not plug:
            nxt.append("pip install -U bgutil-ytdlp-pot-provider")
        if not srv:
            nxt.append("start the bundled provider: clipper po-token --start   (or: docker run -d -p 4416:4416 brainicism/bgutil-ytdlp-pot-provider)")
        nxt.append("or set CLIPPER_PO_TOKEN='web.gvs+<token>' and CLIPPER_VISITOR_DATA=<visitor data> from a browser session you control")
    return {"manual_token": manual, "plugin": plug, "provider_server": srv, "ready": manual or (plug and srv), "next": nxt}
