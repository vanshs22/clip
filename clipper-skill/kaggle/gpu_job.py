"""Render (and optionally re-transcribe) ONE clip on a Kaggle GPU, driven from here with the Kaggle CLI.
    python kaggle/gpu_job.py JOB CLIP [--retranscribe hi] [--user NAME] [--poll 20]
Stages a private dataset (the clip's source window, a mini job directory, the clipper code), pushes a private GPU kernel, waits, downloads the result into
JOB/renders/. SECURITY: needs KAGGLE_API_TOKEN (or ~/.kaggle credentials) in the ENVIRONMENT only. It never reads or sends YouTube cookies, the token, or any
file outside the staged folder; stage() refuses a folder that contains a cookie/token-looking string. The kernel downloads nothing from YouTube."""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
SECRET = re.compile(r"(KGAT_[0-9a-f]{8,}|__Secure-[13]PSID|SAPISID|LOGIN_INFO|Netscape HTTP Cookie File|\bSIDCC\b)")
PAD = 3.0
KERNEL = '''import json, os, shutil, subprocess, sys, time, zipfile
from pathlib import Path
T0 = time.time()
IN = next(p for p in Path("/kaggle/input").iterdir() if (p / "code.zip").exists())
W = Path("/kaggle/working"); OUT = W / "out"; OUT.mkdir(exist_ok=True)
LOG = []
def sh(cmd, **kw):
    t = time.time(); r = subprocess.run(cmd, shell=True, capture_output=True, text=True, **kw)
    LOG.append({"cmd": cmd[:160], "rc": r.returncode, "s": round(time.time() - t, 1), "tail": (r.stdout + r.stderr)[-400:]}); return r
sh("nvidia-smi --query-gpu=name,memory.total --format=csv"); sh("ffmpeg -hide_banner -encoders 2>/dev/null | grep -i nvenc")
zipfile.ZipFile(IN / "code.zip").extractall(W / "code")
sh("pip install -q numpy pillow opencv-python-headless faster-whisper 2>&1 | tail -2")
jobs = W / "jobs"; shutil.copytree(IN / "minijob", jobs / "job")
meta = json.loads((IN / "stage.json").read_text())
sj = json.loads((jobs / "job" / "source.json").read_text()); sj["path"] = str(IN / "win.mp4"); (jobs / "job" / "source.json").write_text(json.dumps(sj))
env = f"cd {W/'code'} && CLIPPER_JOBS={jobs} CLIPPER_DEVICE=cuda "
if meta.get("retranscribe"):
    sh(env + f"python -m clipper retranscribe job {meta['clip']} --model large-v3 --language {meta['retranscribe']}")
LOG.append({"phase": "render_start", "s": round(time.time() - T0, 1)})
sh(env + "python -m clipper render job --no-draft")
for f in (jobs / "job" / "renders").glob("*.mp4"):
    if "_draft" not in f.name: shutil.copy(f, OUT / f.name)
shutil.copy(jobs / "job" / "transcript.json", OUT / "transcript.json"); shutil.copy(jobs / "job" / "plan.json", OUT / "plan.json")
(OUT / "log.json").write_text(json.dumps({"total_s": round(time.time() - T0, 1), "steps": LOG}, indent=1))
'''


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def window(plan_clip):
    """Source window [t0, t1] around the clip, including a cold-open teaser and skips that live inside it."""
    a, b = plan_clip["final_start"], plan_clip["final_end"]
    return max(0.0, a - PAD), b + PAD


def shift_clip(c, t0):
    """The clip with every SOURCE-time field moved onto the window's clock (window starts at source t0)."""
    c = json.loads(json.dumps(c))
    for k in ("final_start", "final_end", "core_start", "core_end", "peak"):
        if c.get(k) is not None:
            c[k] = round(c[k] - t0, 3)
    for k in ("cold_open",):
        if c.get(k):
            c[k] = {"a": round(c[k]["a"] - t0, 3), "b": round(c[k]["b"] - t0, 3)}
    if c.get("skips"):
        c["skips"] = [{"a": round(s["a"] - t0, 3), "b": round(s["b"] - t0, 3)} for s in c["skips"]]
    if c.get("cues"):
        c["cues"] = [{**q, "s": round(q["s"] - t0, 3), "e": round(q["e"] - t0, 3)} for q in c["cues"]]
    return c


def stage(job_dir, cid, out, retranscribe=None):
    """Build the dataset folder `out`: win.mp4, minijob/, code.zip, stage.json. -> out."""
    from clipper.util import jload, jsave, probe
    job_dir, out = Path(job_dir), Path(out)
    shutil.rmtree(out, ignore_errors=True)
    (out / "minijob").mkdir(parents=True)
    plan, tr = jload(job_dir / "plan.json"), jload(job_dir / "transcript.json")
    src = jload(job_dir / "source.json")
    c = next(c for c in plan["clips"] if c["id"] == cid)
    t0, t1 = window(c)
    win = out / "win.mp4"
    r = run(["ffmpeg", "-y", "-v", "error", "-ss", f"{t0:.3f}", "-i", src["path"], "-t", f"{t1 - t0:.3f}", "-c", "copy", "-avoid_negative_ts", "make_zero", str(win)])
    if r.returncode or not win.exists():
        raise SystemExit("could not cut the source window: " + r.stderr[-200:])
    words = [{**w, "s": round(w["s"] - t0, 3), "e": round(w["e"] - t0, 3)} for w in tr["words"] if t0 - 1 <= w["s"] <= t1 + 1]
    mini = out / "minijob"
    for f in ("job.json", "stages.json", "speakers.json"):
        if (job_dir / f).exists():
            shutil.copy(job_dir / f, mini / f)
    cuts = [round(x - t0, 3) for x in ((jload(job_dir / "signals.json") or {}).get("cuts", [])) if t0 <= x <= t1]
    jsave(mini / "source.json", {**src, "path": "WIN", "info": probe(str(win)), "sections": None})
    jsave(mini / "transcript.json", {**tr, "words": words})
    jsave(mini / "plan.json", {**plan, "clips": [shift_clip(c, t0)]})
    jsave(mini / "signals.json", {"cuts": cuts})
    (out / "stage.json").write_text(json.dumps({"clip": cid, "t0": t0, "t1": t1, "retranscribe": retranscribe}))
    with zipfile.ZipFile(out / "code.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for p in (ROOT / "clipper").rglob("*"):
            if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc":
                z.write(p, p.relative_to(ROOT))
    (out / "run_kernel.py").write_text(KERNEL)
    for p in out.rglob("*"):  # nothing secret may ride along: scan every small text file
        if p.is_file() and p.stat().st_size < 5_000_000 and p.suffix in (".json", ".py", ".txt"):
            if SECRET.search(p.read_text(errors="ignore")):
                raise SystemExit(f"refusing to upload: {p.name} contains a cookie/token-looking string")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job"), ap.add_argument("clip", type=int)
    ap.add_argument("--retranscribe", help="language code (e.g. hi): re-time/transcribe with large-v3 on the GPU first")
    ap.add_argument("--user", help="Kaggle username (default: from `kaggle config view`)")
    ap.add_argument("--poll", type=int, default=20)
    ap.add_argument("--stage-only", action="store_true")
    a = ap.parse_args()
    jobs = Path(os.environ.get("CLIPPER_JOBS", Path.home() / ".clipper" / "jobs"))
    job_dir = Path(a.job) if Path(a.job).is_dir() else jobs / a.job
    work = Path(os.environ.get("TMPDIR", "/tmp")) / f"kg_stage_{job_dir.name}_{a.clip}"
    t_start = time.time()
    stage(job_dir, a.clip, work / "ds", a.retranscribe)
    if a.stage_only:
        print("staged:", work / "ds")
        return
    user = a.user or (re.search(r"username[=:\s]+(\S+)", run(["kaggle", "config", "view"]).stdout) or [None, None])[1]
    if not user:
        raise SystemExit("could not read the Kaggle username: pass --user")
    ds_slug, k_slug = "clipper-gpu-stage", "clipper-gpu-render"
    (work / "ds" / "dataset-metadata.json").write_text(json.dumps({"title": "clipper gpu stage", "id": f"{user}/{ds_slug}", "licenses": [{"name": "CC0-1.0"}]}))
    r = run(["kaggle", "datasets", "version", "-p", str(work / "ds"), "-m", "stage", "--dir-mode", "zip"])
    if r.returncode or "ref" in (r.stderr or "").lower() and "not found" in (r.stderr or "").lower():
        r = run(["kaggle", "datasets", "create", "-p", str(work / "ds"), "--dir-mode", "zip"])
    print("dataset:", (r.stdout + r.stderr).strip().splitlines()[-1][:160])
    if r.returncode:
        raise SystemExit("dataset upload failed")
    t_up = time.time() - t_start
    kd = work / "kernel"
    shutil.rmtree(kd, ignore_errors=True)
    kd.mkdir(parents=True)
    shutil.copy(work / "ds" / "run_kernel.py", kd / "run_kernel.py")
    (kd / "kernel-metadata.json").write_text(json.dumps({"id": f"{user}/{k_slug}", "title": "clipper gpu render", "code_file": "run_kernel.py", "language": "python", "kernel_type": "script",
                                                         "is_private": True, "enable_gpu": True, "enable_internet": True, "dataset_sources": [f"{user}/{ds_slug}"]}))
    r = run(["kaggle", "kernels", "push", "-p", str(kd)])
    msg = (r.stdout + r.stderr).strip()
    print("kernel:", (msg.splitlines() or [""])[-1][:200])
    if r.returncode or re.search(r"error|maximum|not found|denied", msg, re.I):  # the CLI exits 0 on some push errors (e.g. "Maximum batch GPU session count of 2 reached")
        raise SystemExit("kernel push failed: " + msg[-200:] + "\nOpen kaggle.com/code > Your Work and stop running GPU sessions, then run again (I never stop your sessions).")
    t_push = time.time()
    status = ""
    while time.time() - t_push < 3000:
        time.sleep(a.poll)
        status = run(["kaggle", "kernels", "status", f"{user}/{k_slug}"]).stdout.strip()
        print(f"[{int(time.time() - t_push)}s] {status[-80:]}", flush=True)
        if re.search(r"complete|error|cancel", status, re.I):
            break
    out = work / "out"
    shutil.rmtree(out, ignore_errors=True)
    r = run(["kaggle", "kernels", "output", f"{user}/{k_slug}", "-p", str(out)])
    got = sorted(out.glob("*.mp4"))
    print(f"status: {status[-60:]}  files: {[p.name for p in got]}  upload {t_up:.0f}s, total {time.time() - t_start:.0f}s")
    if (out / "log.json").exists():
        lg = json.loads((out / "log.json").read_text())
        print("kernel total", lg["total_s"], "s;", [(s.get("cmd", s.get("phase"))[:40], s.get("s")) for s in lg["steps"]])
    for p in got:
        dst = job_dir / "renders" / f"gpu_{p.name}"
        dst.parent.mkdir(exist_ok=True)
        shutil.copy(p, dst)
        print("result:", dst)


if __name__ == "__main__":
    main()
