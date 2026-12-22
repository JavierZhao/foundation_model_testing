#!/usr/bin/env python3
"""Hourly health check of the COLLIDE-2V jobs on NRP: prints findings as JSON, one per problem.

    python scripts/health_check.py [--state ~/.cache/collide2v/health_state.json]

Each finding has a kind, the job (if any), details, and `new` (false if the same finding was in the last
run, so a caller can repair or report only what changed). Kinds:
  job_failed         a Job failed or has failed pods; `log_tail` holds the end of its PVC log
  stuck_pending      a pod pending longer than --pending-min minutes, with the scheduler's reason
  training_stalled   a running train Job whose progress file has not moved for --stall-min minutes
  a100_over_cap      an owner with more pending/running A100s than the agreed share
  status_page_stale  the status page has not been regenerated for 20 minutes
  status_cron_failed the status CronJob's last run failed
  pvc_nearly_full    the data PVC is over --pvc-pct percent full
Reads the cluster with kubectl and the PVC through the public file server (read-only).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

BASE = "https://collide2v-data.nrp-nautilus.io"


def kget(kind, selector):
    out = subprocess.check_output(["kubectl", "get", kind, "-l", selector, "-o", "json"], timeout=90)
    return json.loads(out)["items"]


def fetch(path, tail=None):
    req = urllib.request.Request(BASE + path, headers={"Range": f"bytes=-{tail}"} if tail else {})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.read().decode("utf-8", "replace")
    except (urllib.error.URLError, TimeoutError):
        return None


def ts(s):
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00")) if s else None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--state", default=str(Path.home() / ".cache/collide2v/health_state.json"))
    ap.add_argument("--pending-min", type=int, default=60)
    ap.add_argument("--stall-min", type=int, default=90)
    ap.add_argument("--pvc-pct", type=float, default=85)
    ap.add_argument("--a100-cap", type=int, default=4)
    a = ap.parse_args(argv)
    now = dt.datetime.now(dt.timezone.utc)
    findings = []
    jobs, pods = kget("jobs", "app=collide2v"), kget("pods", "app=collide2v")
    by_job = {}
    for p in pods:
        by_job.setdefault((p["metadata"].get("labels") or {}).get("job-name"), []).append(p)

    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from k8s_jobs import a100_in_use  # noqa: E402
    from status_page import pod_reason, summarise_job  # noqa: E402

    for j in jobs:
        s = summarise_job(j, pods)
        name = s["name"]
        if s["state"] == "failed" or s["failed_pods"]:
            idx = ""
            failed_idx = (j.get("status", {}).get("failedIndexes") or "").split(",")[0]
            if failed_idx:
                idx = f"-{failed_idx.split('-')[0]}"
            log = fetch(f"/logs/jobs/{name}{idx}.log", tail=3000)
            findings.append({"kind": "job_failed", "job": name, "state": s["state"], "stage": s["stage"],
                             "owner": s["owner"], "failed_pods": s["failed_pods"], "reasons": s["reasons"],
                             "commit": s["commit"], "log_tail": (log or "")[-1500:]})
        for p in by_job.get(name, []):
            if p.get("status", {}).get("phase") == "Pending":
                age = (now - ts(p["metadata"]["creationTimestamp"])).total_seconds() / 60
                if age > a.pending_min:
                    findings.append({"kind": "stuck_pending", "job": name, "owner": s["owner"],
                                     "minutes": int(age), "reason": pod_reason(p) or "pending"})
                    break
        if s["stage"] == "train" and s["state"] == "running":
            rec = fetch(f"/status/runs/{name}.json")
            upd = None
            if rec:
                try:
                    upd = ts(json.loads(rec).get("updated"))
                except ValueError:
                    pass
            started = ts(s.get("start"))
            ref = upd or started
            if ref and (now - ref).total_seconds() / 60 > a.stall_min:
                findings.append({"kind": "training_stalled", "job": name, "owner": s["owner"],
                                 "minutes_since_update": int((now - ref).total_seconds() / 60),
                                 "progress_file": bool(rec)})

    owners = {(p["metadata"].get("labels") or {}).get("owner") for p in pods} - {None}
    for o in sorted(owners):
        n = a100_in_use(pods, o)
        if n > a.a100_cap:
            findings.append({"kind": "a100_over_cap", "owner": o, "a100": n, "cap": a.a100_cap})

    page = fetch("/status/")
    m = re.search(r"updated (\d{4}-\d\d-\d\d \d\d:\d\d) UTC", page or "")
    age = (now - dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M").replace(tzinfo=dt.timezone.utc)
           ).total_seconds() / 60 if m else None
    if age is None or age > 20:
        findings.append({"kind": "status_page_stale", "minutes": None if age is None else int(age)})
    sj = kget("jobs", "app=collide2v-status")
    if sj:
        last = max(sj, key=lambda x: x["metadata"]["creationTimestamp"])
        if any(c.get("type") == "Failed" and c.get("status") == "True"
               for c in last.get("status", {}).get("conditions", []) or []):
            findings.append({"kind": "status_cron_failed", "job": last["metadata"]["name"]})
    pm = re.search(r"<b>([\d.]+) TB</b><span>of ([\d.]+) TB", page or "")
    if pm and float(pm.group(2)) and 100 * float(pm.group(1)) / float(pm.group(2)) > a.pvc_pct:
        findings.append({"kind": "pvc_nearly_full", "used_tb": float(pm.group(1)), "size_tb": float(pm.group(2))})

    state_path = Path(a.state).expanduser()
    try:
        seen = set(json.loads(state_path.read_text()))
    except (OSError, ValueError):
        seen = set()
    keys = []
    for f in findings:
        k = f"{f['kind']}:{f.get('job') or f.get('owner') or ''}"
        f["new"] = k not in seen
        keys.append(k)
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(keys))
    print(json.dumps({"checked": now.isoformat(timespec="seconds"), "jobs": len(jobs), "findings": findings},
                     indent=1))


if __name__ == "__main__":
    main()
