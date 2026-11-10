"""Independent host-memory sampler for TPU sessions (Gate C memory-fix verification).

Every --every s: MemAvailable/MemTotal, swap, count + RSS and PSS of the parent process(es) matching --match and of all
their descendants (DataLoader workers, metric pools). PSS (proportional set size, /proc/<pid>/smaps_rollup) splits shared
pages between processes, so parent+children PSS does not double-count copy-on-write memory the way RSS does. TPU device memory is logged by the trainer itself (xm.get_memory_info);
this sampler is deliberately independent of the trainer so it still records if the trainer stalls or is killed.
Writes CSV; copies it to --sync every --sync_every s.  python mem_monitor.py --out ~/mem.csv --sync /mnt/group/runs/gate_c
"""
import argparse
import os
import shutil
import time


def meminfo():
    d = {}
    for line in open("/proc/meminfo"):
        k, v = line.split(":")
        d[k] = int(v.split()[0]) / 1e6  # kB -> GB
    return d


def procs():
    out = {}
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            cmd = open(f"/proc/{pid}/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="ignore")
            st = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()
            rss = int(st[21]) * os.sysconf("SC_PAGE_SIZE") / 1e9
            out[int(pid)] = (int(st[1]), cmd, rss)
        except (OSError, IndexError, ValueError):
            pass
    return out


def pss_gb(pid):
    try:
        for line in open(f"/proc/{pid}/smaps_rollup"):
            if line.startswith("Pss:"):
                return int(line.split()[1]) / 1e6
    except (OSError, ValueError, IndexError):
        pass
    return 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--sync", default=None)
    ap.add_argument("--match", default="train_ldm.py,evaluate.py,bench_latency.py")
    ap.add_argument("--every", type=float, default=60)
    ap.add_argument("--sync_every", type=float, default=600)
    a = ap.parse_args()
    keys = a.match.split(",")
    new = not os.path.exists(a.out)
    f = open(a.out, "a")
    if new:
        f.write("utc,mem_total_GB,mem_avail_GB,swap_used_GB,job,parents,children,rss_parent_GB,rss_children_GB,python_procs_total,"
                "pss_parent_GB,pss_children_GB\n")
    last_sync = 0
    while True:
        m, p = meminfo(), procs()
        kids = {}
        for pid, (pp, _, _) in p.items():
            kids.setdefault(pp, []).append(pid)

        def desc(pid):
            s, st = [], list(kids.get(pid, []))
            while st:
                c = st.pop()
                s.append(c)
                st += kids.get(c, [])
            return s
        job, par, ch, rp, rc = "none", [], set(), 0.0, 0.0
        for k in keys:
            hit = {pid for pid, (_, cmd, _) in p.items() if k in cmd and "python" in cmd and "mem_monitor" not in cmd}
            par = [pid for pid in hit if p[pid][0] not in hit]  # forked workers share the cmdline -> children
            if par:
                job = k
                break
        for pid in par:
            rp += p[pid][2]
            ch.update(desc(pid))
        rc = sum(p[c][2] for c in ch if c in p)
        npy = sum(1 for _, cmd, _ in p.values() if "python" in cmd)
        pp_, pc_ = sum(pss_gb(x) for x in par), sum(pss_gb(c) for c in ch if c in p)
        f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())},{m['MemTotal']:.2f},{m['MemAvailable']:.2f},"
                f"{m['SwapTotal'] - m['SwapFree']:.2f},{job},{len(par)},{len(ch)},{rp:.2f},{rc:.2f},{npy},{pp_:.2f},{pc_:.2f}\n")
        f.flush()
        if a.sync and time.time() - last_sync > a.sync_every:
            try:
                os.makedirs(a.sync, exist_ok=True)
                shutil.copyfile(a.out, os.path.join(a.sync, os.path.basename(a.out)))
                last_sync = time.time()
            except OSError:
                pass
        time.sleep(a.every)


if __name__ == "__main__":
    main()
