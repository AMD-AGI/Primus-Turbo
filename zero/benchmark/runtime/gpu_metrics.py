###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Clocks and power of every GPU from amdgpu's gpu_metrics (format 1.9, a self-describing attribute list; see
DECLARE_SMU_METRICS_CLASS in the driver's smu_cmn.h). Runs on the host. Under a GEMM load hwmon's power1_input
fails to read, and freq1_input is one clock for the whole GPU; gpu_metrics has the clock of every XCD, the
socket power and the PPT-limit residency.

    gpu_metrics.py show [card17]                 one snapshot of every attribute
    gpu_metrics.py sample <out.jsonl> <seconds>  every 20 ms, the fields below of every GPU, one JSON line each
    gpu_metrics.py phases <phases> <out.jsonl>   per PHASE line (overlap_phases.py) and GPU, over the middle of
                                                 the phase: actual GFXCLK (mean over the XCDs), socket power,
                                                 PPT-limit residency, UMC activity

Attribute names come from the enum in the driver's kgd_pp_interface.h (``--header``; default: the installed
amdgpu-dkms source).
"""

import argparse
import glob
import json
import re
import struct
import sys
import time

FMT = ["B", "b", "H", "h", "I", "i", "Q", "q"]
KEEP = (
    "CURR_SOCKET_POWER",
    "ENERGY_ACCUMULATOR",
    "ACCUMULATION_COUNTER",
    "PPT_RESIDENCY_ACC",
    "SOCKET_THM_RESIDENCY_ACC",
    "AVERAGE_GFX_ACTIVITY",
    "AVERAGE_UMC_ACTIVITY",
    "MEM_ACTIVITY_ACC",
    "TEMPERATURE_HOTSPOT",
    "CURRENT_UCLK",
    "CURRENT_SOCCLK",
    "XGMI_READ_BANDWIDTH_ACC",
    "XGMI_WRITE_BANDWIDTH_ACC",
    "FIRMWARE_TIMESTAMP",
)
SUM = (
    "GFX_BELOW_HOST_LIMIT_PPT_ACC",
    "GFX_BELOW_HOST_LIMIT_THM_ACC",
    "GFX_BELOW_HOST_LIMIT_TOTAL_ACC",
    "GFX_BUSY_ACC",
)


def attr_names(header):
    src = open(header).read()
    enum = re.search(r"enum amdgpu_metrics_attr_id \{(.*?)\};", src, re.S).group(1)
    return [
        m.replace("AMDGPU_METRICS_ATTR_ID_", "") for m in re.findall(r"(AMDGPU_METRICS_ATTR_ID_\w+)", enum)
    ]


def parse(raw, names):
    size, frev, crev, count = struct.unpack_from("<HBBi", raw, 0)
    assert (frev, crev) == (1, 9), f"gpu_metrics {frev}.{crev}, not 1.9"
    off, out = 8, {}
    for _ in range(count):
        (enc,) = struct.unpack_from("<Q", raw, off)
        off += 8
        typ, aid, n = (enc >> 20) & 0xF, (enc >> 10) & 0x3FF, enc & 0x3FF
        f = FMT[typ]
        vals = struct.unpack_from("<%d%s" % (n, f), raw, off)
        off += n * struct.calcsize(f)
        out[names[aid]] = vals if n > 1 else vals[0]
    assert off == size, (off, size)
    return out


def cards():
    return sorted(c for c in glob.glob("/sys/class/drm/card*/device") if glob.glob(c + "/pp_dpm_sclk"))


def sample(out_path, seconds, names):
    devs = cards()
    end = time.time() + seconds
    with open(out_path, "w") as out:
        while time.time() < end:
            t = time.time()
            row = {"t": t, "cards": []}
            for c in devs:
                m = parse(open(c + "/gpu_metrics", "rb").read(), names)
                d = {k: m[k] for k in KEEP}
                d.update({k: sum(m[k]) for k in SUM})
                d["GFXCLK"] = sum(m["CURRENT_GFXCLK"]) / len(m["CURRENT_GFXCLK"])
                row["cards"].append(d)
            row["read_s"] = time.time() - t
            print(json.dumps(row), file=out, flush=True)
            time.sleep(0.02)


def phases(phases_path, samples_path):
    ph = [line.split() for line in open(phases_path) if line.startswith("PHASE")]
    rows = [json.loads(line) for line in open(samples_path)]
    print("samples", len(rows), "slowest read round", round(max(r["read_s"] for r in rows) * 1e3, 1), "ms")
    for p in ph:
        name, t0, t1 = p[1], float(p[2]), float(p[3])
        span = t1 - t0
        sel = [r for r in rows if t0 + 0.2 * span <= r["t"] <= t1 - 0.05 * span]
        print(f"{name:<10} n={len(sel):3d}")
        for c in range(len(sel[0]["cards"])):
            s = [r["cards"][c] for r in sel]
            a, b = s[0], s[-1]
            dacc = b["ACCUMULATION_COUNTER"] - a["ACCUMULATION_COUNTER"]
            clk = sum(x["GFXCLK"] for x in s) / len(s)
            pw = sum(x["CURR_SOCKET_POWER"] for x in s) / len(s)
            ppt = (b["PPT_RESIDENCY_ACC"] - a["PPT_RESIDENCY_ACC"]) / dacc if dacc else -1
            umc = sum(x["AVERAGE_UMC_ACTIVITY"] for x in s) / len(s)
            print(f"   gpu{c}: clk {clk:5.0f} MHz  power {pw:5.0f} W  ppt {ppt:4.2f}  umc {umc:3.0f}%")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--header", default=None, help="kgd_pp_interface.h of the running amdgpu")
    p.add_argument("cmd", choices=["show", "sample", "phases"])
    p.add_argument("args", nargs="*")
    a = p.parse_args()
    if a.cmd == "phases":
        phases(*a.args)
        return
    header = a.header or sorted(glob.glob("/usr/src/amdgpu-*/amd/include/kgd_pp_interface.h"))[-1]
    names = attr_names(header)
    if a.cmd == "show":
        card = a.args[0] if a.args else cards()[0].split("/")[4]
        for k, v in parse(open(f"/sys/class/drm/{card}/device/gpu_metrics", "rb").read(), names).items():
            print(k, v)
    else:
        sample(a.args[0], float(a.args[1]), names)


if __name__ == "__main__":
    sys.exit(main())
