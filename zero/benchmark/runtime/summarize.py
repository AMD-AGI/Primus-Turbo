###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Markdown tables of a run_first_batch.sh results.jsonl (the tables of zero/docs/runtime/04).

python3 summarize.py <results.jsonl>
"""

import collections
import json
import statistics
import sys


def load(path):
    rows = collections.defaultdict(list)
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith("RESULT "):
                r = json.loads(line[7:])
                rows[r["exp"]].append(r)
    return rows


def table(head, body):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in body]
    return "\n".join(out)


def main():
    rows = load(sys.argv[1])
    print("### calib / condexe / qcost\n")
    for r in rows["calib"]:
        print(
            f"- doorbell → first packet {r['db_to_ts_us_median']} µs (min {r['db_to_ts_us_min']}); "
            f"engine timestamp / CU wall clock rate {r['rate_ratio_ts_over_wall']}"
        )
    for r in rows["condexe"]:
        print(
            f"- COND_EXE word={r['word']}: guarded packet ran {r['guarded_ts_written']}, next ran {r['next_ts_written']}"
        )
    for r in rows["qcost"]:
        print(
            f"- {r['queues']} queues: create {r['create_us_per_queue']:.0f} µs/queue, destroy {r['destroy_us_per_queue']:.0f} µs/queue"
        )

    print("\n### E01 bw (engine timestamps)\n")
    print(
        table(
            ["dst", "engines", "queues", "ring", "aggregate GB/s", "per queue GB/s"],
            [
                [r["dst"], r["engines"], r["queues"], r["ring"], r["agg_gbps"], r["per_queue_gbps"]]
                for r in rows["bw"]
            ],
        )
    )

    print("\n### E01 bwcheck (median of 6; GiB buffers, two sets alternating, destination checked)\n")
    g = collections.defaultdict(list)
    for r in rows["bwcheck"]:
        g[(r["dst"], r["queues"], r["mib_per_queue"])].append(r)
    print(
        table(
            ["dst", "queues", "MiB/queue", "GB/s by TS", "GB/s by CU-seen FENCE", "bad words"],
            [
                [
                    k[0],
                    k[1],
                    k[2],
                    statistics.median(x["gbps_by_ts"] for x in v),
                    statistics.median(x["gbps_by_fence"] for x in v),
                    sum(x["bad_words"] for x in v),
                ]
                for k, v in g.items()
            ],
        )
    )

    print("\n### E02 gran (one queue)\n")
    print(
        table(
            ["dst", "bytes", "µs/copy", "GB/s", "doorbell → done µs"],
            [[r["dst"], r["bytes"], r["us_per_copy"], r["gbps"], r["db_to_done_us"]] for r in rows["gran"]],
        )
    )

    print("\n### E02 rate\n")
    print(
        table(
            ["dst", "bytes", "queues", "packet", "M msg/s", "GB/s"],
            [
                [r["dst"], r["bytes"], r["queues"], r["packet"], r["mmsg_per_s"], r["gbps"]]
                for r in rows["rate"]
            ],
        )
    )

    print("\n### E02 mcastbw\n")
    print(
        table(
            ["peers", "MiB", "mode", "delivered GB/s", "bad words"],
            [[r["peers"], r["mib"], r["mode"], r["delivered_gbps"], r["bad_words"]] for r in rows["mcastbw"]],
        )
    )

    print("\n### E03 post / rtt\n")
    for r in rows["post"] + rows["rtt"]:
        print("- " + ", ".join(f"{k}={v}" for k, v in r.items() if k != "exp"))

    print("\n### E04 poll\n")
    print(
        table(
            ["flag", "interval", "store → past-poll µs (median)", "min", "max"],
            [
                [r["flag"], r["interval"], r["store_to_ts_us_median"], r["min"], r["max"]]
                for r in rows["poll"]
            ],
        )
    )

    print("\n### E04 hol\n")
    print(
        table(
            [
                "pollers",
                "engines A,B,C",
                "flag gpu",
                "interval",
                "B start µs",
                "B end µs",
                "C start µs",
                "C end µs",
                "pollers done after flag µs",
            ],
            [
                [
                    r.get("pollers", 1),
                    r["engines"],
                    r.get("flag_gpu", -1),
                    r["interval"],
                    r["b_start_after_post_us"],
                    r["b_end_after_post_us"],
                    r["c_start_after_post_us"],
                    r["c_end_after_post_us"],
                    r.get("last_poller_done_after_flag_us", r.get("a_done_after_flag_us")),
                ]
                for r in rows["hol"]
            ],
        )
    )

    print("\n### E04 pingpong (SDMA ↔ SDMA, GPU 0 ↔ 1, no CU)\n")
    print(
        table(
            ["bytes", "signal", "flag side", "round trip µs (median)", "min"],
            [
                [r["bytes"], r["signal"], r["flag_side"], r["round_trip_us_median"], r["min"]]
                for r in rows["pingpong"]
            ],
        )
    )

    print("\n### E04 newpkt\n")
    for r in rows["newpkt"]:
        print("- " + ", ".join(f"{k}={v}" for k, v in r.items() if k != "exp"))

    print("\n### E04 streamwait (hipStreamWaitValue64 gating a kernel)\n")
    print(
        table(
            [
                "gpu",
                "engine",
                "producer",
                "flag write → kernel start µs (median)",
                "min",
                "max",
                "kernel before flag",
            ],
            [
                [
                    r["gpu"],
                    r["engine"],
                    r["producer"],
                    r["flag_to_kernel_us_median"],
                    r["min"],
                    r["max"],
                    r["kernel_before_flag"],
                ]
                for r in rows["streamwait"]
            ],
        )
    )

    print("\n### E05 gemm_interference\n")
    print(
        table(
            ["dtype", "shape", "load", "GEMM ms", "TFLOPS", "slowdown %", "SDMA load GB/s (whole run)"],
            [
                [
                    r["dtype"],
                    "x".join(map(str, r["shape"])),
                    r.get("load"),
                    r.get("gemm_ms"),
                    r.get("tflops"),
                    r.get("slowdown_pct"),
                    r.get("sdma_load_gbps_whole_run"),
                ]
                for r in rows["gemm_interference"]
            ],
        )
    )

    print("\n### E06 qcap / coexist\n")
    for r in rows["qcap"]:
        print(
            f"- HSA_ENABLE_SDMA={r['hsa_enable_sdma']} warm={r['warm']}: {r['queues_on_engine_0']} queues on engine 0, "
            f"{r['queues_total']} on the GPU ({r['per_engine']})"
        )
    for r in rows["load"]:
        print(f"- load gpu {r['gpu']} queues {r['queues']}: {r['gbps']} GB/s over {r['seconds']} s")

    print("\n### E07 wrap\n")
    for r in rows["wrap"]:
        print(
            f"- {r['posts']} posts, {r['bytes_posted']} B into a {r['ring_bytes']} B ring ({r['ring_wraps']} wraps), bad words {r['bad_words']}"
        )


if __name__ == "__main__":
    main()
