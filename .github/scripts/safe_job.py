###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Runs a job's GPU steps in order on one 8-GPU Primus-SaFE workload over the SaFE SSH gateway.

usage: safe_job.py start <script> (submits the workload and hands it $GITHUB_WORKSPACE) | <script> |
       run <command> | fetch <file> (copies it from the workload's copy) | delete
Each step returns its script's exit code. GPU_WORKSPACES is "workspace:priority ..."; while the workload
stays queued, every QUEUE_MINUTES another one is queued in the next workspace, and the first to start
runs the job. PASS_ENV names the variables the workload gets; lines a step appends to $SAFE_ENV are
sourced before the later steps. WORKLOAD_PREFIX (default turbo-ci) starts the workload's name: `delete`
removes every workload of the run with that prefix, so each job of a run needs its own.
"""

import base64
import hashlib
import json
import os
import re
import ssl
import subprocess
import sys
import time
import urllib.error
import urllib.request

import paramiko

API = "https://global.primus-safe.amd.com/api/v1/workloads"
CERTS = "https://raw.githubusercontent.com/AMD-AGI/Primus-SaFE/4c3fbd12cc5270938c3392587f09ca8178ef96f5/Scripts/setup-certs/"
GATEWAY = ("global.primus-safe.amd.com", 2222)
GATEWAY_KEY = "SHA256:B2Q/FSbfxCHf8EySqdPZvOOTqhbZbTHn+slDEBE22Tk"
TEMP = os.environ["RUNNER_TEMP"]
NAME = f"{os.environ.get('WORKLOAD_PREFIX', 'turbo-ci')}-{os.environ['GITHUB_RUN_ID']}-{os.environ['GITHUB_RUN_ATTEMPT']}"
STATE = os.path.join(TEMP, "safe-workload.json")
WORKSPACES = [entry.split(":") for entry in os.environ["GPU_WORKSPACES"].split()]
# SSH sessions do not inherit the container's environment; take it from its main process. Workloads
# reach the shared caches as root or as the submitting user, depending on the workspace.
LAUNCH = """cd /ci/src && test ! -e /ci/{n}.log && SAFE_ENV=/ci/env setsid nohup bash -c '
  while IFS= read -r -d "" kv; do export "$kv"; done < /proc/1/environ
  umask 000; set -a; . /ci/env; set +a
  bash /ci/{n}.sh > /ci/{n}.log 2>&1; echo $? > /ci/{n}.exit' > /dev/null 2>&1 < /dev/null &"""
POLL = """tail -c +{start} /ci/{n}.log 2> /dev/null; if [ ! -d /ci/src ]; then echo restarted >&2;
  elif [ -s /ci/{n}.exit ]; then echo exit=$(cat /ci/{n}.exit) >&2; fi"""
PIECE = 16 << 20
UNPACK = """test -e /ci/handed && exit; cd /ci/upload || exit
sum=$(cat [0-9]* | sha256sum); sum=${{sum%% *}}
if [ "$sum" != {digest} ]; then echo "the parts add up to SHA-256 $sum, not {digest}" >&2; exit 1; fi
cat [0-9]* | tar -xf - -C /ci/src && cd / && rm -rf /ci/upload && touch /ci/handed"""


def log(message):
    print(message, flush=True)


def fail(message):
    log(f"::error::{message}")
    sys.exit(1)


def clock():
    return time.strftime("%H:%M:%S", time.gmtime())


def tls_context():
    ca = os.path.join(TEMP, "amd-ca.pem")
    if not os.path.exists(ca):
        certs = b"".join(
            urllib.request.urlopen(CERTS + f, timeout=60).read()
            for f in ("amd-root-ca.crt", "amd-issuing-ca.crt")
        )
        with open(ca, "wb") as f:
            f.write(certs)
    return ssl.create_default_context(cafile=ca)


def api(method, path="", body=None):
    key = os.environ.get("SAFE_API_KEY") or fail(
        "SAFE_API_KEY is empty: the secret is not available to this run"
    )
    request = urllib.request.Request(
        API + path,
        method=method,
        data=None if body is None else json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=60, context=tls_context()) as response:
            return json.loads(response.read() or b"{}")
    except urllib.error.HTTPError as e:
        raise RuntimeError(
            f"{method} {path or '/'}: HTTP {e.code} {e.read().decode(errors='replace')[:500]}"
        ) from e
    except OSError as e:
        raise RuntimeError(f"{method} {path or '/'}: {e}") from e


def delete_workloads():
    for workspace, _ in WORKSPACES:
        try:
            items = api("GET", f"?workspaceId={workspace}&kind=Deployment&workloadId={NAME}").get("items")
        except RuntimeError as e:
            log(f"::warning::Could not list the workloads in {workspace}: {e}")
            continue
        for item in items or []:
            if item["workloadId"].startswith(f"{NAME}-"):
                log(f"🧹 Deleting the workload {item['workloadId']}")
                try:
                    api("DELETE", f"/{item['workloadId']}")
                except RuntimeError as e:
                    log(f"::warning::Could not delete the workload {item['workloadId']}: {e}")


def submit(index):
    workspace, priority = WORKSPACES[index]
    body = {
        "displayName": NAME,
        "workspaceId": workspace,
        "groupVersionKind": {"kind": "Deployment", "version": "v1"},
        "images": [os.environ["IMAGE"]],
        "entryPoints": [base64.b64encode(b"exec sleep infinity\n").decode()],
        "resources": [
            {
                "replica": 1,
                "gpu": "8",
                "cpu": "96",
                "memory": "512Gi",
                "sharedMemory": "64Gi",
                "ephemeralStorage": "300Gi",
            }
        ],
        "env": {
            name: os.environ[name] for name in os.environ.get("PASS_ENV", "").split() if name in os.environ
        },
        "priority": int(priority),
        "useWorkspaceStorage": True,
    }
    workload = api("POST", "", body).get("workloadId") or fail("SaFE returned no workload id")
    log(
        f"🚀 {clock()} Workload {workload} in {workspace} at priority {priority}, image {os.environ['IMAGE']}"
    )
    return workload


class Watch:
    """Prints the workload's state changes and fails the step if the workload ends."""

    def __init__(self, workload):
        self.workload, self.last, self.lost = workload, None, 0

    def check(self):
        try:
            status = api("GET", f"/{self.workload}")
        except (RuntimeError, OSError):
            self.lost += 1
            if self.lost >= 8:
                fail(f"Workload {self.workload} is gone: deleted or stopped by the platform")
            return {}
        self.lost = 0
        state = f"{status.get('phase')}: {(status.get('message') or '')[:200]}"
        if state != self.last:
            log(f"⏳ {clock()} Workload {self.workload} {state}")
            self.last = state
        if status.get("phase") in ("Failed", "Stopped"):
            fail(f"Workload {self.workload} {status['phase']}")
        return status


class PinnedGateway(paramiko.MissingHostKeyPolicy):
    def missing_host_key(self, client, hostname, key):
        digest = base64.b64encode(hashlib.sha256(key.asbytes()).digest()).decode().rstrip("=")
        if f"SHA256:{digest}" != GATEWAY_KEY:
            log(f"::error::The SaFE SSH gateway presented host key SHA256:{digest}, not {GATEWAY_KEY}")
            raise paramiko.SSHException("unexpected SSH gateway host key")


class Pod:
    """Runs commands in the workload's pod over the SaFE SSH gateway, reconnecting as needed."""

    def __init__(self, user):
        self.user, self.client, self.error = user, None, None

    def run(self, command, stdin=None):
        """Returns (exit code, stdout, stderr); `stdin` is bytes or an iterable of byte chunks."""
        if (
            self.client is None
            or not self.client.get_transport()
            or not self.client.get_transport().is_active()
        ):
            self.client = paramiko.SSHClient()
            self.client.set_missing_host_key_policy(PinnedGateway())
            self.client.connect(
                *GATEWAY,
                username=self.user,
                key_filename=os.path.join(TEMP, "safe-ssh-key"),
                look_for_keys=False,
                allow_agent=False,
                timeout=30,
                banner_timeout=30,
                auth_timeout=30,
            )
            self.client.get_transport().set_keepalive(30)
        channel = self.client.get_transport().open_session()
        channel.settimeout(120)
        channel.exec_command(command)
        if stdin is not None:
            try:
                for chunk in [stdin] if isinstance(stdin, bytes) else stdin:
                    channel.sendall(chunk)
                channel.shutdown_write()
            except OSError:
                # A command that exits early closes the channel too, and its exit status can arrive just
                # after the send fails. -1 means the channel closed without one: the connection dropped,
                # or the gateway closed the channel without sending it.
                if not channel.status_event.wait(5) or channel.recv_exit_status() == -1:
                    raise
        out, err = channel.makefile("rb").read(), channel.makefile_stderr("rb").read()
        if (code := channel.recv_exit_status()) == -1:
            # The connection dropped after the command started; the caller cannot tell whether it ran.
            raise EOFError("the channel closed without an exit status")
        return code, out, err

    def try_run(self, command, stdin=None, attempts=1):
        """Like run(), retrying a dropped connection; returns None if every attempt fails, and
        self.error says why the last one did."""
        for attempt in range(attempts):
            try:
                return self.run(command, stdin)
            except (paramiko.SSHException, OSError, EOFError) as e:
                self.client, self.error = None, type(e).__name__ + (f": {e}" if str(e) else "")
                if attempt + 1 < attempts:
                    time.sleep(15)
        return None


def start():
    if not WORKSPACES:
        fail("GPU_WORKSPACES is empty: set the SAFE_GPU_WORKSPACES repository variable")
    key = os.environ.get("SAFE_SSH_KEY") or fail(
        "SAFE_SSH_KEY is empty: the secret is not available to this run"
    )
    with open(
        os.open(os.path.join(TEMP, "safe-ssh-key"), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w"
    ) as f:
        f.write(key.strip() + "\n")
    watch, pod = launch()
    for again in range(2):
        if again:
            log(f"♻️ {clock()} Deleting workload {watch.workload} and submitting a new one")
            for retry in range(2):
                try:
                    api("DELETE", f"/{watch.workload}")
                    break
                except RuntimeError as e:
                    if retry:
                        log(f"::warning::Could not delete the workload {watch.workload}: {e}")
                    else:
                        time.sleep(15)
            watch, pod = launch()
        reason = hand_over(watch, pod)
        if reason is None:
            break
        log(f"::warning::Could not hand the build to workload {watch.workload}: {reason}")
    else:
        fail(f"Could not hand the build to workload {watch.workload} over SSH: {reason}")
    workload = watch.workload
    with open(STATE, "w") as f:
        json.dump({"workload": workload, "user": pod.user}, f)
    return workload, pod


def launch():
    """Submits the workload and returns (its Watch, its Pod) once it runs and answers over SSH."""
    # Earlier workloads stay queued when another workspace is added; the first to start runs the job.
    queued = [Watch(submit(0))]
    began = submitted = time.time()
    while not (running := [w for w in queued if w.check().get("phase") == "Running"]):
        time.sleep(15)
        if (
            len(queued) < len(WORKSPACES)
            and time.time() - submitted > int(os.environ.get("QUEUE_MINUTES", 10)) * 60
        ):
            log(f"↪️ {clock()} Still queued; also queuing in {WORKSPACES[len(queued)][0]}")
            queued.append(Watch(submit(len(queued))))
            submitted = time.time()
    watch, index = running[0], queued.index(running[0])
    for other in queued:
        if other is not watch:
            try:
                api("DELETE", f"/{other.workload}")
            except RuntimeError as e:
                log(f"::warning::Could not delete the workload {other.workload}: {e}")
    minutes = (time.time() - began) // 60
    log(
        f"✅ {clock()} Workload {watch.workload} started in {WORKSPACES[index][0]} after {minutes:.0f} minutes"
    )
    for _ in range(10):
        ssh = (watch.check().get("pods") or [{}])[0].get("sshCommand") or ""
        pod = Pod(m.group(1)) if (m := re.search(r"(\S+)@", ssh)) else None
        if pod and pod.try_run("true"):
            break
        time.sleep(15)
    else:
        fail(
            f"Cannot reach workload {watch.workload} over SSH: {pod.error if pod else 'it has no SSH address'}"
        )
    return watch, pod


def failure(pod, result):
    """Says why a try_run() call failed."""
    if result is None:
        return pod.error
    code, _, err = result
    err = err.decode(errors="replace").strip()[-500:]
    reason = f"exit code {code}: {err}" if err else f"exit code {code}, no stderr"
    if code == 1 and not err:
        reason += " (how the SaFE gateway reports an interrupted exec stream)"
    return reason


def hand_over(watch, pod):
    """Copies $GITHUB_WORKSPACE into the pod in PIECE-sized parts, each sent and checked over its own short
    connection, so that a dropped connection costs one part; returns None, or why it failed."""
    began, sent, parts, digest = time.time(), 0, 0, hashlib.sha256()
    result = pod.try_run(
        "rm -rf /ci/src /ci/upload /ci/handed && mkdir -p /ci/src /ci/upload && touch /ci/env", attempts=5
    )
    reason = failure(pod, result) if result is None or result[0] else None
    with subprocess.Popen(
        [
            "tar",
            "-C",
            os.environ["GITHUB_WORKSPACE"],
            "--exclude=./.git",
            "--exclude=./build",
            "-cf",
            "-",
            ".",
        ],
        stdout=subprocess.PIPE,
    ) as archive:
        while reason is None and (part := archive.stdout.read(PIECE)):
            want = hashlib.sha256(part).hexdigest()
            for attempt in range(5):
                if attempt:
                    time.sleep(15)
                result = pod.try_run(
                    f"cat > /ci/upload/{parts:05d} && sha256sum < /ci/upload/{parts:05d}", part
                )
                if result and result[0] == 0 and result[1].split()[:1] == [want.encode()]:
                    break
                reason = (
                    f"it arrived with SHA-256 {result[1][:64].decode(errors='replace')}"
                    if result and result[0] == 0
                    else failure(pod, result)
                )
                log(
                    f"::warning::Attempt {attempt + 1} of 5 to send part {parts} of the build failed: {reason}"
                )
            else:
                break
            reason, sent, parts = None, sent + len(part), parts + 1
            digest.update(part)
    if reason is None and archive.returncode:
        reason = f"tar on the runner exited with {archive.returncode}"
    if reason is None:
        # Idempotent, so that a retry after a lost reply does not unpack again or fail.
        result = pod.try_run(UNPACK.format(digest=digest.hexdigest()), attempts=5)
        reason = failure(pod, result) if result is None or result[0] else None
    if reason is None:
        log(
            f"📦 {clock()} Handed the build to workload {watch.workload}: {sent} bytes in {parts} parts in"
            f" {time.time() - began:.0f} s"
        )
        return None
    if result := pod.try_run("df -h / /ci; ls -la /ci"):
        log(f"🔍 Disk and /ci on the pod:\n{(result[1] + result[2]).decode(errors='replace').rstrip()}")
    return f"{reason}, after sending {sent} bytes in {parts} parts in {time.time() - began:.0f} s"


def main(args):
    if args[:1] == ["delete"]:
        delete_workloads()
        return 0
    if args[:1] == ["start"]:
        workload, pod = start()
        args = args[1:]
    elif os.path.exists(STATE):
        with open(STATE) as f:
            state = json.load(f)
        workload, pod = state["workload"], Pod(state["user"])
    else:
        fail("No GPU workload: the step that starts it did not succeed")

    if args[:1] == ["fetch"]:
        result = pod.try_run(f"cat /ci/src/{args[1]}", attempts=5)
        if result is None or result[0]:
            fail(f"Could not fetch {args[1]} from workload {workload}")
        out = result[1]
        os.makedirs(os.path.join(TEMP, "gpu-reports"), exist_ok=True)
        with open(os.path.join(TEMP, "gpu-reports", os.path.basename(args[1])), "wb") as f:
            f.write(out)
        return 0
    if args[:1] == ["run"]:
        script = args[1].encode() + b"\n"
    else:
        with open(args[0], "rb") as f:
            script = f.read()

    steps = os.path.join(TEMP, "safe-steps")
    n = 1
    if os.path.exists(steps):
        with open(steps) as f:
            n = int(f.read()) + 1
    with open(steps, "w") as f:
        f.write(str(n))
    result = pod.try_run(f"test -d /ci/src && cat > /ci/{n}.sh", script, attempts=5)
    if result is None or result[0]:
        fail(f"Cannot hand the step to workload {workload}: its pod restarted or SSH failed")
    if pod.try_run(LAUNCH.format(n=n), attempts=5) is None:
        fail(f"Cannot start the step on workload {workload}: SSH failed")

    # Read the step's log and status in short calls, so a dropped connection does not end the step.
    watch, offset, failures = Watch(workload), 0, 0
    while True:
        time.sleep(10)
        result = pod.try_run(POLL.format(start=offset + 1, n=n))
        if result is None:
            failures += 1
            if failures >= 30:
                fail(f"Lost the SSH connection to workload {workload}: {pod.error}")
            # A failed node takes the pod and the step with it, and the workload starts again on a new pod.
            status = watch.check()
            if status and f"{pod.user}@" not in ((status.get("pods") or [{}])[0].get("sshCommand") or ""):
                fail(f"The GPU pod of workload {workload} was replaced, and the job's state on it is gone")
            continue
        failures = 0
        _, out, err = result
        sys.stdout.buffer.write(out)
        sys.stdout.flush()
        offset += len(out)
        status = err.decode(errors="replace").strip()
        if status == "restarted":
            fail("The GPU pod restarted and lost its state")
        if status.startswith("exit="):
            result = pod.try_run(f"tail -c +{offset + 1} /ci/{n}.log", attempts=5)
            sys.stdout.buffer.write(result[1] if result else b"")
            sys.stdout.flush()
            return int(status[len("exit=") :])


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except RuntimeError as e:
        fail(str(e))
