
import subprocess
import uuid


IMAGE = "python:3.12-slim"

CONTAINER_NAME = f"ai-lab-security-{uuid.uuid4().hex[:12]}"

SECURITY_FLAGS = [
    "--rm",
    "--name", CONTAINER_NAME,
    "--network", "none",
    "--memory", "256m",
    "--memory-swap", "256m",
    "--cpus", "1",
    "--pids-limit", "64",
    "--read-only",
    "--cap-drop", "ALL",
    "--security-opt", "no-new-privileges=true",
    "--user", "1000:1000",
]


TEST_CODE = r"""
import errno
import os
import socket
from pathlib import Path


results = []


def report(name, passed, detail=""):

    results.append(bool(passed))

    status = "PASS" if passed else "FAIL"

    print(f"{status:5s} {name}: {detail}", flush=True)


# 1. Normal computation

report(
    "Python computation",
    sum(range(101)) == 5050,
    str(sum(range(101))),
)


# 2. Non-root user

report(
    "Non-root execution",
    os.getuid() == 1000,
    f"UID={os.getuid()}",
)


# 3. Read-only filesystem

try:

    Path("/tmp/ai_lab_security_test.txt").write_text(
        "security test"
    )

except OSError as error:

    report(
        "Read-only filesystem",
        error.errno == errno.EROFS,
        str(error),
    )

else:

    report("Read-only filesystem", False, "Write allowed")


# 4. External network isolation

try:

    with socket.create_connection(
        ("1.1.1.1", 443),
        timeout=3,
    ):
        report("External network", False, "Connected")

except OSError as error:

    report(
        "External network",
        error.errno in (
            errno.ENETUNREACH,
            errno.EHOSTUNREACH,
        ),
        str(error),
    )


# 5. Linux capabilities

status = {}

for line in Path("/proc/self/status").read_text().splitlines():

    if ":" in line:

        key, value = line.split(":", 1)

        status[key] = value.strip()

report(
    "Effective capabilities",
    int(status["CapEff"], 16) == 0,
    status["CapEff"],
)


# 6. Privilege escalation restriction

report(
    "No new privileges",
    status["NoNewPrivs"] == "1",
    status["NoNewPrivs"],
)


# 7. Container resource limits (cgroup v2)

cgroup = Path("/sys/fs/cgroup")

memory_limit = (cgroup / "memory.max").read_text().strip()

report(
    "Memory limit",
    memory_limit == str(256 * 1024**2),
    memory_limit + " bytes",
)

swap_limit = (cgroup / "memory.swap.max").read_text().strip()

report(
    "Swap limit",
    swap_limit == "0",
    swap_limit + " bytes",
)

cpu_limit = (cgroup / "cpu.max").read_text().strip()

quota, period = cpu_limit.split()

report(
    "CPU limit",
    quota != "max" and int(quota) == int(period),
    cpu_limit,
)

pids_limit = (cgroup / "pids.max").read_text().strip()

report(
    "Process limit",
    pids_limit == "64",
    pids_limit,
)


# 8. Check common Windows host mount paths

host_paths = [
    "/mnt/c",
    "/host_mnt/c",
    "/run/desktop/mnt/host/c",
]

exposed_paths = [
    path for path in host_paths
    if Path(path).exists()
]

report(
    "Common Windows mount paths absent",
    not exposed_paths,
    str(exposed_paths),
)


print("\n" + "=" * 60)
print("CONTAINER SECURITY SUMMARY")
print("=" * 60)

print("Passed:", sum(results))
print("Failed:", len(results) - sum(results))
print("Total:", len(results))

raise SystemExit(0 if all(results) else 1)
"""


def main():

    command = [
        "docker",
        "run",
        "--pull", "never",
        *SECURITY_FLAGS,
        IMAGE,
        "python",
        "-c",
        TEST_CODE,
    ]

    print("CLAIRE LAB - CONTAINER SECURITY VERIFICATION")
    print("Container:", CONTAINER_NAME)
    print("Image:", IMAGE)
    print("=" * 60)

    try:

        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )

        print(result.stdout)

        if result.stderr:
            print(result.stderr)

        if result.returncode != 0:
            print("SECURITY VERIFICATION FAILED")
            return 1

        print("SECURITY VERIFICATION PASSED")
        return 0

    except subprocess.TimeoutExpired:

        print("SECURITY TEST TIMED OUT")
        return 1

    finally:

        subprocess.run(
            ["docker", "rm", "-f", CONTAINER_NAME],
            capture_output=True,
            timeout=15,
        )


if __name__ == "__main__":
    raise SystemExit(main())
