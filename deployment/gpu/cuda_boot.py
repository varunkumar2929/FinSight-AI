"""Expose the mounted NVIDIA driver to Triton, then drop to the app user."""
import os
import pwd
import sys
from pathlib import Path

driver_locations = [
    Path("/usr/lib/x86_64-linux-gnu/libcuda.so.1"),
    Path("/usr/lib/wsl/lib/libcuda.so.1"),
    *sorted(Path("/usr/lib/wsl/drivers").glob("*/libcuda.so.1")),
]
driver = next((path for path in driver_locations if path.is_file()), None)
if driver is None:
    raise RuntimeError("FinSight needs the NVIDIA driver mounted in its GPU container")
triton_lib = Path("/usr/local/lib/python3.11/site-packages/triton/backends/nvidia/lib/libcuda.so")
triton_lib.parent.mkdir(parents=True, exist_ok=True)
if triton_lib.resolve() != driver.resolve():
    triton_lib.unlink(missing_ok=True)
    triton_lib.symlink_to(driver)

user = pwd.getpwnam("finsight")
os.initgroups(user.pw_name, user.pw_gid)
os.setgid(user.pw_gid)
os.setuid(user.pw_uid)
os.environ["HOME"] = user.pw_dir
os.environ["TRITON_CACHE_DIR"] = "/tmp/finsight-triton"
os.execvp(sys.argv[1], sys.argv[1:])
