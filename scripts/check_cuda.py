"""Check the CUDA compiler and resolve the torch_dvm release wheel targets."""
import argparse
import os
import re
import subprocess
import sys


def requested_version(target):
    match = re.fullmatch(r"cu(\d{2})(\d+)", target) or re.fullmatch(r"(\d{2})\.(\d+)", target)
    if not match or int(match[1]) < 12:
        sys.exit(f"Invalid CUDA version {target!r}. Use a CUDA 12+ target such as cu126 or cu132.")
    return f"{int(match[1])}.{int(match[2])}"


def toolkit_version(nvcc):
    try:
        output = subprocess.check_output([nvcc, "--version"], text=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Cannot run nvcc: {exc}. Set CUDA_HOME/NVCC to the requested toolkit.")
    match = re.search(r"release (\d+)\.(\d+)", output)
    if not match:
        sys.exit(f"Could not determine the CUDA toolkit version from {nvcc} --version.")
    return f"{match[1]}.{match[2]}"


def release_arches(cuda_version, torch_wheel):
    if torch_wheel and cuda_version == "13.2":
        try:
            import torch
        except ImportError as exc:
            sys.exit(f"Building torch_dvm requires CUDA-enabled PyTorch in {sys.executable}: {exc}")
        if torch.version.cuda != cuda_version:
            sys.exit(f"Requested cu132 requires PyTorch with CUDA 13.2. {sys.executable} has "
                     f"torch {torch.__version__} with CUDA {torch.version.cuda}. "
                     "Set PYTHON to a matching environment or select the target with build.sh -c and CUDA_HOME.")
        arches = [target for target in torch.cuda.get_arch_list() if target.startswith("sm_")]
        if not arches:
            sys.exit("The installed cu132 PyTorch build reports no native CUDA architectures.")
        return arches
    return ["sm_70", "sm_80", "sm_90"] if cuda_version.startswith("12.") else ["sm_80", "sm_90"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nvcc", nargs="?")
    parser.add_argument("-c", action="append", type=requested_version, dest="versions", default=[], metavar="VERSION")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--print-version", action="store_true")
    output.add_argument("--wheel-profile", action="store_true",
                        help="print the CUDA version, wheel type and GPU targets for torch_dvm")
    output.add_argument("--native-profile", action="store_true",
                        help="print the standalone DVM targets without loading PyTorch")
    args = parser.parse_args()
    profile = args.wheel_profile or args.native_profile
    if len(set(args.versions)) > 1:
        parser.error("conflicting -c values " + " and ".join(args.versions))
    target = args.versions[0] if args.versions else os.environ.get("DVM_WHEEL_CUDA")
    expected = requested_version(target or "cu132") if profile or target else None
    if args.nvcc:
        actual = toolkit_version(args.nvcc)
        if expected and actual != expected:
            sys.exit(f"Requested cu{expected.replace('.', '')} requires CUDA Toolkit {expected}. "
                     f"{args.nvcc} reports {actual}. Set CUDA_HOME/NVCC to the matching toolkit.")
        if int(actual.split(".")[0]) < 12:
            sys.exit("DVM GPU builds require CUDA toolkit >= 12.0; set CUDA_HOME/NVCC accordingly.")
        if args.print_version:
            print(actual)
    elif not profile:
        parser.error("an nvcc executable is required")

    if profile:
        defaults = release_arches(expected, args.wheel_profile)
        arches = os.environ.get("CUDA_ARCH", "").split() or defaults
        extra_flags = os.getenv("NVCC_PREPEND_FLAGS") or os.getenv("NVCC_APPEND_FLAGS")
        custom = arches != defaults or bool(extra_flags)
        print(expected, "custom" if custom else "release", *arches)


if __name__ == "__main__":
    main()
