"""Check the CUDA compiler and resolve the torch_dvm release wheel targets."""
import argparse
import os
import re
import subprocess
import sys


MIN_WHEEL_SM = 70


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


def compute_capability(target):
    match = re.fullmatch(r"(?:sm|compute)_(\d+)[a-z]?", target)
    return int(match[1]) if match else None


def release_arches(cuda_version, torch_wheel):
    if not torch_wheel:
        return ["sm_70", "sm_80", "sm_90"] if cuda_version.startswith("12.") else ["sm_80", "sm_90"]

    try:
        import torch
    except ImportError as exc:
        sys.exit(f"Building torch_dvm requires CUDA-enabled PyTorch in {sys.executable}: {exc}")
    if torch.version.cuda != cuda_version:
        sys.exit(f"Requested cu{cuda_version.replace('.', '')} requires PyTorch with CUDA {cuda_version}. "
                 f"{sys.executable} has torch {torch.__version__} with CUDA {torch.version.cuda}. "
                 "Set PYTHON to a matching environment or select the target with build.sh -c and CUDA_HOME.")
    arches = []
    for target in torch.cuda.get_arch_list():
        number = compute_capability(target)
        if number is not None and number >= MIN_WHEEL_SM:
            arches.append(target)
    if not arches:
        sys.exit(f"The installed PyTorch build for CUDA {cuda_version} reports no CUDA targets "
                 "with compute capability 7.0 or newer (sm_70).")
    return arches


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
    parser.add_argument("--include-ptx", action="store_true",
                        help="include PyTorch's PTX targets in the release wheel profile")
    args = parser.parse_args()
    if args.include_ptx and not args.wheel_profile:
        parser.error("--include-ptx requires --wheel-profile")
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
        targets = release_arches(expected, args.wheel_profile)
        defaults = [target for target in targets if target.startswith("sm_")] or targets
        arches = os.environ.get("CUDA_ARCH", "").split() or defaults
        if args.wheel_profile:
            for target in arches:
                number = compute_capability(target)
                if number is not None and number < MIN_WHEEL_SM:
                    sys.exit(f"torch_dvm requires sm_70 or newer. CUDA_ARCH includes {target}.")
        extra_flags = os.getenv("NVCC_PREPEND_FLAGS") or os.getenv("NVCC_APPEND_FLAGS")
        custom = arches != defaults or bool(extra_flags)
        codes = targets if args.include_ptx and not custom else arches
        print(expected, "custom" if custom else "release", *codes)


if __name__ == "__main__":
    main()
