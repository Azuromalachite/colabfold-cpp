"""Opt-in CPU checks for zstd_perf_parity_test.cpp.

  python3 zstd_perf_test.py --check-fills HEADER_DIR [CLANG_FLAGS...]
  python3 zstd_perf_test.py --bench BASE_BINARY PATCHED_BINARY FILE.cif ...

Exit 1 for redundant fills or a median below 1.3x, 2 for an invalid check.
"""
from pathlib import Path
import re
import shutil
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory


def check_fills(headers, flags):
    if not (Path(headers) / "zstd.h").is_file():
        raise ValueError("missing zstd.h")
    # Quoted includes search the source directory first. Compile a separate
    # copy so a test beside the patched header can also check the baseline.
    with TemporaryDirectory() as work:
        source = shutil.copy(Path(__file__).with_name("zstd_perf_parity_test.cpp"), work)
        ir = subprocess.check_output([
            "clang++", *(flags or ["-std=c++17", "-O2"]), "-ffp-contract=off",
            "-Wall", "-Wextra", "-Werror", "-DZSTD_TEST_CODEGEN", "-I", headers,
            "-S", "-emit-llvm", source, "-o", "-"], text=True)

    # Match whole functions, excluding cold fragments and unrelated test data.
    bodies = dict(re.findall(r"^define [^@\n]*@(\w+)\([^\n]*\n(.*?)^}", ir, re.M | re.S))

    def count(symbol, buffers):
        matches = [body for name, body in bodies.items() if name.startswith(symbol)]
        if len(matches) != 1:
            raise ValueError(f"expected one IR definition for {symbol}")
        body = matches[0]
        # Require the expected allocations even when there are no clears.
        if len(re.findall(r"@_Zn[wa][mj]\(i\d+(?: noundef)? 1048576\)", body)) != buffers:
            raise ValueError(f"unrecognized buffer allocations in {symbol}")
        fills = len(re.findall(
            r"@(?:llvm\.memset[\w.]*|(?:__asan_)?memset)\([^,\n]+, i(?:8|32) 0, i\d+ 1048576\b",
            body))
        # Instrumented libc++ can outline vector<char>'s value-initialization
        # loop. Each full-size call runs the shared loop once.
        for helper in re.findall(
                r"@(\w*6vectorIc\w*__construct_at_endE[mj])\([^,\n]+, i\d+(?: noundef)? 1048576\)",
                body):
            if "store i8 0," not in bodies.get(helper, ""):
                raise ValueError("unrecognized vector initialization loop")
            fills += 1
        return fills

    if count("zstd_fill_control", 1) != 1:
        raise ValueError("positive control missed a 1 MiB clear")
    memory = count("_ZN2lf4zstd10decompressE", 1)
    file = count("_ZN2lf4zstd14decompressFileE", 2)
    print(f"1 MiB clears  decompress={memory}  decompressFile={file}")
    return 1 if memory or file else 0


def benchmark(base, patched, files):
    # Hash the plain fixtures independently, outside the timed processes.
    digest = 14695981039346656037
    for path in files:
        for byte in Path(path).read_bytes():
            digest = ((digest ^ byte) * 1099511628211) & 0xffffffffffffffff
    ratios = {"Memory": [], "File": []}
    for block in range(1, 7):
        times = []
        for binary in (base, patched, patched, base):
            output = subprocess.check_output([binary, "--bench", *files], text=True)
            memory, file, got = output.split()
            if got != f"{digest:016x}":
                raise ValueError("fixture digest mismatch")
            times.append((int(memory), int(file)))
            if min(times[-1]) <= 0:
                raise ValueError("invalid timing")
        for path, (a1, b1, b2, a2) in zip(ratios, zip(*times)):
            speedup = (a1 + a2) / (b1 + b2)
            ratios[path].append(speedup)
            print(f"| {path} | {block} | {a1} | {b1} | {b2} | {a2} | {speedup:.4f}× |")
    print(f"24 runs  digest={digest:016x}")
    failed = False
    for path, values in ratios.items():
        speedup = median(values)
        print(f"{path} median {speedup:.4f}×")
        if speedup < 1.3:
            print(f"{path} fell below the 1.3× target", file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == "__main__":
    try:
        if len(sys.argv) >= 3 and sys.argv[1] == "--check-fills":
            sys.exit(check_fills(sys.argv[2], sys.argv[3:]))
        if len(sys.argv) >= 5 and sys.argv[1] == "--bench":
            sys.exit(benchmark(sys.argv[2], sys.argv[3], sys.argv[4:]))
        sys.stderr.write(__doc__)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(error, file=sys.stderr)
    sys.exit(2)
