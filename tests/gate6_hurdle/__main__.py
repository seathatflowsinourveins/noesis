"""PYTHONPATH=tests python -m gate6_hurdle REGISTRATION RECEIPT [--processes 8]

Exit code 0: hurdle sealed. 1: refused, the receipt says why. 2: malformed file or existing
receipt. 3: the proof didn't come to an end. With 2 and 3 nothing is written.
"""

import argparse
import multiprocessing
import resource
import sys
import time
from functools import partial
from pathlib import Path

from gate6_hurdle import engine_main, engine_second, proof
from gate6_hurdle.model import Cell


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="gate6_hurdle", description=__doc__)
    parser.add_argument("registration", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--processes", type=int, default=1)
    args = parser.parse_args(argv)
    if args.receipt.exists():
        parser.error(f"{args.receipt} exists; a sealed receipt is not written over")
    try:
        reg = proof.read_registration(args.registration.read_text())
    except (OSError, ValueError) as error:
        parser.error(str(error))
    started = time.monotonic()
    try:
        if proof.refusal(reg) or args.processes == 1:
            result = proof.certify(reg)
        else:
            # Compile once before the fork, so that the workers inherit the machine code.
            engine_main.find(Cell(20, 1.0, 0.1, 0.1), 0.1, 1.0, 10, [0])
            engine_second.tail(Cell(20, 1.0, 0.1, 0.1), 0.5, [0])
            with multiprocessing.get_context("fork").Pool(args.processes) as pool:
                result = proof.certify(reg, spread=partial(pool.starmap, chunksize=4))
    except RuntimeError as error:
        print(error, file=sys.stderr)
        return 3
    proof.write_sealed(args.receipt, proof.receipt(reg, result))
    who = resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN
    kib = max(resource.getrusage(w).ru_maxrss for w in who)
    print(
        f"h_gate6={result['h_gate6']} reason={result['reason']} "
        f"seconds={time.monotonic() - started:.0f} largest_process_mib={kib // 1024}",
        file=sys.stderr,
    )
    return 0 if result["h_gate6"] is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
