"""CLI: python -m sif2c PROBLEM.SIF [-o output.c]"""
import argparse
import sys
from .sif import parse_sif
from .codegen import CGen


def main(argv=None):
    ap = argparse.ArgumentParser(prog="sif2c",
                                 description="Translate a CUTEst SIF file to self-contained C.")
    ap.add_argument("sif", help="path to the .SIF file")
    ap.add_argument("-o", "--output", help="output .c path (default: stdout)")
    args = ap.parse_args(argv)

    p = parse_sif(args.sif)
    c = CGen(p).generate()
    if args.output:
        with open(args.output, "w") as fh:
            fh.write(c)
        print(f"wrote {args.output}  ({p.name}: n={p.n} m={len(p.constraint_groups)})",
              file=sys.stderr)
    else:
        sys.stdout.write(c)


if __name__ == "__main__":
    main()
