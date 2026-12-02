import argparse
import json

from fermat_optics.api import available_cases, run_example


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("case", nargs="?", choices=available_cases(), default="mirror")
    parser.add_argument("--h", type=float)
    parser.add_argument("--q", type=int)
    parser.add_argument("--params", default="{}")
    parser.add_argument("--output")
    parser.add_argument("--no-show", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args(argv)
    if args.list:
        print("\n".join(available_cases()))
        return None
    parameters = json.loads(args.params)
    if not isinstance(parameters, dict):
        parser.error("--params must be a JSON object.")
    return run_example(args.case, h=args.h, q=args.q, show=not args.no_show,
                       plots=not args.no_plots, output_directory=args.output, **parameters)


if __name__ == "__main__":
    result = main()
