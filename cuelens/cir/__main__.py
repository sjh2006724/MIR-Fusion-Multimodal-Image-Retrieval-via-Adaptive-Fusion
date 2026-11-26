"""Launch asset preparation or independently reproduce the frozen E1–E5 evaluation."""
import argparse
import os

from config import Settings
from filelock import FileLock

from .protocol import check_release, freeze, load, output
from .setup import missing_galleries, prepare


def reproduce(settings):
    from .encoding import encode
    from .experiment import audit, e1, e2, e3, e5
    from .efficiency import measure

    absent = missing_galleries(settings)
    if absent or not settings.checkpoint:
        raise FileNotFoundError("Run python -m cuelens.cir prepare before reproducing the experiment")
    root = output(settings)
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root / "evaluation.lock"), timeout=0):
        frozen = freeze(settings)
        data, qs, labels, split = load(settings)
        for mode in frozen["method"]["modes"] or ("base",):
            encode(settings, qs["test"], "test", mode, data)
        encode(settings, qs["visual"], "visual", frozen["method"]["selected_mode"] or "base", data,
               split["wrong_reference"])
        summary = e1(settings, data, qs["test"], labels["test"], frozen)
        e2(settings, frozen, summary)
        e3(settings, data, qs["visual"], labels["test"], split, frozen)
        measure(settings, data, qs["efficiency"], frozen)
        e5(settings, data, qs["test"], frozen)
        audit(settings)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("prepare", "reproduce", "verify"))
    cli.add_argument("--offline", action="store_true", help="Verify and reuse local bootstrap assets")
    cli.add_argument("--data-only", action="store_true", help="Prepare only the image replay gallery")
    args = cli.parse_args()
    for item in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(item, "4")
    settings = Settings.from_env()
    if args.stage == "prepare":
        prepare(settings, args.offline, args.data_only)
    elif args.stage == "reproduce":
        reproduce(settings)
    else:
        receipt = check_release()
        print("Verified Phase 11 release", receipt["test_queries"], "queries")


if __name__ == "__main__":
    main()
