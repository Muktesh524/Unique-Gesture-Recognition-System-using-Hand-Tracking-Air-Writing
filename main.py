"""
main.py
───────
Air-Writing Recognition — entry point.

Usage:
    python main.py --step generate   # Step 1: generate synthetic stroke images
    python main.py --step train      # Step 2: train stroke CNN
    python main.py --step airwrite   # Step 3: launch air-writing demo
    python main.py --step all        # Run steps 1 → 2 (then launch demo manually)
"""

import argparse
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Air-Writing Recognition")
    parser.add_argument(
        "--step",
        choices=["generate", "train", "airwrite", "all"],
        default="all",
        help="Which step to run (default: all = generate + train)",
    )
    args = parser.parse_args()

    # ── Step 1: Generate synthetic stroke dataset ──
    if args.step in ("generate", "all"):
        print("\n" + "=" * 60)
        print("STEP 1 — Generating Synthetic Stroke Dataset")
        print("=" * 60)
        from generate_stroke_data import generate_stroke_dataset
        generate_stroke_dataset()

    # ── Step 2: Train stroke CNN ──
    if args.step in ("train", "all"):
        print("\n" + "=" * 60)
        print("STEP 2 — Training Stroke CNN")
        print("=" * 60)
        from train_stroke_cnn import train
        train()

    # ── Step 3: Air-writing demo ──
    if args.step == "airwrite":
        print("\n" + "=" * 60)
        print("STEP 3 — Air Writing Demo")
        print("=" * 60)
        from air_writing import run_air_writing
        run_air_writing()

    if args.step == "all":
        print("\n" + "=" * 60)
        print("✅  Training complete.")
        print("Launch demo:  python main.py --step airwrite")
        print("=" * 60)


if __name__ == "__main__":
    main()
