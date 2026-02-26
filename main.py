"""
main.py
───────
Central entry point for the Gesture Recognition project.

Usage:
    python main.py --step landmarks   # Phase 1: extract landmarks from dataset
    python main.py --step train_svm   # Phase 2a: train SVM on landmarks
    python main.py --step train_cnn   # Phase 2b: train CNN on images
    python main.py --step evaluate    # Phase 3: full evaluation report
    python main.py --step realtime    # Phase 4: live recognition (CNN)
    python main.py --step realtime --mode svm  # live recognition (SVM)
    python main.py --step airwrite    # Phase 5: air-writing demo
    python main.py --step all         # run everything except live apps
"""

import argparse
import sys
import io

# Ensure UTF-8 output on Windows (avoids cp1252 UnicodeEncodeError)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(
        description="Gesture Recognition System — ASL Dataset"
    )
    parser.add_argument(
        "--step",
        choices=["landmarks", "train_svm", "train_cnn",
                 "evaluate", "realtime", "airwrite", "all"],
        default="all",
        help="Which step to run",
    )
    parser.add_argument(
        "--mode",
        choices=["cnn", "svm"],
        default="cnn",
        help="Backend for real-time recognition (default: cnn)",
    )
    args = parser.parse_args()

    # ── Landmarks ──
    if args.step in ("landmarks", "all"):
        print("\n" + "=" * 60)
        print("STEP 1 — Extracting MediaPipe Landmarks from Dataset")
        print("=" * 60)
        from extract_landmarks import build_landmark_csv
        build_landmark_csv()

    # ── Train SVM ──
    if args.step in ("train_svm", "all"):
        print("\n" + "=" * 60)
        print("STEP 2a — Training SVM on Landmark Features")
        print("=" * 60)
        from train_landmark import train as train_svm
        train_svm()

    # ── Train CNN ──
    if args.step in ("train_cnn", "all"):
        print("\n" + "=" * 60)
        print("STEP 2b — Training CNN on Dataset Images")
        print("=" * 60)
        from train_cnn import train as train_cnn
        train_cnn()

    # ── Evaluate ──
    if args.step in ("evaluate", "all"):
        print("\n" + "=" * 60)
        print("STEP 3 — Evaluation & Error Analysis")
        print("=" * 60)
        from evaluate import evaluate
        evaluate()

    # ── Real-time (not run in 'all' mode — requires webcam) ──
    if args.step == "realtime":
        print("\n" + "=" * 60)
        print(f"STEP 4 — Real-Time Gesture Recognition ({args.mode.upper()})")
        print("=" * 60)
        from real_time import run_cnn_mode, run_svm_mode
        if args.mode == "svm":
            run_svm_mode()
        else:
            run_cnn_mode()

    # ── Air writing (not run in 'all' mode) ──
    if args.step == "airwrite":
        print("\n" + "=" * 60)
        print("STEP 5 — Air Writing Demo")
        print("=" * 60)
        from air_writing import run_air_writing
        run_air_writing()

    if args.step == "all":
        print("\n" + "=" * 60)
        print("✅  All offline steps complete.")
        print("Run real-time:  python main.py --step realtime")
        print("Run air-write:  python main.py --step airwrite")
        print("=" * 60)


if __name__ == "__main__":
    main()
