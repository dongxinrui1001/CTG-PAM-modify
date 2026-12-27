"""Run full CTG-PAM on previously segmented StarDist nuclei."""

from scripts.classify_ccg import main


if __name__ == "__main__":
    main(use_ctg=True)
