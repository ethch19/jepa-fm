import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from jepa_fm.data.radiomics import main  # noqa: E402

if __name__ == "__main__":
    main()
