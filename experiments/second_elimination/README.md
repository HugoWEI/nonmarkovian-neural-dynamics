# Approximate second elimination: numerical checks of Appendix B

The original scripts and raw outputs of these checks were not archived. They were
regenerated on 2 December 2026 with the repository's own solver code
(`src/nonmarkovian_neural_dynamics/two_level.py`) on the 2-core cloud VM of the
manuscript (Python 3.13, NumPy 2.5.3, SciPy 1.18.1, QuTiP 5.3.1, one BLAS thread);
Appendix B quotes the regenerated values.

    OPENBLAS_NUM_THREADS=1 python experiments/second_elimination/regenerate_appB.py a1_3
    OPENBLAS_NUM_THREADS=1 python experiments/second_elimination/regenerate_appB.py a3_3 t1_4 a3_4 a7_3 t3_3 --r2ex
    OPENBLAS_NUM_THREADS=1 python experiments/second_elimination/regenerate_appB.py a5_4
    python experiments/second_elimination/summarise_appB.py

`results.jsonl` holds one record per (case, Neumann order) and one per exact second Schur
complement (`R2ex`). Total run time is under one minute.
