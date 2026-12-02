
### parity:1:2 [parity_1_2]  (35,072 unknowns, depth 2, d = 16)

| method | status | runs | total s | setup s | solve s | its | peak MiB | full res_inf | Δρ₀ vs ref | Δ all ADOs vs ref |
|---|---|---|---|---|---|---|---|---|---|---|
| full GMRES + BJ | **not converged** | 1 | 77.3 | 0.714 | 76.6 | 5000 | 304.5 | 4e-06 | 3.1e-05 | 3.1e-05 |
| reduced GMRES + BJ(S) | converged | 3 | 3.18 | 0.536 | 2.65 | 472 | 292.5 | 2.3e-13 | 1.4e-12 | 1.4e-12 |
| two-level (0,0) | converged | 3 | 0.638 | 0.525 | 0.107 | 10 | 268 | 9.4e-15 | 3.2e-14 | 3.2e-14 |
| two-level (1,1) | converged | 3 | 1.92 | 1.73 | 0.189 | 5 | 377.9 | 1e-14 | 4.2e-14 | 4.2e-14 |
| two-level (2,2) | converged | 3 | 3.08 | 2.84 | 0.254 | 4 | 377.9 | 1.5e-16 | 4.6e-16 | 4.6e-16 |
| R2 refine m=0 | converged | 3 | 0.569 | 0.5 | 0.0779 | 10 | 268.1 | 3.6e-14 | 1.6e-13 | 1.6e-13 |
| R2 refine m=1 | converged | 3 | 1.87 | 1.73 | 0.149 | 5 | 377.8 | 4.2e-14 | 1e-13 | 1e-13 |
| R2 refine m=2 (ref) | converged | 3 | 3.17 | 2.99 | 0.18 | 4 | 377.9 | 1.4e-16 | 0 | 0 |

### bosonic:0.1:5 [bosonic_0.1_5]  (32,256 unknowns, depth 5, d = 16)

| method | status | runs | total s | setup s | solve s | its | peak MiB | full res_inf | Δρ₀ vs ref | Δ all ADOs vs ref |
|---|---|---|---|---|---|---|---|---|---|---|
| full GMRES + BJ | **not converged** | 1 | 177 | 2.49 | 175 | 5000 | 1135 | 0.054 | 0.64 | 0.64 |
| reduced GMRES + BJ(S) | **not converged** | 1 | 170 | 2.63 | 168 | 5000 | 921.8 | 0.048 | 0.64 | 0.64 |
| two-level (0,0) | converged | 3 | 39.7 | 38.3 | 1.3 | 7 | 1712 | 1.4e-14 | 7.3e-14 | 7.3e-14 |
| two-level (1,1) | converged | 3 | 88.4 | 87 | 1.33 | 4 | 2879 | 3.3e-15 | 9.8e-15 | 9.8e-15 |
| two-level (2,2) | converged | 3 | 167 | 165 | 1.51 | 3 | 3754 | 6.1e-15 | 9.6e-15 | 9.6e-15 |
| R2 refine m=0 | converged | 3 | 41.6 | 40.3 | 1.17 | 7 | 1712 | 2e-14 | 1.3e-13 | 1.3e-13 |
| R2 refine m=1 | converged | 3 | 96.9 | 95.8 | 0.972 | 4 | 2879 | 1.2e-15 | 1.6e-14 | 1.6e-14 |
| R2 refine m=2 (ref) | converged | 3 | 194 | 192 | 1.05 | 3 | 3754 | 1.9e-16 | 0 | 0 |

### bosonic:0.5:5 [bosonic_0.5_5]  (32,256 unknowns, depth 5, d = 16)

| method | status | runs | total s | setup s | solve s | its | peak MiB | full res_inf | Δρ₀ vs ref | Δ all ADOs vs ref |
|---|---|---|---|---|---|---|---|---|---|---|
| full GMRES + BJ | **not converged** | 1 | 222 | 3.9 | 218 | 5000 | 1135 | 0.23 | – | – |
| reduced GMRES + BJ(S) | **not converged** | 1 | 206 | 5.36 | 201 | 5000 | 921.6 | 0.23 | – | – |
| two-level (0,0) | converged | 3 | 44.6 | 42.2 | 2.61 | 15 | 1738 | 2.3e-14 | – | – |
| two-level (1,1) | converged | 3 | 131 | 128 | 3.57 | 8 | 3059 | 7.3e-14 | – | – |
| two-level (2,2) | converged | 3 | 224 | 221 | 3.41 | 6 | 3979 | 1.4e-14 | – | – |
| R2 refine m=0 | converged | 3 | 42.9 | 40.9 | 2.06 | 15 | 1736 | 1.5e-13 | – | – |
| R2 refine m=1 | converged | 3 | 133 | 130 | 3.07 | 9 | 3058 | 6.1e-14 | – | – |
| R2 refine m=2 | converged | 2 | 242 | 240 | 2.13 | 6 | 3979 | 6.5e-14 | – | – |
