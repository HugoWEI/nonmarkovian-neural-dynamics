| case | method | runs | end-to-end s | solver s | assembly s | iterations | peak MiB | unknowns | residual | <n_up> |
|---|---|---|---|---|---|---|---|---|---|---|
| anderson:5:4 | HEOM-QUICK2 jacobi | 3 | 2.22 | 1.35 | – | 150 | 21 | 13,492 | 3.0e-12 | 0.5038535958613 |
| anderson:5:4 | HEOM-QUICK2 tfqmr | 3 | 2.42 | 1.51 | – | 200 | 22 | 13,492 | 2.5e-11 | 0.5038535958646 |
| anderson:5:4 | ours compressed | 3 | 0.08 | 0.03 | 0.05 | 6 | 75 | 1,492 | 1.5e-15 | 0.5038535958613 |
| anderson:5:5 | HEOM-QUICK2 jacobi | 3 | 8.35 | 6.41 | – | 150 | 30 | 46,924 | 2.9e-12 | 0.5038577072188 |
| anderson:5:5 | HEOM-QUICK2 tfqmr | 3 | 10.86 | 9.05 | – | 250 | 34 | 46,924 | 6.4e-12 | 0.5038577072188 |
| anderson:5:5 | ours compressed | 3 | 0.22 | 0.09 | 0.13 | 6 | 100 | 7,276 | 7.0e-16 | 0.5038577072197 |
| anderson:7:4 | HEOM-QUICK2 jacobi | 3 | 6.14 | 4.92 | – | 200 | 25 | 39,844 | 9.9e-13 | 0.5039049808647 |
| anderson:7:4 | HEOM-QUICK2 tfqmr | 3 | 6.99 | 5.62 | – | 250 | 28 | 39,844 | 2.5e-12 | 0.5039049808661 |
| anderson:7:4 | ours compressed | 3 | 0.15 | 0.05 | 0.09 | 8 | 83 | 3,396 | 7.2e-16 | 0.5039049808651 |
| anderson:7:5 | HEOM-QUICK2 jacobi | 3 | 35.90 | 31.09 | – | 200 | 59 | 172,324 | 6.6e-12 | 0.5039090814595 |
| anderson:7:5 | HEOM-QUICK2 tfqmr | 3 | 39.17 | 34.41 | – | 250 | 76 | 172,324 | 9.1e-11 | 0.5039090814772 |
| anderson:7:5 | ours compressed | 3 | 0.73 | 0.30 | 0.42 | 8 | 188 | 22,132 | 7.2e-16 | 0.5039090814620 |
| anderson:9:4 | HEOM-QUICK2 jacobi | 3 | 10.71 | 8.88 | – | 150 | 32 | 93,444 | 1.1e-11 | 0.5039101242120 |
| anderson:9:4 | HEOM-QUICK2 tfqmr | 3 | 15.28 | 13.31 | – | 250 | 42 | 93,444 | 1.9e-11 | 0.5039101242120 |
| anderson:9:4 | ours compressed | 3 | 0.31 | 0.11 | 0.19 | 8 | 107 | 6,484 | 8.2e-16 | 0.5039101242163 |
