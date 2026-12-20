Gate gốc (run45._hoc18, trích nguyên văn) vs release (fit_nca_microenv_gate); cột gốc == cột release ở mọi hàng, kèm sa/sb bit-equal.

| spec | cặp | rep | n | dim | real_on | shuf_on | lam_real | w_real | k_real | lam_shuf | w_shuf | k_shuf | sa/sb bit | giây |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 09 | SPATCH OV stereoseq/scgpt | scgpt | 1200 | 512 | False | False | 100.0 | 0.0 | 0 | 100.0 | 0.0 | 0 | bằng | 926 |
| 12 | SPATCH OV stereoseq/pca | pca | 1200 | 50 | True | False | 0.01 | 48.968 | 5 | 100.0 | 0.0 | 0 | bằng | 98 |
| 26 | NSCLC lung13/scgpt | scgpt | 500 | 512 | True | False | 0.1 | 75.711 | 7 | 100.0 | 0.0 | 0 | bằng | 912 |
| 35 | 10x CRC P1 visiumhd/pca | pca | 1200 | 50 | False | False | 100.0 | 0.0 | 0 | 100.0 | 0.0 | 0 | bằng | 123 |
| 65 | nTMA ovarian cosmx/pca | pca | 1200 | 50 | True | False | 1.0 | 19.544 | 6 | 100.0 | 0.0 | 0 | bằng | 88 |
| 74 | tim hrtd8 q/pca | pca | 1200 | 50 | False | False | 100.0 | 0.0 | 0 | 100.0 | 0.0 | 0 | bằng | 104 |
