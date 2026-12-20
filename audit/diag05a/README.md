# diag05a — chẩn đoán 3 chiều của 05a (KHÔNG phải kernel release)

Mục tiêu: trên Kaggle hôm nay, chạy NGUYÊN code metric gốc (research/scripts: run11.metrics_pack, run05c.cross_assay_ci, run45.transferred_labels / st_chuan / spatial_graph / pas)
và code release (frost.metrics) trên CÙNG đầu vào, 5 cặp x 8 arm, seed 0. Kết hợp với số cũ (per_seed_25pairs.csv) và số 05a v3 (kernel đã chạy) thành 3 chiều.

Cặp: idx 5 hrtav14, 7 hrtah6, 10 COAD VisiumHD FFPE, 21 nTMA Prostate, 23 tTMA2 Lymphoma. Mỗi cặp một tiến trình riêng (fresh process), OMP/MKL/OPENBLAS=4, không NN_JOBS (như 05a).
Mỗi (cặp, arm): md5 của Fx, nhãn, H, ref, eval idx (gốc và release), tập q, Fs; thành phần ilisi, clisi, kbet, nmi, ari, asw, bras, graph_conn, iso_labels, batch_v2, bio_v2, total_v2, xfer, st_ari, pas_pred/true/abs_dev, pas10; md5 nhãn dự đoán.
Kết quả JSON từng (cặp, arm) trong out_diag05a (resume được).

Mac (1 luồng, nice 19): mac_md5/ (md5 Fx/nhãn/H/ref/idx/Fs của hrtav14, không chạy metric), mac_smoke/ (hrtav14 raw, kbet/ilisi/graph_conn stub ở cả hai phía: orig == rel ở mọi cột kể cả pas, st_ari, xfer, bras).

## "Code gốc" = gói script của kernel đã sinh số trong bài (không phải research/scripts hiện tại)

Mỗi cặp dùng ORIG_DIR riêng, dựng từ gói base64 nhúng trong notebook đã đẩy của kernel gốc (kaggle_push/), theo source_dir trong per_seed_25pairs:
cặp 5 hrtav14 = tmp_b_hrtav14 (b_hrtav14/144-hrtav14-base), cặp 7 hrtah6 = tmp_b_hrtah6 (b_hrtah6/144-hrtah6-base), cặp 10 COAD VisiumHD FFPE = tmp_w143_a (143a/143a-usher),
cặp 21 nTMA Prostate = tmp_w144_tmaprostate (b_tmaprostate/144-tmaprostate-base), cặp 23 tTMA2 Lymphoma = tmp_w144_t2nonhodgkinslymph (b_t2nonhodgkinslymph/144-t2nonhodgkinslymph-base).
Bảng hash từng module (30 module trong bao đóng import của run45/run05c/run11) so với research/scripts: `orig_vs_research_table.md` (+ `orig_manifest.json`).
26/30 module giống hệt hoặc chỉ khác dòng cuối ở cả 5 kernel. Khác nội dung:
- run45.py (cả 5 kernel khác research, 3 biến thể: f6a11b29 hrtav14/hrtah6; 0bc2db00 COAD FFPE/t2 Lymphoma; 9c57db84 nTMA Prostate): so từng định nghĩa cấp module bằng ast, mọi hàm chấm điểm (transferred_labels, st_chuan, st_metrics, pas, pas_chuan, spatial_graph, ...) GIỐNG HỆT. Chỉ khác: hằng D5_FAST/TIME105/KTMUOT và hàm _time105 (chỉ có ở research), TRN_ABL (cờ), report (nTMA Prostate), và thân part_b: research thêm nhánh `if TIME105`, thủ tục D5_FAST (mặc định tắt) và khối chẩn đoán KTMUOT (mặc định tắt). Các nhánh đó không chạy ở cấu hình chấm điểm.
- run04.py: chỉ cặp 10 (143a) khác: research có `SCEN1 = ... or TISSUE.startswith("cv")` (đường nạp dữ liệu lite của Cervilla/TMA/Heart), bản 143a không có; cặp 5/7/21/23 giống research.
- run04b.py: cặp 10, 21, 23 khác research ở khối `_S1_LAB` (nhãn thô cv*/cvhrt*), chỉ ảnh hưởng nhãn thô gộp lúc nạp dữ liệu; diag lấy nhãn gộp từ ngữ cảnh release (frost.data_prep) dùng chung cho cả hai phía.
- run26d.py: cặp 5/7/21/23 khác (đường tìm thư mục lite), không dính chấm điểm.
Smoke Mac (1 luồng, nice 19, kbet/ilisi/graph_conn stub ở cả hai phía, arm raw) với đúng gói gốc của từng cặp: cặp 5 hrtav14 và cặp 21 nTMA Prostate, gốc == release ở mọi cột (mac_smoke/).

## Nhãn thô và nhãn gộp: run04b gốc của từng cặp vs release (Mac, 1 luồng, chỉ phần nạp nhãn; mac_labels.py, mac_labels/)

| cặp | bên | n | raw_equal | coarse_equal | md5 raw (gốc = release) | md5 gộp (gốc = release) | lớp gộp |
|---|---|---|---|---|---|---|---|
| COAD VisiumHD FFPE | q | 40383 | True | True | 5eba7f37e753 = 5eba7f37e753 | 4c537ee2cddc = 4c537ee2cddc | Endothelial, Epithelial, Lymphoid, Myeloid, Plasma, Stromal |
| COAD VisiumHD FFPE | r | 45121 | True | True | 48eb21f9512c = 48eb21f9512c | cf2104c77acb = cf2104c77acb | Endothelial, Epithelial, Lymphoid, Myeloid, Plasma, Stromal |
| nTMA Prostate (CosMx) | q | 6759 | True | True | 3e9203658020 = 3e9203658020 | 3e9203658020 = 3e9203658020 | B, T/NK, endothelial, epithelial, myeloid, stromal |
| nTMA Prostate (CosMx) | r | 13023 | True | True | 8f639b7c5782 = 8f639b7c5782 | 8f639b7c5782 = 8f639b7c5782 | B, T/NK, endothelial, epithelial, myeloid, stromal |
| tTMA2 Lymphoma (CosMx) | q | 11488 | True | True | 13cff498220b = 13cff498220b | 13cff498220b = 13cff498220b | B, T/NK, endothelial, epithelial, myeloid, stromal |
| tTMA2 Lymphoma (CosMx) | r | 21196 | True | True | 0a0734514066 = 0a0734514066 | 0a0734514066 = 0a0734514066 | B, T/NK, endothelial, epithelial, myeloid, stromal |

Kết luận: 3/3 cặp có khối `_S1_LAB`/COARSE khác research (COAD FFPE, nTMA Prostate, tTMA2 Lymphoma): nhãn thô và nhãn gộp của run04.load_assay + run04b.to_coarse gốc BẰNG nhãn release (lab_q, lab_r, lab_q_c, lab_r_c) cho cả q và r.

## Vòng 2 — kernel NHỎ cho 19 cặp lệch (frost-diag-05a-orig-vs-release_small.ipynb)
Chỉ đạo (owner/FROST): chẩn đoán Kaggle chỉ dùng input nhỏ. `N_SUB=1500`: mỗi cặp lấy cố định 1500 query + 1500 target (RandomState(0), `choice` không hoàn lại, sort; H = các ô H nằm trong 1500 query; S lọc theo lớp có mặt trong H-subsample và r-subsample), cùng mảng cho phía GỐC (gói script nhúng của đúng kernel ra số của từng cặp) và RELEASE, 8 arm (map Fs cắt `[sel_q]`). Mọi thành phần: ilisi, clisi, kbet, nmi, ari, asw, bras, graph_conn, iso_labels, batch_v2, bio_v2, total_v2, xfer, st_ari, pas_pred/true/abs_dev, pas10. Tiêu chí: gốc == release bit-level ở mọi (cặp, arm, thành phần).
Cặp: 1,2,3,4,5,6,7,8,10,12,13,16,17,18,20,21,22,23,24 (4 = hrtah1, 18 = HCC VisiumHD FFPE thêm cho đủ 19 cặp lệch). Build: `python build_diag05a.py <pairs> _small 1500`.
Nguồn gói gốc: 1,2→143d; 3→143e; 4→144-hrtah1-base; 5→144-hrtav14-base; 6→144-hrtd8-base; 7→144-hrtah6-base; 8,10→143a; 12,13→143b; 16,17,18→143c; 20→144-tmaovarian; 21→144-tmaprostate; 22→144-t2kidney; 23→144-t2nonhodgkinslymph; 24→144-t1crc. Bảng module: `orig_vs_research_table_small.md`.
Lung13 (3): per_seed_25pairs ghi 2 nguồn (`tmp_w143_e`, `tmp_v_45e-usher_6`); `tmp_v_45e-usher_6` chỉ có log (chạy 2026-12-01 20:36), bản notebook của 45e-usher (kaggle_push/pull_45e) có cùng cấu trúc; kernel nhỏ dùng gói 143e-usher. Nguồn 45e được ghi ở đây.
Smoke Mac (1 luồng, nice 19, không stub, arm raw/MNN-ref/FROST_1.0.5) cặp 5 và 21 với gói gốc của chính cặp: gốc == release ở mọi cột (mac_small/). Cặp scGPT (1,2,13,18) chưa smoke được trên Mac (không có embedding cục bộ).

## Kết quả diag05a v1 (cỡ đầy đủ, Kaggle 2026-12-20, 5 cặp x 8 arm; results_v1/)
GỐC (gói script nhúng của kernel ra số từng cặp) vs RELEASE trên cùng mảng, cùng env 05a v3: `unequal` rỗng ở 40/40 (cặp, arm), mọi thành phần (ilisi, clisi, kbet, nmi, ari, asw, bras, graph_conn, iso_labels, batch_v2, bio_v2, total_v2, xfer, st_ari, pas_pred/true/abs_dev, pas10). Release == 05a v3 ở 4 chữ số cho 6 chỉ số chính (240/240 giá trị). Bảng 3 chiều: results_v1/threeway.csv (pair, arm, metric, orig, rel, v3, old).

## Ghi chú kBET / ARPACK (scib-metrics 0.6.2) và NaN một lớp
- `kbet_per_label` -> `diffusion_nn` -> `scipy.sparse.linalg.eigsh(matrix, k, which, ncv)` không truyền `v0`: vector khởi đầu ARPACK ngẫu nhiên, trạng thái tiến theo lịch sử gọi trong tiến trình. Gốc và release dùng cùng hàm; trong kernel nhỏ gốc chạy trước release cùng tiến trình nên lịch sử khác nhau, kbet/batch_v2/total_v2 có thể lệch ở tập con nhỏ kém điều kiện (không quyết định). Chứng cứ Mac (cặp 10, N_SUB=1500, 1 luồng; mac_kbet/): gọi lặp một tiến trình raw kbet 0.0976/0.0756/0.0976 (cả hai phía); hai tiến trình riêng (SIDE=orig, SIDE=rel) bằng nhau 8/8 arm; EIGSH_V0=1 -> 6 lần gọi cùng 0.0976. Không thêm v0 vào code release.
- Cặp 18 (HCC VisiumHD FFPE): subsample 1 lớp (Hepatocyte) -> clisi/bio_v2/total_v2 = NaN cả hai phía (mac_kbet/clisi_single.py); phép so của diag dùng NaN-aware (`_same`) từ bản local, kernel nhỏ đang chạy dùng `!=` nên được tính lại offline.

## Kết quả kernel nhỏ 19 cặp (hepha3107/frost-diag-05a-small, 2026-12-20; results_small/)
152 (cặp, arm) = 19 cặp x 8 arm, N_SUB=1500, tính `unequal` NaN-aware (orig_vs_rel_nan_aware.csv): 150 bằng ở MỌI thành phần; 2 chỉ lệch kbet/batch_v2/total_v2 ("ARPACK, không quyết định"): cặp 10 COAD VisiumHD FFPE FROST_1.0.5 (kbet 0.8701 vs 0.8745), cặp 22 tTMA2 Kidney FROST_1.0.3 (kbet 0.7646 vs 0.7775); 0 chỗ lệch ở thành phần khác. Cặp 18: clisi/bio_v2/total_v2 = NaN cả hai phía (1 lớp). Cặp scGPT (1,2,13,18) chạy không lỗi. Fx_full md5: results_small/Fx_full_md5.json.
