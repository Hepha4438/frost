# audit/

Kiểm tra mã release so với mã gốc (không đổi phép tính). Mỗi file test/diff ghi mục đích ở đầu file.

## scgpt_worker chết lần đầu trên Mac (test_07a_scgpt_small.py) — GIẢ THUYẾT, CHƯA CHỨNG MINH

Lần chạy đầu sau khi máy reset thoát với CalledProcessError, không ghi được mã thoát. `test_07a_scgpt_cold.py`
chạy lại các điều kiện "cache nguội" (xóa __pycache__, file `_job_*.pkl`/`_tmp_*.h5ad` cũ cắt dở, out_dir chưa tồn tại):
tất cả mã thoát 0. Điều kiện duy nhất tái hiện lỗi: hai lần chạy cùng out_dir chồng nhau (tiến trình đầu xóa
`_job_*.pkl`, tiến trình kia FileNotFoundError, hoặc khóa HDF5 trên `_tmp_*.h5ad`). Giả thuyết: lần chết đầu do hai
lần chạy test chồng nhau. Không có bằng chứng trực tiếp. Biện pháp: file job đặt tên theo PID; `compute_masked_scgpt_folds_isolated`
in mã thoát và đuôi log, thử lại 1 lần khi timeout hoặc mã thoát khác 0.
