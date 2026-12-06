# RQ2 — Deep Learning có tốt hơn Machine Learning truyền thống?

Mô hình: ML1: ml1_xdawn_lda; ML2: ml2_erp_svm; ML3: xgboost; DL1: ms_cnn_bigru; DL2: p300_atcnet.

Đơn vị ghép cặp là subject. Within lấy trung bình 5 folds/subject; LOSO lấy một điểm/subject. Không xem 195 folds Within là 195 mẫu độc lập.
Friedman và Wilcoxon signed-rank hai phía; alpha=0.05. Holm-Bonferroni áp dụng cho 10 cặp, riêng mỗi protocol × metric × cohort. Kết luận post-hoc yêu cầu cả Friedman và p_Holm < alpha.
Wilcoxon: xấp xỉ chuẩn có xử lý ties, bỏ chênh lệch bằng 0; làm tròn chênh lệch đến 12 chữ số thập phân trước khi xếp hạng.

Sensitivity chỉ lọc subject đánh giá từ kết quả đã có, không huấn luyện lại:
- drop37: loại sub-07, sub-10.
- hit31: loại sub-01, sub-07, sub-08, sub-09, sub-10, sub-25, sub-29, sub-30.

## full39 / within / roc_auc (N=39)

Friedman χ²=15.5282, p=0.00372221; Kendall W=0.0995.

| Mô hình | Mean ± SD | Mean rank (1 = tốt nhất) |
|---|---:|---:|
| ML1 | 0.9571 ± 0.0715 | 2.462 |
| ML2 | 0.9466 ± 0.0608 | 3.718 |
| ML3 | 0.9653 ± 0.0381 | 3.000 |
| DL1 | 0.9595 ± 0.0462 | 3.205 |
| DL2 | 0.9622 ± 0.0446 | 2.615 |

| Cặp (A − B) | Chênh lệch mean | p raw | p Holm | Post-hoc |
|---|---:|---:|---:|---|
| ML1 − ML2 | +0.0105 | 0.00525455 | 0.0420364 | Có khác biệt |
| ML1 − ML3 | -0.0081 | 0.780168 | 1 | Chưa đủ bằng chứng |
| ML1 − DL1 | -0.0023 | 0.394628 | 1 | Chưa đủ bằng chứng |
| ML1 − DL2 | -0.0050 | 0.685702 | 1 | Chưa đủ bằng chứng |
| ML2 − ML3 | -0.0187 | 0.00282311 | 0.025408 | Có khác biệt |
| ML2 − DL1 | -0.0129 | 0.0264973 | 0.185481 | Chưa đủ bằng chứng |
| ML2 − DL2 | -0.0156 | 0.00245987 | 0.0245987 | Có khác biệt |
| ML3 − DL1 | +0.0058 | 0.214238 | 1 | Chưa đủ bằng chứng |
| ML3 − DL2 | +0.0031 | 0.394628 | 1 | Chưa đủ bằng chứng |
| DL1 − DL2 | -0.0027 | 0.118062 | 0.708372 | Chưa đủ bằng chứng |

**Trả lời RQ2 cho tổ hợp này:**
- DL tốt hơn ở các cặp: DL2 > ML2.
- Không kết luận chung rằng mọi DL đều tốt hơn mọi ML.

## full39 / within / bal_acc (N=39)

Friedman χ²=23.3436, p=0.000108104; Kendall W=0.1496.

| Mô hình | Mean ± SD | Mean rank (1 = tốt nhất) |
|---|---:|---:|
| ML1 | 0.8654 ± 0.0991 | 3.538 |
| ML2 | 0.8724 ± 0.0693 | 3.692 |
| ML3 | 0.8944 ± 0.0491 | 2.923 |
| DL1 | 0.8996 ± 0.0591 | 2.590 |
| DL2 | 0.9036 ± 0.0621 | 2.256 |

| Cặp (A − B) | Chênh lệch mean | p raw | p Holm | Post-hoc |
|---|---:|---:|---:|---|
| ML1 − ML2 | -0.0070 | 0.812475 | 0.812475 | Chưa đủ bằng chứng |
| ML1 − ML3 | -0.0290 | 0.0402295 | 0.201147 | Chưa đủ bằng chứng |
| ML1 − DL1 | -0.0342 | 0.000485286 | 0.00388229 | Có khác biệt |
| ML1 − DL2 | -0.0382 | 0.00016463 | 0.00148167 | Có khác biệt |
| ML2 − ML3 | -0.0220 | 0.00597528 | 0.0358517 | Có khác biệt |
| ML2 − DL1 | -0.0272 | 0.000511245 | 0.00388229 | Có khác biệt |
| ML2 − DL2 | -0.0312 | 0.000147192 | 0.00147192 | Có khác biệt |
| ML3 − DL1 | -0.0052 | 0.3356 | 0.810805 | Chưa đủ bằng chứng |
| ML3 − DL2 | -0.0092 | 0.0558974 | 0.22359 | Chưa đủ bằng chứng |
| DL1 − DL2 | -0.0040 | 0.270268 | 0.810805 | Chưa đủ bằng chứng |

**Trả lời RQ2 cho tổ hợp này:**
- DL tốt hơn ở các cặp: DL1 > ML1; DL2 > ML1; DL1 > ML2; DL2 > ML2.
- Không kết luận chung rằng mọi DL đều tốt hơn mọi ML.

## full39 / loso / roc_auc (N=39)

Friedman χ²=108.3487, p=1.63724e-22; Kendall W=0.6945.

| Mô hình | Mean ± SD | Mean rank (1 = tốt nhất) |
|---|---:|---:|
| ML1 | 0.9374 ± 0.0556 | 4.205 |
| ML2 | 0.9330 ± 0.0551 | 4.564 |
| ML3 | 0.9709 ± 0.0296 | 2.615 |
| DL1 | 0.9746 ± 0.0320 | 1.974 |
| DL2 | 0.9778 ± 0.0295 | 1.641 |

| Cặp (A − B) | Chênh lệch mean | p raw | p Holm | Post-hoc |
|---|---:|---:|---:|---|
| ML1 − ML2 | +0.0044 | 0.162865 | 0.162865 | Chưa đủ bằng chứng |
| ML1 − ML3 | -0.0335 | 2.08877e-07 | 1.25326e-06 | Có khác biệt |
| ML1 − DL1 | -0.0372 | 3.26399e-07 | 1.63199e-06 | Có khác biệt |
| ML1 − DL2 | -0.0404 | 5.68315e-08 | 5.2553e-07 | Có khác biệt |
| ML2 − ML3 | -0.0378 | 5.68315e-08 | 5.2553e-07 | Có khác biệt |
| ML2 − DL1 | -0.0416 | 1.23024e-07 | 8.61171e-07 | Có khác biệt |
| ML2 − DL2 | -0.0448 | 5.2553e-08 | 5.2553e-07 | Có khác biệt |
| ML3 − DL1 | -0.0037 | 0.0083521 | 0.0250563 | Có khác biệt |
| ML3 − DL2 | -0.0069 | 0.00525455 | 0.0210182 | Có khác biệt |
| DL1 − DL2 | -0.0032 | 0.0316289 | 0.0632578 | Chưa đủ bằng chứng |

**Trả lời RQ2 cho tổ hợp này:**
- DL tốt hơn ở các cặp: DL1 > ML1; DL2 > ML1; DL1 > ML2; DL2 > ML2; DL1 > ML3; DL2 > ML3.
- Cả hai DL tốt hơn cả ba ML trong tổ hợp này.

## full39 / loso / bal_acc (N=39)

Friedman χ²=60.6881, p=2.07926e-12; Kendall W=0.3890.

| Mô hình | Mean ± SD | Mean rank (1 = tốt nhất) |
|---|---:|---:|
| ML1 | 0.8610 ± 0.0790 | 3.962 |
| ML2 | 0.8515 ± 0.0772 | 4.064 |
| ML3 | 0.8922 ± 0.0634 | 2.872 |
| DL1 | 0.9088 ± 0.0674 | 2.128 |
| DL2 | 0.9147 ± 0.0633 | 1.974 |

| Cặp (A − B) | Chênh lệch mean | p raw | p Holm | Post-hoc |
|---|---:|---:|---:|---|
| ML1 − ML2 | +0.0094 | 0.320512 | 0.388702 | Chưa đủ bằng chứng |
| ML1 − ML3 | -0.0312 | 0.00461329 | 0.0184532 | Có khác biệt |
| ML1 − DL1 | -0.0478 | 6.57594e-05 | 0.000394556 | Có khác biệt |
| ML1 − DL2 | -0.0537 | 5.03595e-06 | 3.52517e-05 | Có khác biệt |
| ML2 − ML3 | -0.0407 | 2.74705e-06 | 2.19764e-05 | Có khác biệt |
| ML2 − DL1 | -0.0572 | 1.37614e-06 | 1.23853e-05 | Có khác biệt |
| ML2 − DL2 | -0.0632 | 1.79727e-07 | 1.79727e-06 | Có khác biệt |
| ML3 − DL1 | -0.0166 | 0.0221015 | 0.0663044 | Chưa đủ bằng chứng |
| ML3 − DL2 | -0.0225 | 0.00245987 | 0.0122994 | Có khác biệt |
| DL1 − DL2 | -0.0060 | 0.194351 | 0.388702 | Chưa đủ bằng chứng |

**Trả lời RQ2 cho tổ hợp này:**
- DL tốt hơn ở các cặp: DL1 > ML1; DL2 > ML1; DL1 > ML2; DL2 > ML2; DL2 > ML3.
- Không kết luận chung rằng mọi DL đều tốt hơn mọi ML.

## Giới hạn diễn giải
Kết luận chỉ áp dụng cho 5 mô hình, dataset và giao thức đang xét; không chứng minh ưu thế phổ quát của một họ mô hình. Không gộp Within và LOSO, không chọn mô hình theo kết quả kiểm định. Không hiệu chỉnh chéo giữa metrics/protocols/cohorts; sensitivity là phân tích bổ sung. Wilcoxon giả định phân phối chênh lệch ghép cặp đối xứng quanh vị trí trung tâm. Các tập huấn luyện LOSO chồng lấp nên các score có thể phụ thuộc; p-value cần được diễn giải với giới hạn này.
