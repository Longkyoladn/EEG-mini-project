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

## drop37 / within / roc_auc (N=37)

Friedman χ²=17.0811, p=0.00186407; Kendall W=0.1154.

| Mô hình | Mean ± SD | Mean rank (1 = tốt nhất) |
|---|---:|---:|
| ML1 | 0.9689 ± 0.0393 | 2.324 |
| ML2 | 0.9546 ± 0.0420 | 3.757 |
| ML3 | 0.9715 ± 0.0212 | 3.027 |
| DL1 | 0.9663 ± 0.0310 | 3.189 |
| DL2 | 0.9672 ± 0.0365 | 2.703 |

| Cặp (A − B) | Chênh lệch mean | p raw | p Holm | Post-hoc |
|---|---:|---:|---:|---|
| ML1 − ML2 | +0.0143 | 0.000427259 | 0.00427259 | Có khác biệt |
| ML1 − ML3 | -0.0026 | 0.385689 | 1 | Chưa đủ bằng chứng |
| ML1 − DL1 | +0.0026 | 0.141315 | 0.847888 | Chưa đủ bằng chứng |
| ML1 − DL2 | +0.0017 | 0.308524 | 1 | Chưa đủ bằng chứng |
| ML2 − ML3 | -0.0169 | 0.00405389 | 0.036485 | Có khác biệt |
| ML2 − DL1 | -0.0117 | 0.0315714 | 0.221 | Chưa đủ bằng chứng |
| ML2 − DL2 | -0.0126 | 0.00617838 | 0.0494271 | Có khác biệt |
| ML3 − DL1 | +0.0052 | 0.353508 | 1 | Chưa đủ bằng chứng |
| ML3 − DL2 | +0.0043 | 0.623919 | 1 | Chưa đủ bằng chứng |
| DL1 − DL2 | -0.0009 | 0.254697 | 1 | Chưa đủ bằng chứng |

**Trả lời RQ2 cho tổ hợp này:**
- DL tốt hơn ở các cặp: DL2 > ML2.
- Không kết luận chung rằng mọi DL đều tốt hơn mọi ML.

## hit31 / within / roc_auc (N=31)

Friedman χ²=13.5484, p=0.00888506; Kendall W=0.1093.

| Mô hình | Mean ± SD | Mean rank (1 = tốt nhất) |
|---|---:|---:|
| ML1 | 0.9712 ± 0.0376 | 2.194 |
| ML2 | 0.9597 ± 0.0359 | 3.581 |
| ML3 | 0.9746 ± 0.0151 | 3.065 |
| DL1 | 0.9670 ± 0.0294 | 3.290 |
| DL2 | 0.9674 ± 0.0376 | 2.871 |

| Cặp (A − B) | Chênh lệch mean | p raw | p Holm | Post-hoc |
|---|---:|---:|---:|---|
| ML1 − ML2 | +0.0114 | 0.00539071 | 0.0539071 | Chưa đủ bằng chứng |
| ML1 − ML3 | -0.0035 | 0.327171 | 1 | Chưa đủ bằng chứng |
| ML1 − DL1 | +0.0042 | 0.0626494 | 0.501195 | Chưa đủ bằng chứng |
| ML1 − DL2 | +0.0037 | 0.131316 | 0.787894 | Chưa đủ bằng chứng |
| ML2 − ML3 | -0.0149 | 0.00864108 | 0.0777697 | Chưa đủ bằng chứng |
| ML2 − DL1 | -0.0072 | 0.272464 | 1 | Chưa đủ bằng chứng |
| ML2 − DL2 | -0.0077 | 0.0714067 | 0.501195 | Chưa đủ bằng chứng |
| ML3 − DL1 | +0.0077 | 0.189194 | 0.945968 | Chưa đủ bằng chứng |
| ML3 − DL2 | +0.0072 | 0.984365 | 1 | Chưa đủ bằng chứng |
| DL1 − DL2 | -0.0005 | 0.399423 | 1 | Chưa đủ bằng chứng |

**Trả lời RQ2 cho tổ hợp này:**
- Chưa đủ bằng chứng kết luận DL tốt hơn ML; không đồng nghĩa tương đương.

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

## drop37 / within / bal_acc (N=37)

Friedman χ²=20.8649, p=0.000336815; Kendall W=0.1410.

| Mô hình | Mean ± SD | Mean rank (1 = tốt nhất) |
|---|---:|---:|
| ML1 | 0.8805 ± 0.0740 | 3.459 |
| ML2 | 0.8810 ± 0.0532 | 3.703 |
| ML3 | 0.9012 ± 0.0367 | 3.000 |
| DL1 | 0.9076 ± 0.0463 | 2.541 |
| DL2 | 0.9101 ± 0.0557 | 2.297 |

| Cặp (A − B) | Chênh lệch mean | p raw | p Holm | Post-hoc |
|---|---:|---:|---:|---|
| ML1 − ML2 | -0.0005 | 0.745669 | 0.874384 | Chưa đủ bằng chứng |
| ML1 − ML3 | -0.0207 | 0.101659 | 0.406637 | Chưa đủ bằng chứng |
| ML1 − DL1 | -0.0272 | 0.00141904 | 0.0099333 | Có khác biệt |
| ML1 − DL2 | -0.0296 | 0.000478477 | 0.00430629 | Có khác biệt |
| ML2 − ML3 | -0.0202 | 0.0115057 | 0.0690342 | Chưa đủ bằng chứng |
| ML2 − DL1 | -0.0266 | 0.000706946 | 0.00565557 | Có khác biệt |
| ML2 − DL2 | -0.0291 | 0.000253771 | 0.00253771 | Có khác biệt |
| ML3 − DL1 | -0.0065 | 0.242328 | 0.726985 | Chưa đủ bằng chứng |
| ML3 − DL2 | -0.0089 | 0.0738204 | 0.369102 | Chưa đủ bằng chứng |
| DL1 − DL2 | -0.0025 | 0.437192 | 0.874384 | Chưa đủ bằng chứng |

**Trả lời RQ2 cho tổ hợp này:**
- DL tốt hơn ở các cặp: DL1 > ML1; DL2 > ML1; DL1 > ML2; DL2 > ML2.
- Không kết luận chung rằng mọi DL đều tốt hơn mọi ML.

## hit31 / within / bal_acc (N=31)

Friedman χ²=10.2452, p=0.0364944; Kendall W=0.0826.

| Mô hình | Mean ± SD | Mean rank (1 = tốt nhất) |
|---|---:|---:|
| ML1 | 0.8879 ± 0.0727 | 3.323 |
| ML2 | 0.8882 ± 0.0500 | 3.548 |
| ML3 | 0.9041 ± 0.0330 | 3.000 |
| DL1 | 0.9093 ± 0.0466 | 2.710 |
| DL2 | 0.9101 ± 0.0557 | 2.419 |

| Cặp (A − B) | Chênh lệch mean | p raw | p Holm | Post-hoc |
|---|---:|---:|---:|---|
| ML1 − ML2 | -0.0003 | 0.739028 | 1 | Chưa đủ bằng chứng |
| ML1 − ML3 | -0.0163 | 0.367354 | 1 | Chưa đủ bằng chứng |
| ML1 − DL1 | -0.0215 | 0.0230142 | 0.161099 | Chưa đủ bằng chứng |
| ML1 − DL2 | -0.0223 | 0.00914987 | 0.0823489 | Chưa đủ bằng chứng |
| ML2 − ML3 | -0.0159 | 0.0500362 | 0.300217 | Chưa đủ bằng chứng |
| ML2 − DL1 | -0.0211 | 0.0108482 | 0.0867856 | Chưa đủ bằng chứng |
| ML2 − DL2 | -0.0219 | 0.0057253 | 0.057253 | Chưa đủ bằng chứng |
| ML3 − DL1 | -0.0052 | 0.336939 | 1 | Chưa đủ bằng chứng |
| ML3 − DL2 | -0.0060 | 0.189194 | 0.945968 | Chưa đủ bằng chứng |
| DL1 − DL2 | -0.0008 | 0.680686 | 1 | Chưa đủ bằng chứng |

**Trả lời RQ2 cho tổ hợp này:**
- Chưa đủ bằng chứng kết luận DL tốt hơn ML; không đồng nghĩa tương đương.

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

## drop37 / loso / roc_auc (N=37)

Friedman χ²=102.5946, p=2.75642e-21; Kendall W=0.6932.

| Mô hình | Mean ± SD | Mean rank (1 = tốt nhất) |
|---|---:|---:|
| ML1 | 0.9411 ± 0.0516 | 4.189 |
| ML2 | 0.9361 ± 0.0502 | 4.568 |
| ML3 | 0.9718 ± 0.0290 | 2.649 |
| DL1 | 0.9775 ± 0.0254 | 1.946 |
| DL2 | 0.9802 ± 0.0247 | 1.649 |

| Cặp (A − B) | Chênh lệch mean | p raw | p Holm | Post-hoc |
|---|---:|---:|---:|---|
| ML1 − ML2 | +0.0049 | 0.118422 | 0.120696 | Chưa đủ bằng chứng |
| ML1 − ML3 | -0.0307 | 4.87225e-07 | 2.92335e-06 | Có khác biệt |
| ML1 − DL1 | -0.0364 | 7.78192e-07 | 3.89096e-06 | Có khác biệt |
| ML1 − DL2 | -0.0391 | 1.23835e-07 | 1.14021e-06 | Có khác biệt |
| ML2 − ML3 | -0.0357 | 1.23835e-07 | 1.14021e-06 | Có khác biệt |
| ML2 − DL1 | -0.0413 | 2.79337e-07 | 1.95536e-06 | Có khác biệt |
| ML2 − DL2 | -0.0440 | 1.14021e-07 | 1.14021e-06 | Có khác biệt |
| ML3 − DL1 | -0.0057 | 0.0033432 | 0.0100296 | Có khác biệt |
| ML3 − DL2 | -0.0084 | 0.00225081 | 0.00900324 | Có khác biệt |
| DL1 − DL2 | -0.0027 | 0.060348 | 0.120696 | Chưa đủ bằng chứng |

**Trả lời RQ2 cho tổ hợp này:**
- DL tốt hơn ở các cặp: DL1 > ML1; DL2 > ML1; DL1 > ML2; DL2 > ML2; DL1 > ML3; DL2 > ML3.
- Cả hai DL tốt hơn cả ba ML trong tổ hợp này.

## hit31 / loso / roc_auc (N=31)

Friedman χ²=82.6839, p=4.70106e-17; Kendall W=0.6668.

| Mô hình | Mean ± SD | Mean rank (1 = tốt nhất) |
|---|---:|---:|
| ML1 | 0.9418 ± 0.0511 | 4.161 |
| ML2 | 0.9358 ± 0.0499 | 4.548 |
| ML3 | 0.9722 ± 0.0273 | 2.613 |
| DL1 | 0.9776 ± 0.0239 | 2.032 |
| DL2 | 0.9809 ± 0.0221 | 1.645 |

| Cặp (A − B) | Chênh lệch mean | p raw | p Holm | Post-hoc |
|---|---:|---:|---:|---|
| ML1 − ML2 | +0.0059 | 0.0957719 | 0.0957719 | Chưa đủ bằng chứng |
| ML1 − ML3 | -0.0304 | 5.45717e-06 | 3.2743e-05 | Có khác biệt |
| ML1 − DL1 | -0.0358 | 1.13546e-05 | 5.67729e-05 | Có khác biệt |
| ML1 − DL2 | -0.0391 | 1.29613e-06 | 1.17419e-05 | Có khác biệt |
| ML2 − ML3 | -0.0364 | 1.29613e-06 | 1.17419e-05 | Có khác biệt |
| ML2 − DL1 | -0.0418 | 3.10155e-06 | 2.17108e-05 | Có khác biệt |
| ML2 − DL2 | -0.0450 | 1.17419e-06 | 1.17419e-05 | Có khác biệt |
| ML3 − DL1 | -0.0054 | 0.0168127 | 0.0604 | Chưa đủ bằng chứng |
| ML3 − DL2 | -0.0087 | 0.0151 | 0.0604 | Chưa đủ bằng chứng |
| DL1 − DL2 | -0.0033 | 0.0360086 | 0.0720172 | Chưa đủ bằng chứng |

**Trả lời RQ2 cho tổ hợp này:**
- DL tốt hơn ở các cặp: DL1 > ML1; DL2 > ML1; DL1 > ML2; DL2 > ML2.
- Không kết luận chung rằng mọi DL đều tốt hơn mọi ML.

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

## drop37 / loso / bal_acc (N=37)

Friedman χ²=55.7189, p=2.29656e-11; Kendall W=0.3765.

| Mô hình | Mean ± SD | Mean rank (1 = tốt nhất) |
|---|---:|---:|
| ML1 | 0.8653 ± 0.0756 | 3.919 |
| ML2 | 0.8549 ± 0.0740 | 4.054 |
| ML3 | 0.8915 ± 0.0646 | 2.919 |
| DL1 | 0.9117 ± 0.0651 | 2.135 |
| DL2 | 0.9182 ± 0.0591 | 1.973 |

| Cặp (A − B) | Chênh lệch mean | p raw | p Holm | Post-hoc |
|---|---:|---:|---:|---|
| ML1 − ML2 | +0.0104 | 0.267498 | 0.363663 | Chưa đủ bằng chứng |
| ML1 − ML3 | -0.0262 | 0.0115057 | 0.0386928 | Có khác biệt |
| ML1 − DL1 | -0.0464 | 0.000167198 | 0.00100319 | Có khác biệt |
| ML1 − DL2 | -0.0529 | 1.34659e-05 | 9.42615e-05 | Có khác biệt |
| ML2 − ML3 | -0.0366 | 7.18376e-06 | 5.74701e-05 | Có khác biệt |
| ML2 − DL1 | -0.0568 | 3.25369e-06 | 2.92832e-05 | Có khác biệt |
| ML2 − DL2 | -0.0633 | 4.16082e-07 | 4.16082e-06 | Có khác biệt |
| ML3 − DL1 | -0.0202 | 0.00967319 | 0.0386928 | Có khác biệt |
| ML3 − DL2 | -0.0266 | 0.000879358 | 0.00439679 | Có khác biệt |
| DL1 − DL2 | -0.0065 | 0.181832 | 0.363663 | Chưa đủ bằng chứng |

**Trả lời RQ2 cho tổ hợp này:**
- DL tốt hơn ở các cặp: DL1 > ML1; DL2 > ML1; DL1 > ML2; DL2 > ML2; DL1 > ML3; DL2 > ML3.
- Cả hai DL tốt hơn cả ba ML trong tổ hợp này.

## hit31 / loso / bal_acc (N=31)

Friedman χ²=40.0258, p=4.27556e-08; Kendall W=0.3228.

| Mô hình | Mean ± SD | Mean rank (1 = tốt nhất) |
|---|---:|---:|
| ML1 | 0.8646 ± 0.0765 | 3.839 |
| ML2 | 0.8538 ± 0.0762 | 3.968 |
| ML3 | 0.8901 ± 0.0656 | 2.968 |
| DL1 | 0.9107 ± 0.0648 | 2.194 |
| DL2 | 0.9161 ± 0.0602 | 2.032 |

| Cặp (A − B) | Chênh lệch mean | p raw | p Holm | Post-hoc |
|---|---:|---:|---:|---|
| ML1 − ML2 | +0.0108 | 0.357031 | 0.714062 | Chưa đủ bằng chứng |
| ML1 − ML3 | -0.0256 | 0.0311134 | 0.0933401 | Chưa đủ bằng chứng |
| ML1 − DL1 | -0.0461 | 0.00130976 | 0.00785854 | Có khác biệt |
| ML1 − DL2 | -0.0515 | 0.000168199 | 0.00117739 | Có khác biệt |
| ML2 − ML3 | -0.0363 | 5.88708e-05 | 0.000470967 | Có khác biệt |
| ML2 − DL1 | -0.0569 | 4.5801e-05 | 0.000412209 | Có khác biệt |
| ML2 − DL2 | -0.0623 | 5.45717e-06 | 5.45717e-05 | Có khác biệt |
| ML3 − DL1 | -0.0206 | 0.0230142 | 0.0920567 | Chưa đủ bằng chứng |
| ML3 − DL2 | -0.0260 | 0.00396803 | 0.0198402 | Có khác biệt |
| DL1 − DL2 | -0.0054 | 0.377861 | 0.714062 | Chưa đủ bằng chứng |

**Trả lời RQ2 cho tổ hợp này:**
- DL tốt hơn ở các cặp: DL1 > ML1; DL2 > ML1; DL1 > ML2; DL2 > ML2; DL2 > ML3.
- Không kết luận chung rằng mọi DL đều tốt hơn mọi ML.

## Giới hạn diễn giải
Kết luận chỉ áp dụng cho 5 mô hình, dataset và giao thức đang xét; không chứng minh ưu thế phổ quát của một họ mô hình. Không gộp Within và LOSO, không chọn mô hình theo kết quả kiểm định. Không hiệu chỉnh chéo giữa metrics/protocols/cohorts; sensitivity là phân tích bổ sung. Wilcoxon giả định phân phối chênh lệch ghép cặp đối xứng quanh vị trí trung tâm. Các tập huấn luyện LOSO chồng lấp nên các score có thể phụ thuộc; p-value cần được diễn giải với giới hạn này.
