# P1 - Phân loại dạng video bằng VLM

Ngày tạo: 2026-12-03. Sinh tự động bởi `python -m src.labeling.vlm_classify evaluate`, không sửa tay. Powered by SMP Challenge.

So với 150 nhãn tay, ở mức 8 nhóm phân tích (`video_type_groups.py`) và 11 dạng chi tiết. "Trực tiếp" = nhãn model chọn; "theo quy tắc" = suy ra từ 11 câu hỏi có/không bằng quy tắc của hướng dẫn. Mốc so sánh: CLIP/có học ở `reports/p1_video_type_auto.md` (κ nhóm cao nhất 0,33).

## 1. Kết quả

| Model | n hợp lệ | Lỗi | Nhãn | κ nhóm | Accuracy nhóm | Macro-F1 nhóm | κ chi tiết | Giây/video (trung vị) |
|---|---|---|---|---|---|---|---|---|
| claude__claude-haiku-5-5__v2 | 150 | 0 | trực tiếp | 0.45 | 0.54 | 0.47 | 0.43 | 2.8 |
| claude__claude-haiku-5-5__v2 | 150 | 0 | theo quy tắc | 0.44 | 0.53 | 0.45 | 0.43 | 2.8 |
| claude__claude-sonnet-5-5__v2 | 150 | 0 | trực tiếp | 0.48 | 0.57 | 0.51 | 0.48 | 2.8 |
| claude__claude-sonnet-5-5__v2 | 150 | 0 | theo quy tắc | 0.39 | 0.49 | 0.43 | 0.39 | 2.8 |
| qwen__Qwen_Qwen3-VL-2B-Instruct__v1 | 145 | 5 | trực tiếp | 0.31 | 0.42 | 0.32 | 0.31 | 8.1 |
| qwen__Qwen_Qwen3-VL-2B-Instruct__v1 | 145 | 5 | theo quy tắc | 0.11 | 0.26 | 0.18 | 0.10 | 8.1 |
| qwen__Qwen_Qwen3-VL-2B-Instruct__v2 | 147 | 3 | trực tiếp | 0.31 | 0.41 | 0.32 | 0.30 | 7.5 |
| qwen__Qwen_Qwen3-VL-2B-Instruct__v2 | 147 | 3 | theo quy tắc | 0.12 | 0.26 | 0.18 | 0.11 | 7.5 |
| qwen__Qwen_Qwen3-VL-4B-Instruct__v2 | 150 | 0 | trực tiếp | 0.26 | 0.40 | 0.30 | 0.25 | 10.8 |
| qwen__Qwen_Qwen3-VL-4B-Instruct__v2 | 150 | 0 | theo quy tắc | 0.30 | 0.41 | 0.34 | 0.27 | 10.8 |

## 2. Chi tiết tốt nhất: claude__claude-sonnet-5-5__v2 (trực tiếp)

| Nhóm | n | Recall |
|---|---|---|
| showcase | 38 | 0.42 |
| talking | 32 | 0.81 |
| process | 27 | 0.70 |
| moment | 17 | 0.41 |
| transform | 11 | 0.27 |
| performance | 10 | 0.90 |
| montage | 8 | 0.38 |
| other | 7 | 0.29 |

Ma trận nhầm lẫn (hàng = nhãn tay, cột = model):

|  | showcase | talking | process | moment | transform | performance | montage | other |
|---|---|---|---|---|---|---|---|---|
| showcase | 16 | 14 | 5 | 2 | 1 | 0 | 0 | 0 |
| talking | 1 | 26 | 1 | 1 | 0 | 1 | 0 | 2 |
| process | 1 | 3 | 19 | 0 | 3 | 1 | 0 | 0 |
| moment | 1 | 3 | 0 | 7 | 0 | 1 | 4 | 1 |
| transform | 2 | 0 | 0 | 0 | 3 | 0 | 6 | 0 |
| performance | 0 | 0 | 0 | 1 | 0 | 9 | 0 | 0 |
| montage | 3 | 1 | 0 | 0 | 1 | 0 | 3 | 0 |
| other | 1 | 0 | 0 | 2 | 0 | 1 | 1 | 2 |

κ nhóm trên video tay chắc chắn 2-3 (n = 133): 0.51.

## Hai trục (prompt v3): hình thức và ý định

Nhãn tay của hai trục **suy từ nhãn chi tiết cũ** (`video_type_groups.hand_axes`), không gán lại. Hình thức: showcase lấy theo dạng phụ nếu dạng phụ là một hình thức, nếu không thì loại khỏi phép so. Ý định: "chắc" = suy thẳng từ nhãn (showcase → quảng bá; dance/skit/lipsync → giải trí; moment → cá nhân); "yếu" = talking → thông tin (cách đọc đa số); process, montage, transform, asmr, other không suy được. Vì vậy κ ý định chỉ đo trên phần suy được và thiên về các nhóm dễ.

| Model | n | κ hình thức | Accuracy hình thức | κ ý định (chắc) | κ ý định (chắc + yếu) |
|---|---|---|---|---|---|
| claude__claude-haiku-5-5__v3 | 150 | 0.60 (n=122) | 0.68 | 0.49 (n=65) | 0.54 (n=97) |
| claude__claude-haiku-5-5__v4 | 150 | 0.48 (n=122) | 0.59 | 0.45 (n=65) | 0.50 (n=97) |
| claude__claude-haiku-5-5__v5 | 150 | 0.56 (n=122) | 0.66 | 0.43 (n=65) | 0.48 (n=97) |
| claude__claude-haiku-5-5__v6 | 150 | 0.54 (n=122) | 0.64 | 0.39 (n=65) | 0.47 (n=97) |
| claude__claude-sonnet-5-5__v3 | 150 | 0.63 (n=122) | 0.71 | 0.33 (n=65) | 0.40 (n=97) |
| claude__claude-sonnet-5-5__v4 | 150 | 0.63 (n=122) | 0.71 | 0.37 (n=65) | 0.43 (n=97) |

Hai model claude__claude-haiku-5-5__v3 và claude__claude-haiku-5-5__v4 trên video gán tay (n = 150): κ hình thức 0.79, κ ý định 0.78.

Hai model claude__claude-haiku-5-5__v3 và claude__claude-haiku-5-5__v5 trên video gán tay (n = 150): κ hình thức 0.84, κ ý định 0.76.

Hai model claude__claude-haiku-5-5__v3 và claude__claude-haiku-5-5__v6 trên video gán tay (n = 150): κ hình thức 0.83, κ ý định 0.77.

Hai model claude__claude-haiku-5-5__v3 và claude__claude-sonnet-5-5__v3 trên video gán tay (n = 150): κ hình thức 0.77, κ ý định 0.66.

Hai model claude__claude-haiku-5-5__v3 và claude__claude-sonnet-5-5__v4 trên video gán tay (n = 150): κ hình thức 0.79, κ ý định 0.68.

Hai model claude__claude-haiku-5-5__v4 và claude__claude-haiku-5-5__v5 trên video gán tay (n = 150): κ hình thức 0.82, κ ý định 0.78.

Hai model claude__claude-haiku-5-5__v4 và claude__claude-haiku-5-5__v6 trên video gán tay (n = 150): κ hình thức 0.88, κ ý định 0.81.

Hai model claude__claude-haiku-5-5__v4 và claude__claude-sonnet-5-5__v3 trên video gán tay (n = 150): κ hình thức 0.77, κ ý định 0.60.

Hai model claude__claude-haiku-5-5__v4 và claude__claude-sonnet-5-5__v4 trên video gán tay (n = 150): κ hình thức 0.78, κ ý định 0.62.

Hai model claude__claude-haiku-5-5__v5 và claude__claude-haiku-5-5__v6 trên video gán tay (n = 150): κ hình thức 0.91, κ ý định 0.77.

Hai model claude__claude-haiku-5-5__v5 và claude__claude-sonnet-5-5__v3 trên video gán tay (n = 150): κ hình thức 0.79, κ ý định 0.60.

Hai model claude__claude-haiku-5-5__v5 và claude__claude-sonnet-5-5__v4 trên video gán tay (n = 150): κ hình thức 0.78, κ ý định 0.63.

Hai model claude__claude-haiku-5-5__v6 và claude__claude-sonnet-5-5__v3 trên video gán tay (n = 150): κ hình thức 0.79, κ ý định 0.63.

Hai model claude__claude-haiku-5-5__v6 và claude__claude-sonnet-5-5__v4 trên video gán tay (n = 150): κ hình thức 0.78, κ ý định 0.62.

Hai model claude__claude-sonnet-5-5__v3 và claude__claude-sonnet-5-5__v4 trên video gán tay (n = 150): κ hình thức 0.89, κ ý định 0.86.

Ma trận hình thức - claude__claude-haiku-5-5__v3 (hàng = tay, cột = model):

|  | nói | thao tác | trình diễn | dựng nhạc | ghi lại/khác |
|---|---|---|---|---|---|
| nói | 25 | 2 | 1 | 2 | 3 |
| thao tác | 2 | 22 | 0 | 2 | 4 |
| trình diễn | 1 | 0 | 10 | 0 | 0 |
| dựng nhạc | 1 | 0 | 4 | 15 | 1 |
| ghi lại/khác | 7 | 0 | 5 | 4 | 11 |

Phân bố của model trên 4000 video - hình thức: nói 1213, dựng nhạc 1051, thao tác 739, ghi lại/khác 537, trình diễn 460; ý định: quảng bá 1363, giải trí 1254, thông tin 796, cá nhân 587.

Ma trận hình thức - claude__claude-haiku-5-5__v4 (hàng = tay, cột = model):

|  | nói | thao tác | trình diễn | dựng nhạc | ghi lại/khác |
|---|---|---|---|---|---|
| nói | 24 | 3 | 1 | 2 | 3 |
| thao tác | 3 | 20 | 0 | 4 | 3 |
| trình diễn | 2 | 0 | 7 | 1 | 1 |
| dựng nhạc | 1 | 0 | 3 | 15 | 2 |
| ghi lại/khác | 9 | 0 | 7 | 5 | 6 |

Phân bố của model trên 150 video - hình thức: nói 49, dựng nhạc 38, thao tác 24, ghi lại/khác 21, trình diễn 18; ý định: quảng bá 43, giải trí 40, thông tin 40, cá nhân 27.

Ma trận hình thức - claude__claude-haiku-5-5__v5 (hàng = tay, cột = model):

|  | nói | thao tác | trình diễn | dựng nhạc | ghi lại/khác |
|---|---|---|---|---|---|
| nói | 25 | 2 | 1 | 2 | 3 |
| thao tác | 3 | 21 | 0 | 3 | 3 |
| trình diễn | 1 | 0 | 9 | 1 | 0 |
| dựng nhạc | 1 | 0 | 3 | 15 | 2 |
| ghi lại/khác | 6 | 0 | 5 | 6 | 10 |

Phân bố của model trên 150 video - hình thức: nói 45, dựng nhạc 38, thao tác 27, ghi lại/khác 21, trình diễn 19; ý định: giải trí 48, quảng bá 43, thông tin 38, cá nhân 21.

Ma trận hình thức - claude__claude-haiku-5-5__v6 (hàng = tay, cột = model):

|  | nói | thao tác | trình diễn | dựng nhạc | ghi lại/khác |
|---|---|---|---|---|---|
| nói | 24 | 3 | 0 | 3 | 3 |
| thao tác | 3 | 20 | 0 | 4 | 3 |
| trình diễn | 1 | 0 | 10 | 0 | 0 |
| dựng nhạc | 1 | 0 | 3 | 15 | 2 |
| ghi lại/khác | 7 | 0 | 5 | 6 | 9 |

Phân bố của model trên 150 video - hình thức: nói 45, dựng nhạc 38, thao tác 25, ghi lại/khác 23, trình diễn 19; ý định: giải trí 46, quảng bá 44, thông tin 37, cá nhân 23.

Ma trận hình thức - claude__claude-sonnet-5-5__v3 (hàng = tay, cột = model):

|  | nói | thao tác | trình diễn | dựng nhạc | ghi lại/khác |
|---|---|---|---|---|---|
| nói | 25 | 2 | 0 | 2 | 4 |
| thao tác | 3 | 23 | 1 | 3 | 0 |
| trình diễn | 1 | 0 | 9 | 0 | 1 |
| dựng nhạc | 1 | 0 | 2 | 16 | 2 |
| ghi lại/khác | 6 | 0 | 2 | 5 | 14 |

Phân bố của model trên 150 video - hình thức: nói 46, dựng nhạc 35, thao tác 29, ghi lại/khác 26, trình diễn 14; ý định: giải trí 54, thông tin 37, quảng bá 32, cá nhân 27.

Ma trận hình thức - claude__claude-sonnet-5-5__v4 (hàng = tay, cột = model):

|  | nói | thao tác | trình diễn | dựng nhạc | ghi lại/khác |
|---|---|---|---|---|---|
| nói | 26 | 1 | 0 | 2 | 4 |
| thao tác | 3 | 23 | 0 | 3 | 1 |
| trình diễn | 1 | 0 | 9 | 0 | 1 |
| dựng nhạc | 1 | 0 | 3 | 15 | 2 |
| ghi lại/khác | 9 | 0 | 2 | 2 | 14 |

Phân bố của model trên 150 video - hình thức: nói 50, dựng nhạc 32, ghi lại/khác 28, thao tác 25, trình diễn 15; ý định: giải trí 56, thông tin 39, quảng bá 35, cá nhân 20.

## Dựng theo nhạc (có/không, prompt v4) - biến điều tiết của H2

Nhãn tay gán trực tiếp ở trang `/music` (có / không / không chắc); hiện có 150 video, trong đó 2 "không chắc" (loại khỏi κ).

| Model | n | κ | Accuracy | κ khi model chắc (3) |
|---|---|---|---|---|
| claude__claude-haiku-5-5__v4 | 148 | 0.72 | 0.87 | 0.85 (n=111) |
| claude__claude-haiku-5-5__v5 | 148 | 0.71 | 0.86 | 0.89 (n=107) |
| claude__claude-haiku-5-5__v6 | 148 | 0.75 | 0.89 | 0.96 (n=104) |
| claude__claude-sonnet-5-5__v4 | 148 | 0.79 | 0.91 | 0.92 (n=93) |

Hai model claude__claude-haiku-5-5__v4 và claude__claude-haiku-5-5__v5 (n = 150): κ 0.87.

Hai model claude__claude-haiku-5-5__v4 và claude__claude-haiku-5-5__v6 (n = 150): κ 0.88.

Hai model claude__claude-haiku-5-5__v4 và claude__claude-sonnet-5-5__v4 (n = 150): κ 0.83.

Hai model claude__claude-haiku-5-5__v5 và claude__claude-haiku-5-5__v6 (n = 150): κ 0.93.

Hai model claude__claude-haiku-5-5__v5 và claude__claude-sonnet-5-5__v4 (n = 150): κ 0.79.

Hai model claude__claude-haiku-5-5__v6 và claude__claude-sonnet-5-5__v4 (n = 150): κ 0.83.

claude__claude-haiku-5-5__v4: dựng theo nhạc = có ở 48/150 video; độ tin cậy 2: 38, 3: 112.

claude__claude-haiku-5-5__v5: dựng theo nhạc = có ở 53/150 video; độ tin cậy 2: 42, 3: 108.

claude__claude-haiku-5-5__v6: dựng theo nhạc = có ở 54/150 video; độ tin cậy 2: 45, 3: 105.

claude__claude-sonnet-5-5__v4: dựng theo nhạc = có ở 45/150 video; độ tin cậy 1: 1, 2: 56, 3: 93.

### Điểm M của H2 (PLAN.md 1.1): M = (H + R) / 2

H = điểm Haiku v6 trong [0, 1]; R = quy tắc đặc trưng (≥ 3 cắt, có âm thanh, không phải lời nói ≥ 50% kèm độ mạnh nhịp < 0,15). κ và accuracy tính với nhị phân = điểm > 0,5.

| Điểm | n | AUC | κ | Accuracy |
|---|---|---|---|---|
| H | 148 | 0.946 | 0.75 | 0.89 |
| R | 148 | 0.904 | 0.79 | 0.90 |
| M | 148 | 0.962 | 0.80 | 0.91 |

Điều kiện dùng M (mục 1.1): κ câu hỏi có/không của Haiku v6 với nhãn tay ≥ 0,6 (bảng đầu mục này).

## Hạn chế

- Nhãn tay do một người gán; κ model-người bị chặn trên bởi độ nhất quán của người gán (chưa đo).
- Model chỉ thấy 8 frame tĩnh, không thấy chuyển động và nhịp dựng; số cắt được đưa vào dạng chữ.
- Kết quả API có thể đổi khi model được cập nhật; file kết quả ghi lại tên model đã dùng.
