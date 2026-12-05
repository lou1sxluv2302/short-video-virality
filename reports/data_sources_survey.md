# Khảo sát nguồn dữ liệu bổ sung (2026-12-03)

Bối cảnh: phân tích SMP-Video (TikTok, 2022-01 đến 2023-08) tạm dừng vì lo dữ liệu lỗi thời; cần dữ liệu gần đây, đo được "vượt kỳ vọng so với quy mô tài khoản" (cần lượt xem hoặc tương đương, followers, ngày đăng, video gốc). Chỉ đọc trang web/README/bài báo; chưa tải dữ liệu nào.

## Tóm tắt

| Nguồn | Nền tảng | Thời gian | Video gốc | Lượt xem | Followers | Ngày đăng | Giấy phép | Kết luận |
|---|---|---|---|---|---|---|---|---|
| ShortVideo_dataset (Tsinghua, arXiv 2502.05922) | Kuaishou | Không ghi rõ; ví dụ trường `p_date` = 2022-09-17 | Có (3,2 TB), nhưng mục đạo đức nói sẽ cung cấp URL | **Không** (chỉ hành vi của 10.000 tình nguyện viên) | Có (`author_fans_count`) | **Không** | Không ghi | Không phù hợp: không mới hơn, không có lượt xem toàn nền tảng |
| MicroLens (arXiv 2309.15379) | Không nêu tên | **2022-06 đến 2023-06** | URL + công cụ tải; bản 1M có video (README 2026-03) | Có (views, likes) | **Không** | **Không** | Không ghi; cấm phân phối lại bản sửa | Không phù hợp: cùng thời kỳ SMP, không có followers, ngày đăng |
| ContHunt benchmark 2026 (GitHub Synthenova) | TikTok/Reels/Shorts (500 mỗi nền tảng) | **2026-01 đến 2026-11**, trích 2026-11-23 | **Không** (chỉ URL) | Có (views, likes, comments, shares TikTok) | **Không** (có `creator_handle`) | Có | CC BY 4.0 | Mới nhưng yếu: nhỏ, chọn theo tìm kiếm ngách/trend (thiên lệch sống sót, chính README thừa nhận), do công ty làm, có tính quảng cáo |
| HF youtube-tiktok-trends-2025 | YouTube Shorts/TikTok | 2025-01 đến 2025-08 | Không rõ | Có | - | - | CC0 | Loại: có trường được mô tả là tổng hợp (synthetic) |
| INFORMS 2024 Data Challenge | TikTok | Chưa rõ | Chưa rõ | Có (views, likes, comments, shares) | Chưa rõ | Chưa rõ | Đăng ký qua form, link gửi qua email | Chờ hỏi ban tổ chức còn cấp dữ liệu không |
| SMP Challenge 2026 | - | - | - | - | - | - | - | Chưa tìm thấy thông tin; hỏi ban tổ chức |
| TikTok Research API | TikTok | Gần thời gian thực | - | Có | Có | Có | Điều khoản riêng | Chỉ nhà nghiên cứu phi lợi nhuận có tổ chức bảo trợ + phê duyệt đạo đức, mở cho Mỹ/châu Âu → có lẽ không đủ điều kiện (Medium) |

## Nhận định

- Không có dataset công khai nào vừa **mới** (2024 trở đi), vừa **TikTok**, vừa đủ **video gốc + lượt xem + followers + ngày đăng** (Medium: khảo sát một vòng, chưa vét hết).
- ContHunt 2026 là nguồn mới duy nhất có thật số liệu, nhưng thiếu followers và video; muốn dùng phải tự tra followers hiện tại (không phải lúc đăng) và tự tải video từ URL (vướng điều khoản/bản quyền), và mẫu chọn theo trend nên không dùng được cho câu hỏi viral. Nhiều nhất là tham khảo mô tả.
- Hai đường đáng theo nhất: (1) hỏi ban tổ chức SMP (track 2026, nhãn test, định nghĩa `popularity`) và INFORMS 2024; (2) tự thu thập theo tài khoản (`reports/data_collection_design.md`).

## Nguồn đã đọc

- https://arxiv.org/html/2502.05922v1 ; https://github.com/tsinghua-fib-lab/ShortVideo_dataset
- https://github.com/westlake-repl/MicroLens ; https://arxiv.org/abs/2309.15379 ; https://arxiv.org/html/2309.15379v1
- https://github.com/Synthenova/short-form-video-benchmark-2026 (README, LICENSE-DATA.md)
- https://huggingface.co/datasets/tarekmasryo/youtube-tiktok-trends-2025
- https://sites.google.com/view/dmdaworkshop2024/data-challenge ; https://connect.informs.org/discussion/2024-informs-data-mining-society-data-challenge-1
- https://developers.tiktok.com/doc/research-api-faq ; https://techpolicy.press/comparing-platform-research-api-requirements
- https://huggingface.co/datasets/smpchallenge/SMP-Video ; https://arxiv.org/abs/2507.00950
