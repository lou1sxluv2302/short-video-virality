# P0 - Kiểm kê dataset SMP-Video

Ngày tạo: 2026-12-01 - Repo: `smpchallenge/SMP-Video` - Revision: `af2e3d28aa65ad8724717c7427ba56a2d354966e`

Powered by SMP Challenge. File này do `python -m src.p0_inventory` sinh tự động, không sửa tay. Chỉ chứa số liệu tổng hợp.

## 1. File trong repo

### Video

| Split | Số video | Số user | Tổng (GB) | Trung vị (MB) | Lớn nhất (MB) |
|---|---|---|---|---|---|
| test | 2,000 | 1,834 | 15.8 | 4.3 | 179.2 |
| train | 4,000 | 3,488 | 26.4 | 3.6 | 191.2 |

User (theo tên thư mục) có mặt ở cả train và test: **158**.

Train: 90.7% user chỉ có 1 video, nhiều nhất 12 video/user.

### File khác (không phải video)

| File | Dung lượng (byte) |
|---|---|
| `.gitattributes` | 2,461 |
| `README.md` | 13,494 |
| `SMP-Video_video_source.txt` | 76 |
| `test/SMP-Video_anonymized_posts_test.jsonl` | 991,144 |
| `test/SMP-Video_anonymized_users_test.jsonl` | 408,580 |
| `test/SMP-Video_anonymized_videos_test.jsonl` | 480,750 |
| `train/SMP-Video_anonymized_popularity_train.jsonl` | 268,941 |
| `train/SMP-Video_anonymized_posts_train.jsonl` | 1,818,352 |
| `train/SMP-Video_anonymized_users_train.jsonl` | 746,325 |
| `train/SMP-Video_anonymized_videos_train.jsonl` | 963,294 |
| `video_file/test/metadata.jsonl` | 1,184,143 |
| `video_file/train/metadata.jsonl` | 2,270,271 |

## 2. Schema metadata

### `test/SMP-Video_anonymized_posts_test.jsonl` - 2,000 dòng, 8 trường

| Trường | Kiểu | Thiếu | Số giá trị khác nhau | Bằng 0 | Min / Q1 / trung vị / Q3 / max | Cờ |
|---|---|---|---|---|---|---|
| `pid` | str | 0.0% | 2,000 |  |  |  |
| `uid` | str | 0.0% | 1,834 |  |  |  |
| `post_content` | str | 1.4% | 1,966 |  |  |  |
| `post_location` | str | 0.0% | 86 |  |  |  |
| `post_suggested_words` | list | 56.7% | 866 |  |  |  |
| `post_text_language` | str | 0.0% | 23 |  |  |  |
| `video_path` | str | 0.0% | 2,000 |  |  |  |
| `post_time` | str | 0.0% | 1,980 |  |  |  |

`post_time`: 2023-09-01 đến 2023-12-31, 0.0% không đọc được.

### `test/SMP-Video_anonymized_users_test.jsonl` - 1,902 dòng, 8 trường

| Trường | Kiểu | Thiếu | Số giá trị khác nhau | Bằng 0 | Min / Q1 / trung vị / Q3 / max | Cờ |
|---|---|---|---|---|---|---|
| `uid` | str | 0.0% | 1,834 |  |  |  |
| `user_following_count` | int | 0.0% | 835 | 3.4% | 0 / 58.25 / 224 / 548.8 / 10,000 |  |
| `user_follower_count` | int | 0.0% | 1,417 | 0.1% | 0 / 11,750 / 93,650 / 562,975 / 114,100,000 |  |
| `user_likes_count` | int | 0.0% | 1,129 | 0.0% | -1,889,934,592 / 414,075 / 3,050,000 / 16,725,000 / 2,000,000,000 |  |
| `user_video_count` | int | 0.0% | 1,103 | 0.0% | 1 / 151 / 419 / 1,025.5 / 33,700 |  |
| `user_digg_count` | int | 0.0% | 1,420 | 1.1% | 0 / 849.2 / 5,781 / 24,125 / 478,100 |  |
| `user_heart_count` | int | 0.0% | 1,129 | 0.0% | -1,889,934,592 / 414,075 / 3,050,000 / 16,725,000 / 2,000,000,000 |  |
| `user_friend_count` | int | 0.0% | 1 | 100.0% | 0 / 0 / 0 / 0 / 0 | gần hằng số |

### `test/SMP-Video_anonymized_videos_test.jsonl` - 2,000 dòng, 10 trường

| Trường | Kiểu | Thiếu | Số giá trị khác nhau | Bằng 0 | Min / Q1 / trung vị / Q3 / max | Cờ |
|---|---|---|---|---|---|---|
| `vid` | str | 0.0% | 2,000 |  |  |  |
| `pid` | str | 0.0% | 2,000 |  |  |  |
| `uid` | str | 0.0% | 1,834 |  |  |  |
| `video_height` | int | 0.0% | 61 | 0.0% | 360 / 1,024 / 1,024 / 1,024 / 1,282 |  |
| `video_width` | int | 0.0% | 16 | 0.0% | 360 / 576 / 576 / 576 / 1,024 |  |
| `video_duration` | int | 0.0% | 224 | 0.0% | 3 / 13 / 27 / 60 / 589 |  |
| `video_ratio` | str | 0.0% | 4 |  |  |  |
| `video_format` | str | 0.0% | 1 |  |  | gần hằng số |
| `music_title` | str | 0.0% | 832 |  |  |  |
| `music_duration` | int | 0.0% | 243 | 0.0% | 2 / 24 / 60 / 61 / 851 |  |

### `train/SMP-Video_anonymized_popularity_train.jsonl` - 4,000 dòng, 3 trường

| Trường | Kiểu | Thiếu | Số giá trị khác nhau | Bằng 0 | Min / Q1 / trung vị / Q3 / max | Cờ |
|---|---|---|---|---|---|---|
| `pid` | str | 0.0% | 4,000 |  |  |  |
| `uid` | str | 0.0% | 3,488 |  |  |  |
| `popularity` | float | 0.0% | 1,101 | 0.0% | 1.22 / 6.13 / 8.73 / 10.53 / 13.35 |  |

### `train/SMP-Video_anonymized_posts_train.jsonl` - 4,000 dòng, 8 trường

| Trường | Kiểu | Thiếu | Số giá trị khác nhau | Bằng 0 | Min / Q1 / trung vị / Q3 / max | Cờ |
|---|---|---|---|---|---|---|
| `pid` | str | 0.0% | 4,000 |  |  |  |
| `uid` | str | 0.0% | 3,488 |  |  |  |
| `post_content` | str | 1.6% | 3,919 |  |  |  |
| `post_location` | str | 0.0% | 93 |  |  |  |
| `post_suggested_words` | list | 65.3% | 1,389 |  |  |  |
| `post_text_language` | str | 0.0% | 46 |  |  |  |
| `video_path` | str | 0.0% | 4,000 |  |  |  |
| `post_time` | str | 0.0% | 3,986 |  |  |  |

`post_time`: 2022-01-01 đến 2023-08-31, 0.0% không đọc được.

### `train/SMP-Video_anonymized_users_train.jsonl` - 3,488 dòng, 8 trường

| Trường | Kiểu | Thiếu | Số giá trị khác nhau | Bằng 0 | Min / Q1 / trung vị / Q3 / max | Cờ |
|---|---|---|---|---|---|---|
| `uid` | str | 0.0% | 3,488 |  |  |  |
| `user_following_count` | int | 0.0% | 1,203 | 3.3% | 0 / 53 / 204 / 534.2 / 10,000 |  |
| `user_follower_count` | int | 0.0% | 2,456 | 0.0% | 0 / 6,656.5 / 60,700 / 398,850 / 157,400,000 |  |
| `user_likes_count` | int | 0.0% | 2,022 | 0.0% | -1,889,934,592 / 208,200 / 1,800,000 / 11,500,000 / 2,100,000,000 |  |
| `user_video_count` | int | 0.0% | 1,446 | 0.0% | 1 / 98 / 352.5 / 830.2 / 33,700 |  |
| `user_digg_count` | int | 0.0% | 2,263 | 0.8% | 0 / 787 / 5,659.5 / 25,300 / 537,300 |  |
| `user_heart_count` | int | 0.0% | 2,022 | 0.0% | -1,889,934,592 / 208,200 / 1,800,000 / 11,500,000 / 2,100,000,000 |  |
| `user_friend_count` | int | 0.0% | 1 | 100.0% | 0 / 0 / 0 / 0 / 0 | gần hằng số |

### `train/SMP-Video_anonymized_videos_train.jsonl` - 4,000 dòng, 10 trường

| Trường | Kiểu | Thiếu | Số giá trị khác nhau | Bằng 0 | Min / Q1 / trung vị / Q3 / max | Cờ |
|---|---|---|---|---|---|---|
| `vid` | str | 0.0% | 4,000 |  |  |  |
| `pid` | str | 0.0% | 4,000 |  |  |  |
| `uid` | str | 0.0% | 3,488 |  |  |  |
| `video_height` | int | 0.0% | 119 | 0.0% | 240 / 1,024 / 1,024 / 1,024 / 1,556 |  |
| `video_width` | int | 0.0% | 33 | 0.0% | 306 / 576 / 576 / 576 / 1,272 |  |
| `video_duration` | int | 0.0% | 217 | 0.0% | 2 / 12 / 22 / 48 / 600 |  |
| `video_ratio` | str | 0.0% | 4 |  |  |  |
| `video_format` | str | 0.0% | 1 |  |  | gần hằng số |
| `music_title` | str | 0.0% | 1,738 |  |  |  |
| `music_duration` | int | 0.0% | 258 | 0.0% | 1 / 19 / 47 / 60 / 600 |  |

### `video_file/test/metadata.jsonl` - 2,000 dòng, 15 trường

| Trường | Kiểu | Thiếu | Số giá trị khác nhau | Bằng 0 | Min / Q1 / trung vị / Q3 / max | Cờ |
|---|---|---|---|---|---|---|
| `file_name` | str | 0.0% | 2,000 |  |  |  |
| `pid` | str | 0.0% | 2,000 |  |  |  |
| `uid` | str | 0.0% | 1,834 |  |  |  |
| `vid` | str | 0.0% | 2,000 |  |  |  |
| `video_path` | str | 0.0% | 2,000 |  |  |  |
| `post_content` | str | 1.4% | 1,966 |  |  |  |
| `post_time` | str | 0.0% | 1,980 |  |  |  |
| `popularity` | - | 100.0% | 0 |  |  |  |
| `video_height` | int | 0.0% | 61 | 0.0% | 360 / 1,024 / 1,024 / 1,024 / 1,282 |  |
| `video_width` | int | 0.0% | 16 | 0.0% | 360 / 576 / 576 / 576 / 1,024 |  |
| `video_duration` | int | 0.0% | 224 | 0.0% | 3 / 13 / 27 / 60 / 589 |  |
| `video_ratio` | str | 0.0% | 4 |  |  |  |
| `video_format` | str | 0.0% | 1 |  |  | gần hằng số |
| `music_title` | str | 0.0% | 832 |  |  |  |
| `music_duration` | int | 0.0% | 243 | 0.0% | 2 / 24 / 60 / 61 / 851 |  |

`post_time`: 2023-09-01 đến 2023-12-31, 0.0% không đọc được.

### `video_file/train/metadata.jsonl` - 4,000 dòng, 15 trường

| Trường | Kiểu | Thiếu | Số giá trị khác nhau | Bằng 0 | Min / Q1 / trung vị / Q3 / max | Cờ |
|---|---|---|---|---|---|---|
| `file_name` | str | 0.0% | 4,000 |  |  |  |
| `pid` | str | 0.0% | 4,000 |  |  |  |
| `uid` | str | 0.0% | 3,488 |  |  |  |
| `vid` | str | 0.0% | 4,000 |  |  |  |
| `video_path` | str | 0.0% | 4,000 |  |  |  |
| `post_content` | str | 1.6% | 3,919 |  |  |  |
| `post_time` | str | 0.0% | 3,986 |  |  |  |
| `popularity` | float | 0.0% | 1,101 | 0.0% | 1.22 / 6.13 / 8.73 / 10.53 / 13.35 |  |
| `video_height` | int | 0.0% | 119 | 0.0% | 240 / 1,024 / 1,024 / 1,024 / 1,556 |  |
| `video_width` | int | 0.0% | 33 | 0.0% | 306 / 576 / 576 / 576 / 1,272 |  |
| `video_duration` | int | 0.0% | 217 | 0.0% | 2 / 12 / 22 / 48 / 600 |  |
| `video_ratio` | str | 0.0% | 4 |  |  |  |
| `video_format` | str | 0.0% | 1 |  |  | gần hằng số |
| `music_title` | str | 0.0% | 1,738 |  |  |  |
| `music_duration` | int | 0.0% | 258 | 0.0% | 1 / 19 / 47 / 60 / 600 |  |

`post_time`: 2022-01-01 đến 2023-08-31, 0.0% không đọc được.

### Khoá nối giữa các file

| File | Khoá | Số dòng | Số khoá khác nhau | Số dòng trùng khoá |
|---|---|---|---|---|
| `test/SMP-Video_anonymized_posts_test.jsonl` | `pid` | 2,000 | 2,000 | 0 |
| `test/SMP-Video_anonymized_posts_test.jsonl` | `uid` | 2,000 | 1,834 | 166 |
| `test/SMP-Video_anonymized_users_test.jsonl` | `uid` | 1,902 | 1,834 | 68 |
| `test/SMP-Video_anonymized_videos_test.jsonl` | `pid` | 2,000 | 2,000 | 0 |
| `test/SMP-Video_anonymized_videos_test.jsonl` | `uid` | 2,000 | 1,834 | 166 |
| `test/SMP-Video_anonymized_videos_test.jsonl` | `vid` | 2,000 | 2,000 | 0 |
| `train/SMP-Video_anonymized_popularity_train.jsonl` | `pid` | 4,000 | 4,000 | 0 |
| `train/SMP-Video_anonymized_popularity_train.jsonl` | `uid` | 4,000 | 3,488 | 512 |
| `train/SMP-Video_anonymized_posts_train.jsonl` | `pid` | 4,000 | 4,000 | 0 |
| `train/SMP-Video_anonymized_posts_train.jsonl` | `uid` | 4,000 | 3,488 | 512 |
| `train/SMP-Video_anonymized_users_train.jsonl` | `uid` | 3,488 | 3,488 | 0 |
| `train/SMP-Video_anonymized_videos_train.jsonl` | `pid` | 4,000 | 4,000 | 0 |
| `train/SMP-Video_anonymized_videos_train.jsonl` | `uid` | 4,000 | 3,488 | 512 |
| `train/SMP-Video_anonymized_videos_train.jsonl` | `vid` | 4,000 | 4,000 | 0 |
| `video_file/test/metadata.jsonl` | `pid` | 2,000 | 2,000 | 0 |
| `video_file/test/metadata.jsonl` | `uid` | 2,000 | 1,834 | 166 |
| `video_file/test/metadata.jsonl` | `vid` | 2,000 | 2,000 | 0 |
| `video_file/train/metadata.jsonl` | `pid` | 4,000 | 4,000 | 0 |
| `video_file/train/metadata.jsonl` | `uid` | 4,000 | 3,488 | 512 |
| `video_file/train/metadata.jsonl` | `vid` | 4,000 | 4,000 | 0 |

File có giá trị `popularity`: `train/SMP-Video_anonymized_popularity_train.jsonl`, `video_file/train/metadata.jsonl`.

## 3. Kiểm tra nhãn và biến kiểm soát (train)

Nối được 4,000/4,000 bài có nhãn.

### Chất lượng số liệu user

- `test/SMP-Video_anonymized_users_test.jsonl`: 2 dòng có `user_likes_count` âm; `user_likes_count` bằng `user_heart_count` ở 100.0% số dòng; 68 user có nhiều dòng, trong đó 0 user có số liệu khác nhau giữa các dòng.
- `train/SMP-Video_anonymized_users_train.jsonl`: 3 dòng có `user_likes_count` âm; `user_likes_count` bằng `user_heart_count` ở 100.0% số dòng; 0 user có nhiều dòng, trong đó 0 user có số liệu khác nhau giữa các dòng.

### Tương quan Spearman với `popularity`

| Biến | Spearman |
|---|---|
| log10(followers+1) | 0.536 |
| ngày đăng | 0.099 |
| log(thời lượng) | 0.040 |

### `popularity` theo quý đăng

| Quý | Số bài | Q1 | Trung vị | Q3 |
|---|---|---|---|---|
| 2022Q1 | 168 | 5.78 | 7.58 | 9.72 |
| 2022Q2 | 179 | 5.44 | 7.91 | 10.07 |
| 2022Q3 | 395 | 5.83 | 8.64 | 10.20 |
| 2022Q4 | 493 | 5.85 | 8.45 | 10.49 |
| 2023Q1 | 833 | 6.01 | 8.44 | 10.37 |
| 2023Q2 | 1,041 | 6.49 | 8.84 | 10.66 |
| 2023Q3 | 891 | 6.84 | 9.19 | 10.78 |

### Thử nhãn B (hồi quy tuyến tính `popularity`, nhãn = top 20% phần dư)

Chỉ để khảo sát, **chưa phải nhãn chính thức**: R² và phần dư tính trên chính dữ liệu đã fit.

| Biến kiểm soát | R² | Số video top 20% |
|---|---|---|
| followers | 0.334 | 800 |
| followers + ngày đăng | 0.344 | 800 |
| followers + ngày đăng + thời lượng | 0.346 | 800 |

Tỷ lệ video top 20% theo bản đầy đủ vẫn thuộc top 20% ở: bản bỏ thời lượng 96.8%; bản chỉ có followers 91.9%; `popularity` gốc 61.9%.
