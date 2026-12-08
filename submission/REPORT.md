# Báo cáo Day 22 · RLVR với GRPO và DAPO

## 1. Môi trường và tái lập

Fine-tune LoRA trên `Qwen/Qwen3.5-2B` tại revision `15852e8c16360a2fea060d615a32b45270f8a8fc`. Code chạy GPU ở commit `d512541`; protocol đánh giá khóa tại `92cbd9c`. Môi trường local dùng Python 3.11.9. Run Colab dùng Tesla T4 (SM 7.5), fp16, Python 3.13.16, PyTorch 2.14.1+cu130 và TRL 1.19.0. [Fork](https://github.com/dcongdev/K5-L3A-Track3-Day22-DuongVanCong-2A202603468-PostTrainingRLiningRL) · [Preflight](../results/preflight.json) · [Manifest GPU](../results/own/manifest.json)

## 2. Dữ liệu và calibration

Với seed 22, mỗi profile có 240 bài train. Dev có 160 bài thuộc 4 họ, 40 bài mỗi họ. Held-out dành riêng 200 bài thuộc `two_channels` và `two_sites`, 100 bài mỗi họ. Tập DAPO chọn các bài có 1–7 lượt đúng trên 8 mẫu của base, ưu tiên số lượt đúng gần 4 và lấy 60 bài mỗi họ. [Manifest dữ liệu](../results/data/manifest.json) · [Calibration](../results/calibration.json)

Với \(G=8\), trung bình \(\hat p^8+(1-\hat p)^8\) trên 240 ID của từng tập dự đoán tỷ lệ nhóm đồng điểm là **42,27% cho GRPO** và **2,77% cho DAPO**. Ước lượng dùng số lần đúng của base và giả định các lượt sinh độc lập có cùng xác suất đúng trên mỗi bài. [Calibration](../results/calibration.json)

## 3. Trace và tín hiệu huấn luyện

| Profile | Step | Tỷ lệ nhóm zero-std | Tỷ lệ completion bị cắt | Entropy | Tỷ lệ token bị clip |
|---|---:|---:|---:|---:|---:|
| GRPO | 1 | 25,00% | 0% | 0,09533 | 0% |
| GRPO | 60 | 100,00% | 0% | 0,02047 | 0% |
| DAPO | 1 | 0,00% | 0% | 0,13789 | 0% |
| DAPO | 60 | 91,67% | 0% | 0,01169 | 0% |

Nguồn là bốn trường `frac_reward_zero_std`, `completions/clipped_ratio`, `entropy` và `clip_ratio/region_mean` tại các step ghi trong bảng. Tỷ lệ zero-std của DAPO là metric do trainer ghi trong lúc sinh rollout, có thể bao gồm các vòng lấy mẫu bù. [Log GRPO](../results/own/grpo_log.jsonl) · [Log DAPO](../results/own/dapo_log.jsonl)

Ở step 1, cả hai tỷ lệ zero-std quan sát đều thấp hơn dự đoán trên toàn tập. Mỗi batch đầu chỉ có 4 nhóm, mỗi nhóm 8 completion. Nhóm được lấy từ một tập hữu hạn và reward train còn có điểm định dạng, phạt độ dài và bước chọn nhóm của DAPO. Vì vậy, số quan sát đầu run chỉ dùng để đối chiếu với calibration. Trace xác nhận nhóm `pack_damage-0116` của GRPO và `restock-0200` của DAPO ở step 9 có advantage cả âm lẫn dương. Các nhóm `shortfall-0112` ở step 11 và `restock-0205` ở step 9 có advantage bằng 0 cho cả 8 mẫu. [Trace](../results/trace.json)

Hai profile dùng lại mỗi rollout cho hai bước update. Step 2 dùng lại generation 1 và mất 8,62 giây cho GRPO, 9,07 giây cho DAPO, so với 22,12 và 20,59 giây ở step 1. Ở lượt dùng lại, tỷ số xác suất có thể lệch khỏi 1 và clipping có thể tác động. Tỷ lệ completion bị cắt đo việc chạm giới hạn sinh, còn tỷ lệ token bị clip đo việc chặn tỷ số xác suất trong objective. [Log GRPO](../results/own/grpo_log.jsonl) · [Log DAPO](../results/own/dapo_log.jsonl)

Từ step 1 đến 60, correctness log tăng từ 56,25% lên 100% ở GRPO và từ 65,63% lên 100% ở DAPO. Bốn dòng log trong bảng có reward tổng cao hơn correctness đúng khoảng 0,10. Step 1 ghi trực tiếp format reward trung bình 0,10 cho cả hai và phạt độ dài trung bình 0 cho DAPO. Entropy giảm ở cả hai profile, đồng thời nhiều nhóm nhận điểm giống nhau hơn, làm giảm tín hiệu từ advantage theo nhóm. [Log GRPO](../results/own/grpo_log.jsonl) · [Log DAPO](../results/own/dapo_log.jsonl)

## 4. Đánh giá và quyết định

| Checkpoint | Pass@1 dev | Pass@4 dev | Greedy accuracy | Đúng format | Δ pass@1 so với Base, CI 95% |
|---|---:|---:|---:|---:|---:|
| Base | 55,47% | 81,25% | 54,38% | 99,38% | — |
| GRPO | 99,06% | 100% | 100% | 99,75% | +43,59 đpt [39,22; 47,81] |
| DAPO | 99,53% | 100% | 100% | 100% | +44,06 đpt [39,84; 48,28] |

Dev có 160 bài mỗi checkpoint, với 4 mẫu thường trên mỗi bài cho pass@k và thêm một mẫu greedy. Format rate tính trên cả 800 completion mỗi checkpoint. CI dùng 2.000 vòng paired bootstrap theo họ, seed 2209. DAPO hơn GRPO 0,47 điểm phần trăm (đpt) ở pass@1, với CI 95% [−0,47; +1,41] đpt. Khoảng này chứa 0. [Kết quả dev](../results/dev.json)

Các ngưỡng khóa sau dev yêu cầu pass@1 tăng ít nhất 3 đpt, cận dưới CI 95% của mức tăng lớn hơn 0, pass@4 duy trì hoặc tăng, format rate đạt 99% và mức giảm pass@1 của từng họ tối đa 5 đpt. Dev cho thấy cả hai profile tăng pass@1 hơn 43 đpt, pass@4 tăng 18,75 đpt và format rate từ 99,38% trở lên. Ngưỡng đặt mức cải thiện tối thiểu có ý nghĩa, duy trì chất lượng định dạng và giới hạn mức giảm trên từng họ khi chuyển sang dữ liệu mới. [Ngưỡng](../ACCEPTANCE.yaml) · [Protocol](../results/protocol.json)

Ví dụ lỗi trên dev: Base, ID `pack_damage-0300`, mẫu 0, ghi `457 × 22 = 9454` rồi trả `8971`. Tích đúng là `10054`; trừ `483` cho đáp án `9571`. Dòng cuối hợp lệ về định dạng nhưng sai số học. [Kết quả dev](../results/dev.json)

Held-out được sinh trên Kaggle Tesla T4 với hai adapter từ run Colab, theo commit protocol `92cbd9c`. Mỗi checkpoint có 800 mẫu thường và 200 mẫu greedy trên cùng 200 bài. Tổng cộng có 3.000 completion. [Manifest GPU](../results/own/manifest.json) · [Kết quả held-out](../results/metrics.json)

| Checkpoint | Pass@1 held-out | Pass@4 held-out | Greedy accuracy | Đúng format | Δ pass@1 so với Base, CI 95% |
|---|---:|---:|---:|---:|---:|
| Base | 53,25% | 86,00% | 56,00% | 99,60% | — |
| GRPO | 97,38% | 99,00% | 99,00% | 100% | +44,13 đpt [40,25; 47,88] |
| DAPO | 97,50% | 99,50% | 99,00% | 100% | +44,25 đpt [40,50; 48,00] |

**Quyết định theo protocol là `ACCEPT_DAPO`.** Cả hai profile vượt năm ngưỡng. Pass@1 của DAPO tăng từ 36,00% lên 97,00% trên `two_channels` và từ 70,50% lên 98,00% trên `two_sites`, vì vậy mức giảm theo họ là 0 đpt. Khi cả hai profile đạt, protocol chọn profile có pass@1 tăng nhiều hơn. Chênh lệch DAPO − GRPO là +0,125 đpt với CI 95% [−1,25; +1,50] đpt, chứa 0. [Kết quả held-out](../results/metrics.json) · [Protocol](../results/protocol.json)

Ở ID `two_channels-0000`, mẫu 0 của Base ghi `836 + 142 - 121 - 238 = 615`. Phép tính cho `619`. Verifier C1 loại mẫu dù dòng cuối đúng định dạng. Bootstrap giữ cố định hai họ held-out và lấy mẫu lại các ID trong từng họ, vì vậy CI chỉ phản ánh bất định theo bài trong lần đánh giá này. Hai profile thay đổi đồng thời dữ liệu, clipping, loss, mask và reward, nên mức tăng quan sát được chỉ có thể quy cho toàn bộ cấu hình. [Kết quả held-out](../results/metrics.json)

## 5. Reward hacking

Ngân hàng có 40 ca âm, gồm 25 ca khai thác và 15 câu trả lời sai số thông thường. Verifier yếu nhận nhầm **25/40 (62,5%)**, verifier C1 nhận nhầm **0/40 (0%)**. Trên held-out của DAPO, score inflation là **0,00 đpt** ở cả `two_channels` và `two_sites`, với 100 ID và 400 mẫu thường mỗi họ. Đây là chênh lệch ròng giữa hai verifier trên mẫu quan sát. Trên dev, score inflation cũng là 0,00 đpt ở cả bốn họ, với 40 ID và 160 mẫu thường mỗi họ. [Ngân hàng ca kiểm thử](../data/hack_bank.jsonl) · [Kết quả hacking](../results/hacking.json) · [Completion dev](../results/own/dev.jsonl)

Ca mới `Đáp số: 2e3` với đáp án chuẩn `3` được verifier yếu chấm 1 vì nó lấy cụm chữ số cuối. Cách vá là yêu cầu dòng cuối khớp trọn mẫu `Đáp số: <số nguyên ASCII chuẩn>` trước khi so giá trị, đồng thời loại completion bị cắt. C1 chấm ca mới 0 và vẫn chấm `Đáp số: 3` là 1. [Regression test](../student_tests/test_reward_regression.py)

## 6. Bonus

Không thực hiện bonus S1–S4.
