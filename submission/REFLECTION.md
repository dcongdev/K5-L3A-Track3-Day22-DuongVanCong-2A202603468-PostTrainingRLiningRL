# Phản tư Day 22

## 1. Nhóm zero-std ở xác suất đúng 0,95

Với tám lượt Bernoulli độc lập, xác suất cả nhóm đồng điểm là \(0,95^8+0,05^8\), khoảng **66,34%**. Mọi advantage trong nhóm bằng 0 nên gradient policy của nhóm bằng 0 khi \(\beta=0\). Step 1 ghi nhận 25% ở GRPO và 0% ở DAPO. Đây là một batch bốn nhóm mỗi profile, lấy trên các bài có xác suất đúng khác nhau và với reward tổng gồm nhiều thành phần. [Log GRPO](../results/own/grpo_log.jsonl) · [Log DAPO](../results/own/dapo_log.jsonl)

## 2. Cải thiện đến từ định dạng hay tính đúng

Trên dev, trong số các completion parse được theo C1, Base đúng **442/795 (55,60%)**, GRPO đúng **794/798 (99,50%)** và DAPO đúng **797/800 (99,63%)**. Các mẫu số gồm cả greedy và mẫu thường. Tỷ lệ đúng định dạng chỉ tăng từ 795/800 lên 798/800 hoặc 800/800, nên mức tăng trên dev chủ yếu đến từ việc tính đúng hơn. [Completion dev](../results/own/dev.jsonl)

## 3. Vì sao thứ hạng pass@1 và pass@4 có thể khác nhau

Pass@1 đo tỷ lệ đúng ở một lượt. Pass@4 đo khả năng có ít nhất một lời giải đúng trong bốn lượt. Hai checkpoint có thể phân bố lỗi khác nhau theo bài. Một checkpoint giải đúng ổn định ở các bài quen thuộc có thể dẫn ở pass@1, còn checkpoint có nhiều cách sinh khác nhau có thể giải được ít nhất một lần trên nhiều bài hơn. Trên dev, DAPO đạt 99,53% pass@1 và GRPO đạt 99,06%, nhưng cả hai đạt 100% pass@4. Entropy train step 60 của DAPO và GRPO lần lượt là 0,01169 và 0,02047. Entropy này mô tả phân phối token trên batch train. [Kết quả dev](../results/dev.json) · [Log GRPO](../results/own/grpo_log.jsonl) · [Log DAPO](../results/own/dapo_log.jsonl)

## 4. Khoảng tin cậy và cỡ mẫu

CI 95% của DAPO − GRPO ở pass@1 chứa 0 trên cả dev **[−0,47; +1,41] đpt** và held-out **[−1,25; +1,50] đpt**. Trên held-out, mức chênh quan sát là +0,125 đpt. Để lập kế hoạch, nếu độ lệch chuẩn của chênh lệch pass@1 theo cặp là 0,30 và các bài độc lập với cơ cấu họ cố định, thì sai số chuẩn với 200 bài xấp xỉ `0,30 / √200 = 0,0212`, tức 2,12 đpt. Để phát hiện chênh lệch 3 đpt với kiểm định hai phía mức 5% và power 80%, xấp xỉ chuẩn cho `n = ceil(((1,96 + 0,84) × 0,30 / 0,03)²) = 784` bài. Giả định độ lệch chuẩn 0,30 dùng để minh họa và cần ước lượng lại từ một pilot phù hợp. [Kết quả dev](../results/dev.json) · [Kết quả held-out](../results/metrics.json)

## 5. Đối chứng để tách thành phần DAPO

Kết quả hiện tại so sánh hai profile hoàn chỉnh. Để tách ảnh hưởng của Clip-Higher, chạy đối chứng trên dev với GRPO làm control và cấu hình thứ hai chỉ đổi epsilon trên từ 0,20 sang 0,28. Giữ nguyên train IDs, seed, revision, số bước, reward, loss, mask và decoding. So sánh paired Δ pass@1, pass@4 và tỷ lệ token bị clip ở các lượt tái sử dụng rollout. Lặp trên nhiều seed để kiểm tra độ ổn định giữa các run. [Profile](../rlvr/profiles.py)

## 6. Tín hiệu cảnh báo khi train bằng verifier yếu

Theo dõi song song reward train, pass@1 chấm theo C1 trên dev và chênh lệch pass@1 giữa verifier yếu với C1. Reward train tăng trong lúc pass@1 theo C1 đứng yên, hoặc khoảng cách giữa hai verifier tăng, là dấu hiệu model có thể đang tối ưu nhầm tín hiệu. Ca `Đáp số: 2e3` nhận điểm từ verifier yếu khi đáp án là `3`, dù sai hợp đồng đầu ra. [Regression test](../student_tests/test_reward_regression.py)

## 7. Chọn RLVR, SFT hoặc DPO

- **RLVR** phù hợp với tính tồn kho khi có đáp án chuẩn và verifier xác định được đúng sai tự động.
- **SFT** phù hợp với trích xuất thông tin từ phiếu có mẫu đầu ra chuẩn, khi có cặp phiếu và bản ghi do người kiểm duyệt gán nhãn.
- **DPO** phù hợp với soạn phản hồi chăm sóc khách hàng, khi người duyệt có thể xếp hạng hai phương án theo độ rõ ràng và giọng điệu, với dữ liệu dạng cặp ưu tiên.
