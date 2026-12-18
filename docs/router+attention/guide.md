# Thực nghiệm attention + text

Attention train: https://www.kaggle.com/datasets/cinminhcit/internvl-router-attention-34000
Attention test: https://www.kaggle.com/datasets/huynguyn12123/attention-internvl


Train trên bộ 34,000 câu, split 80/10/10, chỉ thực hiện với config là loss soft-bce

ID	Input	Mục đích
E0	Text	Text-only baseline.
E0.2	Text + Vision	Multimodal router hiện tại.
E1	Attention statistics	Khả năng dự đoán chỉ từ attention.
E2	Text + Attention statistics	Kiểm tra thông tin bổ sung ngoài text.
E3	Text + Vision + Attention statistics	Kiểm tra attention có giúp cải thiện router hiện tại không.

Feature	Số chiều
Normalized attention entropy	1
Gini coefficient	1
Maximum attention score	1
Top-k attention coverage	7
Top-k boundary gap	7
Camera-wise attention mass	6
Camera-wise attention entropy	6
Tổng	29

Nhóm	Metrics
Prediction	Soft-BCE, MAE
Allocation	Mean degradation, R^2, CVaR95
Downstream	Các metrics DriveLM tại cùng average token budget

Và vẽ biểu đồ pareto để theo dõi đường học

![alt text](image.png)

Các phần code cho router mới, bao goomf kiến trúc, và cách gom data mới phải thực hiện trong 1 folder ablation code, ko động vào kiến trúc sẵn có của router visual + text