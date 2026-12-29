# Kiểm tra T3b/T4d và protocol v2

Đối chiếu code với supervision_layer17.zip: T3b same-template và T4d penalty=1/10 đều cấp K=64
cho toàn bộ 3.413 QA test, degradation bằng Fixed-64 (2.966889%). Không thấy hard-code class 64
hoặc lỗi dấu RankNet. Chưa có kết quả training v2; sửa implementation không đảm bảo cải thiện thực nghiệm.

## T3b

Ranking cùng transition không xác định offset/scale giữa transition. Ranking trong cùng nhóm còn không
xác định offset giữa nhóm. Global affine calibration v1 không giải quyết được điều này; positive clipping
đưa hai transition same-template về slope 0; exact-question có slope khoảng 603 do variance score rất nhỏ.

V2 chuẩn hóa score riêng transition, fit group-centered positive ridge slope bằng TRAIN predictions/labels,
thêm train group utility prior với shrinkage, fallback global prior cho nhóm mới. Không fit calibration trên
validation rồi chọn best bằng chính validation đó. Đây là ranking + magnitude calibration, không phải
ranking thuần. Partner sampler ưu tiên đúng task/template/question thay vì mọi variant chỉ ghép template.

## T4d

Squared minibatch penalty v1 đúng công thức đã đề xuất, không phải code gõ sai loss. Nhưng nó tạo constraint
trên từng batch (gồm partner lấy mẫu không đều), không phải mean trên các QA train duy nhất. Không có entropy,
nghiệm tập trung một budget có thể suy biến. Inference -logits cũng không có bảo đảm cùng đơn vị degradation,
và không bỏ token pressure đã học trước khi allocator thêm giá token lần nữa.

V2: L=(E[d]+T sum(p log p))/s + dual*(E[K]/B-1), s=train mean original d, T=0.01.
Chỉ uniform anchors đóng góp pointwise objective. Nonnegative dual fixed trong epoch, cập nhật từ
predicted mean K trên toàn train mỗi epoch; khởi tạo bằng train entropy-constrained oracle.
Head bias khởi tạo bằng train mean soft policy để giảm nguy cơ sập softmax sớm.
Grid dual_lr=0.1/0.5/1.0 thay grid squared penalty v1.

Ở optimum theo p: p proportional exp(-(d+price*K)/T), price=dual*s/B.
Inference lấy -T*logits-price*K để khôi phục d tới row constant rồi mới chạy allocator.
Best checkpoint lưu đúng price của epoch train tương ứng; latest lưu next_dual cho resume.
Đây là objective v2 có entropy/primal-dual, không phải ablation T4d-v1 giữ nguyên loss.

## Kiểm thử và giới hạn

Numerical tests kiểm tra group-offset invariance, ridge ổn định, entropy policy đạt budget,
giải mã khôi phục original costs và giữ allocation thích nghi trên dữ liệu tổng hợp.
Kaggle chạy CPU autograd preflight trên chính production loss: gradient dấu RankNet và stationary point
của entropy objective. Local thiếu PyTorch/CUDA nên autograd test skip; chưa train v2 hoặc chạy official.
Không ép histogram phải đa dạng. Nếu mô hình không quan sát được tín hiệu, constant allocation vẫn có thể xảy ra.

Rerun: kaggle_router_layer17_t3_t4_rerun.ipynb (33 E1, 17 waves, seed 42).
Official: kaggle_router_layer17_t2a_e1_official.ipynb (Soft-BCE import/train + MSE train mới).
Không resume optimizer T3/T4 v1 vào v2. Frozen feature cache cũ vẫn dùng được sau kiểm tra hash.
