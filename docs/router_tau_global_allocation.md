# DriveLM Router — Ngưỡng τ và Global Allocation

Phân tích dùng 34.138 QA từ subset train DriveLM với hệ số lấy mẫu template α = 0,7. Mỗi QA có NLL của câu trả lời chuẩn khi dùng toàn bộ visual tokens và khi giữ các mức $k \in \{8,16,32,64,128,256,512\}$. Các kết quả dưới đây đo bằng teacher-forced NLL.

## Confidence Ratio và mức suy giảm

Với QA thứ $i$ và mức $k$,

$$
\Delta\mathrm{NLL}_{i,k} = \mathrm{NLL}_{i,k}-\mathrm{NLL}_{i,\mathrm{ref}},
\qquad
R_{i,k} = \exp(-\Delta\mathrm{NLL}_{i,k}).
$$

$R_{i,k}=0{,}95$ nghĩa là confidence tính từ NLL còn 95% so với bản full của chính QA đó. Khi đánh giá suy giảm, dùng $d_{i,k}=1-\min(R_{i,k},1)$. Ví dụ, $R_{i,k}=0{,}95$ cho suy giảm 5%, còn $R_{i,k}=1{,}02$ cho suy giảm 0%. Giới hạn tại 1 cũng được dùng trong mục tiêu của Global Allocation.

## Adaptive Oracle theo ngưỡng τ

Với một ngưỡng chung $\tau$, duyệt các mức $k$ từ nhỏ đến lớn và chọn mức đầu tiên đạt $R_{i,k}\geq\tau$. Nếu cả bảy mức đều trượt, gán $k_i=512$ theo quy tắc dự phòng. Lưu riêng tỷ lệ trượt khi báo cáo để phân biệt các QA thực sự đạt ngưỡng.

Điều kiện tương đương là $\Delta\mathrm{NLL}_{i,k}\leq-\ln\tau$.

| τ | ΔNLL tối đa |
|---:|---:|
| 0,950 | 0,051293 |
| 0,980 | 0,020203 |
| 0,988 | 0,012073 |
| 0,995 | 0,005013 |

Ngưỡng càng cao thì yêu cầu giữ confidence càng chặt. Mean k là kết quả của việc chọn $k_i$ cho toàn bộ QA. Nếu QA có $R_{i,8}=0{,}94$, $R_{i,16}=0{,}97$ và $R_{i,32}=0{,}99$, nó nhận $k=16$ ở $\tau=0{,}95$ và $k=32$ ở $\tau=0{,}98$.

## Global Allocation theo ngân sách

Đặt ngân sách trung bình $\bar B$ và tổng ngân sách $B=N\bar B$, với $N$ là số QA. Mục tiêu là tối đa hóa confidence trung bình đã chặn, tương đương giảm thiểu Mean Degradation.

$$
\max_{k_1,\ldots,k_N}\frac{1}{N}\sum_{i=1}^N\min(R_{i,k_i},1)
\qquad\text{với}\qquad
\sum_{i=1}^N k_i\leq B.
$$

Với một mức giá $\lambda$ cho mỗi visual token, chọn độc lập cho từng QA

$$
k_i(\lambda) = \arg\max_{k\in K}\left[\min(R_{i,k},1)-\lambda k\right].
$$

1. Duyệt đủ bảy mức cho từng QA. Nếu nhiều mức có cùng điểm, ưu tiên mức ít token hơn.
2. Dùng binary search cho $\lambda$. Khi tổng token vượt $B$, tăng $\lambda$. Khi tổng token thấp hơn $B$, thử giảm $\lambda$.
3. Từ nghiệm khả thi, tận dụng phần ngân sách dư bằng các nâng cấp có lợi về confidence và nằm trong giới hạn còn lại. Các mức $k$ rời rạc nên nghiệm có thể dùng ít hơn ngân sách đặt.

Đây là cách giải xấp xỉ bài toán phân bổ rời rạc. Phép chọn xét trực tiếp mọi cặp $(R_{i,k},k)$ nên áp dụng được khi NLL biến động theo $k$. Khi đặt 224 tokens/QA trở lên trong sweep này, nghiệm dùng trung bình 219,47 tokens/QA vì đã bão hòa mục tiêu confidence đã chặn.

## So sánh tại cùng số token thực dùng

- **Mean k** là số visual tokens trung bình mà mỗi phương pháp giữ.
- **Mean Degradation** là trung bình của $d_{i,k_i}$ trên toàn bộ QA.
- **CVaR₉₅** là mức suy giảm trung bình của 5% QA có $d_{i,k_i}$ cao nhất. Nhóm 5% được xác định riêng cho mỗi phương pháp.
- **Label entropy** là entropy của phân bố $k_i$ chia cho $\ln 7$. Giá trị cao hơn cho thấy các nhãn $k$ phân bố đều hơn.

Để khớp Mean k khi một ngưỡng đơn lẻ không đạt đúng ngân sách, thực nghiệm trộn hai chính sách ngưỡng liền kề với tỷ lệ tính theo số token thực dùng. Việc trộn độc lập với nội dung QA và khớp ngân sách theo kỳ vọng. CVaR₉₅ được tính trên phân bố suy giảm của hỗn hợp.

| Mean k | Phương pháp | τ tương ứng | Mean Degradation | CVaR₉₅ |
|---:|---|---:|---:|---:|
| 44 | Global Allocation | — | 1,358% | 10,033% |
| 44 | Adaptive Oracle | ≈ 0,927536 | 2,116% | 7,797% |
| 112 | Global Allocation | — | 0,478% | 4,919% |
| 112 | Adaptive Oracle | ≈ 0,984712 | 0,680% | 5,130% |

Cột $\tau$ ghi ngưỡng dưới trong cặp dùng để khớp ngân sách. Ở 44 tokens/QA, Global Allocation có mức suy giảm trung bình thấp hơn, còn Adaptive Oracle có suy giảm thấp hơn trong nhóm 5% QA chịu ảnh hưởng nặng nhất. Trong các mốc ngân sách đã thử, 112 là mốc đầu tiên Global Allocation cải thiện cả hai chỉ số tại cùng Mean k.

**Mean k tại elbow là một ứng viên cần kiểm tra thêm.** Elbow phụ thuộc vào dải ngân sách, cách chuẩn hóa, khoảng cách giữa các mốc và trọng số của hai chỉ số chất lượng. Một điểm có Chord Score cao vẫn có thể có CVaR₉₅ vượt mức chấp nhận. Ngoài ra, Mean k là trung bình của các mức $k_i$ đã chọn. Ví dụ, 44 tokens/QA vẫn có thể gồm các câu dùng 8, 64 hoặc 128 token.

Để chốt ngân sách, so sánh điểm elbow với vài mốc lân cận trên cả Mean Degradation và CVaR₉₅, rồi so sánh hai phương pháp tại **cùng Mean k thực dùng**. Nếu có giới hạn suy giảm cho nhóm QA tệ nhất, kiểm tra giới hạn đó trước khi chọn mốc. Các mốc còn phù hợp có thể được đưa sang validation để đo chất lượng generation bằng metric DriveLM.

## Cách chọn điểm vận hành

### 1. Sweep Adaptive Oracle theo τ

Để **khảo sát ngưỡng gần bản full**, bắt đầu từ **0,900 đến 1,000 với bước 0,005**. Tại mỗi ngưỡng, chọn $k_i$ cho từng QA, rồi tính Mean k, Mean Degradation, CVaR₉₅ và tỷ lệ không đạt ngưỡng. Có thể quét lại với bước **0,001** quanh ứng viên. Ví dụ, quanh $\tau=0{,}928$ có thể thử từ **0,920 đến 0,936**.

Để **so sánh trên toàn dải 8–192 tokens/QA**, tìm ngưỡng theo từng ngân sách đích trong miền $\tau\in[0,1]$. Mean k tăng hoặc giữ nguyên khi tăng $\tau$, nên có thể dùng binary search trên các Confidence Ratio quan sát được, là các ngưỡng nơi chính sách chọn $k$ có thể đổi. Tìm ngưỡng cao nhất có Mean k không vượt ngân sách đích. Khi cần, dùng thêm ngưỡng liền kề phía trên để khớp Mean k theo kỳ vọng như phần so sánh. Trên tập này, các đầu mút **8 và 192 tokens/QA** tương ứng với $\tau$ khoảng **0,064027 và 0,998654**. Vì vậy, sweep bắt đầu từ 0,900 chỉ bao phủ phần từ khoảng 32 tokens/QA trở lên.

### 2. Sweep Global Allocation theo ngân sách

Để **so sánh trên dải chung**, dùng các mốc $\bar B\in\{8,16,24,32,48,64,80,96,112,128,160,192\}$ tokens/QA. Tại mỗi mốc, đặt $B=N\bar B$, tìm $\lambda$, chọn $k_i$ và ghi các chỉ số theo **Mean k thực dùng**. Ghép Adaptive Oracle với các Mean k này để hai đường có cùng các mốc so sánh. Để khảo sát riêng Global Allocation tới vùng bão hòa, sweep đã thử thêm **224, 256 và 512** tokens/QA.

### 3. Tính Chord Score và quét lại quanh elbow

Chuẩn hóa min–max từng biến $C=\mathrm{Mean\ k}$, $D=\mathrm{Mean\ Degradation}$ và $V=\mathrm{CVaR}_{95}$ trên dữ liệu gộp của cả hai phương pháp trong dải **8–192 tokens/QA**. Đặt $x=\hat C$ và $y=(\hat D+\hat V)/2$. Với mỗi đường, nối hai điểm ở ngân sách 8 và 192. Gọi $y_{\mathrm{chord}}(x)$ là giá trị trên đường nối và $m$ là độ dốc của đường đó. Chọn điểm có Chord Score lớn nhất,

$$
\mathrm{ChordScore}(x,y)=\frac{y_{\mathrm{chord}}(x)-y}{\sqrt{1+m^2}}.
$$

Lưới ban đầu cho elbow **48 tokens/QA** ở cả hai phương pháp. Để kiểm tra quanh điểm này, giữ nguyên các đầu mút và khoảng chuẩn hóa, rồi chạy thêm từng mốc **32–64 với bước 1 token/QA** cho cả hai đường. Ở dải tinh này, các ngưỡng tương ứng của Adaptive Oracle vào khoảng **0,896772–0,955481**. Kết quả Chord Score chọn **42 tokens/QA cho Global Allocation** và **44 tokens/QA cho Adaptive Oracle**.

**Ideal Point ba mục tiêu cho Global Allocation.** Chuẩn hóa theo toàn bộ sweep Global Allocation và chọn điểm giảm thiểu $\sqrt{\hat C^2+\hat D^2+\hat V^2}$. Theo tiêu chí này, điểm gần lý tưởng nhất trên lưới bước 1 đã thử là **50 tokens/QA**, với Mean Degradation **1,193%** và CVaR₉₅ **8,912%**. Tiêu chí này dùng trực tiếp ba trục và một phạm vi chuẩn hóa khác với phép so sánh Chord Score.

Các kết quả trên mô tả oracle trên tập train dựa vào NLL của đáp án chuẩn. Chất lượng generation theo metric DriveLM cần được đo riêng trên validation.
