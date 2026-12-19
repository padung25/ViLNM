# Hiểu ViLNM qua một ví dụ: tìm đúng người giữa những người trông giống nhau

*Tài liệu phục vụ học và trình bày báo cáo — cập nhật ngày 29/09/2026.*

Guolin Xu và cộng sự, [*ViLNM: Visual-Language Noise Modeling for Text-to-Image Person Retrieval*](https://doi.org/10.1109/LSP.2025.3553424), IEEE Signal Processing Letters, 2025, trang 1386–1390.

ViLNM tìm ảnh của một người từ câu mô tả. Điểm đáng chú ý là mô hình vẫn phải học được khi **câu mô tả có chi tiết sai** và **nhiều người khác nhau có ngoại hình gần giống nhau**.

Bạn có thể đọc phần 1–7 để hiểu cách mô hình hoạt động, rồi dùng phần 8–11 để chuẩn bị báo cáo. Phần cuối dành cho câu hỏi sâu hơn; không cần nhớ các phép tính đó để trình bày ý tưởng chính.

> Điểm số và tình huống trong ví dụ dưới đây dùng để minh họa. Phần 8 trình bày số liệu thực nghiệm của bài báo.

## 1. Bắt đầu từ bài toán, chưa cần công thức

Giả sử bạn có một kho ảnh và cần tìm người theo câu:

> “Người mặc áo trắng, đi giày đỏ, đeo túi đen.”

Hệ thống phải đọc câu này, so với các ảnh và đưa ảnh phù hợp nhất lên đầu. Đây là **tìm ảnh người bằng mô tả văn bản**, không phải tạo ra một bức ảnh mới từ câu chữ.

| Người | Áo | Giày | Túi | So với câu truy vấn |
|---|---|---|---|---|
| **A** | Trắng | Đỏ | Đen | Khớp cả ba chi tiết |
| B | Trắng | Xanh | Đen | Khác màu giày |
| C | Đen | Đỏ | Đen | Khác màu áo |

Ví dụ này cho thấy hai khó khăn khác nhau.

**Khó khăn thứ nhất: lời mô tả có thể sai.** Khi tạo dữ liệu huấn luyện, người viết mô tả ảnh A có thể ghi nhầm “túi vàng” thay vì “túi đen”. Nếu mô hình tin hoàn toàn vào câu đó, nó có thể học liên hệ sai giữa từ “vàng” và hình chiếc túi đen. Bài báo gọi đây là *noisy correspondence*: ảnh và mô tả bị lệch nhau một phần hoặc toàn bộ.

**Khó khăn thứ hai: mô tả gần đúng chưa chắc xác định đúng người.** Nếu chỉ chú ý “áo trắng”, mô hình khó phân biệt A với B. Bài báo gọi sự dễ nhầm lẫn giữa các danh tính này là *inter-identity noise*. Hai người giống nhau không có nghĩa dữ liệu bị gán nhãn sai; đây còn là khó khăn tự nhiên của bài toán.

**ViLNM xử lý cả hai:** giảm ảnh hưởng của chi tiết mô tả đáng ngờ, đồng thời học cách phân biệt những người có vẻ ngoài tương tự.

## 2. Nhìn toàn bộ kiến trúc bằng bốn câu hỏi

Bạn chỉ cần nhớ vai trò của bốn thành phần sau:

| Thành phần | Câu hỏi nó giải quyết | Cách hiểu ngắn |
|---|---|---|
| **CLIP** — nền tảng mã hóa ảnh và văn bản | Làm sao máy so được một bức ảnh với một câu? | Biến chúng thành các dãy số có thể so sánh |
| **NTA** — Noise Token Aware | Phần nào trong câu có vẻ không được ảnh hỗ trợ? | Ước lượng nội dung đáng ngờ để xử lý khi học |
| **LA** — Local Aggregation | Làm sao giữ được chi tiết nhỏ có ích? | Tổng hợp thông tin chi tiết từ ảnh và câu |
| **JII** — Joint Inter and Intra-Modal Contrastive Loss | Làm sao học đúng cặp và bớt nhầm người giống nhau? | Đặt thêm yêu cầu về sự gần nhau, khác nhau của các biểu diễn |

NTA, LA và JII là ba thành phần được tác giả đề xuất. CLIP cung cấp nền tảng. Hai hàm mất mát ID và NDF hỗ trợ quá trình học; chúng được giải thích cùng JII ở phần 6.

![Luồng hoạt động giản lược của ViLNM](assets/vilnm/luong_kien_truc.svg)

Đọc hình từ trái sang phải:

1. Khi học, hệ thống có ảnh, câu mô tả đi kèm và nhãn cho biết ảnh thuộc người nào.
2. CLIP tạo ra thông tin **toàn cục** và các **token chi tiết**.
3. LA tổng hợp các token chi tiết; các hàm mất mát đánh giá để điều chỉnh mô hình.
4. NTA dùng token ảnh và văn bản **trước LA** để ước lượng nhiễu. Kết quả phục vụ xử lý câu ở vòng học tiếp theo.

Ở đây, “vòng học” hay **epoch** là một lượt đi qua tập dữ liệu huấn luyện. Không phải toàn bộ tập dữ liệu chỉ được xử lý bằng một phép tính.

**Câu có thể dùng khi giới thiệu hình:**

> “ViLNM xây dựng trên CLIP. NTA giúp mô hình bớt học theo mô tả sai, LA giúp giữ chi tiết phân biệt, còn JII hướng dẫn mô hình phân biệt các danh tính dễ nhầm.”

## 3. CLIP: đưa ảnh và câu về dạng máy có thể so sánh

Máy không trực tiếp hiểu “áo trắng” như con người. Nó biểu diễn thông tin bằng một dãy số, gọi là **vector đặc trưng**. Bạn có thể hình dung vector như một bản mô tả bằng số: ảnh và câu có nội dung phù hợp thì mô hình được huấn luyện để tạo ra các vector tương đồng.

CLIP có hai bộ mã hóa: một bộ đọc ảnh và một bộ đọc văn bản. ViLNM dùng cả hai và tiếp tục huấn luyện chúng cho bài toán tìm người.

### Toàn cục: nhìn bức tranh chung

Đặc trưng toàn cục tóm tắt cả ảnh hoặc cả câu. Trong ví dụ A, nó có thể phản ánh tổng thể một người mặc áo sáng, quần tối và có túi.

Đây là thông tin hữu ích để loại những ảnh khác hẳn. Tuy nhiên, A và B khá giống ở mức tổng thể, nên mô hình còn cần thông tin chi tiết.

Trong CLIP, token đặc biệt **CLS** được dùng làm đại diện toàn ảnh; token kết thúc câu **EOS**, còn gọi là **EOT** trong code, được dùng làm đại diện toàn câu. Khi báo cáo, chỉ cần giải thích chức năng “tóm tắt” của chúng.

### Cục bộ: giữ thông tin từ các phần nhỏ

Phía ảnh chia đầu vào thành các ô nhỏ gọi là **patch**. Phía văn bản chia câu thành các đơn vị gọi là **token**.

| Từ dùng trong bài báo | Có thể hình dung như |
|---|---|
| Patch ảnh | Một ô trong lưới phủ lên ảnh |
| Token văn bản | Một đơn vị chữ mà bộ mã hóa xử lý |
| Đặc trưng toàn cục | Bản tóm tắt cả ảnh hoặc cả câu |
| Đặc trưng cục bộ | Thông tin xuất phát từ các ô ảnh hoặc token chữ |

Các patch là những ô theo lưới, **không phải** hệ thống tự cắt sẵn thành “đầu”, “áo”, “giày”. Sau khi đi qua bộ mã hóa, chúng còn có thông tin ngữ cảnh từ những phần khác của ảnh.

Tương tự, một từ có thể bị tách thành nhiều token. Những phần tiếp theo dùng từ hoặc cụm ngắn để minh họa cho dễ hiểu; thuật toán thực tế làm việc trên token.

## 4. NTA: đừng học quá tin vào chi tiết có vẻ sai

Quay lại **dữ liệu huấn luyện** của A:

| Ảnh thể hiện | Caption được gán cho ảnh |
|---|---|
| Áo trắng, giày đỏ, túi **đen** | “Người mặc áo trắng, đi giày đỏ, đeo túi **vàng**.” |

Nếu bỏ cả cặp ảnh–caption, ta mất luôn các thông tin đúng về áo và giày. Ý tưởng của NTA là **xử lý ở mức token**, để còn tận dụng phần mô tả có ích.

### 4.1 Mỗi token đi tìm vùng ảnh hỗ trợ nó

Với mỗi token, NTA so mức tương đồng với các patch của chính ảnh đi kèm. Nó quan tâm đến **patch khớp nhất**.

Ví dụ minh họa:

| Nội dung trong câu | Mức khớp tốt nhất với một patch | Cách đọc |
|---|---:|---|
| “áo” | 0,70 | Có vùng ảnh khá phù hợp |
| “trắng” | 0,65 | Có vùng ảnh hỗ trợ |
| “túi” | 0,60 | Có vùng ảnh hỗ trợ |
| “vàng” | 0,30 | Ngay cả vùng khớp nhất cũng khớp yếu |

**Số lớn hơn nghĩa là khớp hơn trong ví dụ, không phải xác suất đúng.** NTA suy ra: token “vàng” đáng nghi hơn các token còn lại.

Công thức cốt lõi có thể đọc hoàn toàn bằng lời:

> **Mức nghi nhiễu = 1 − độ tương đồng với patch khớp nhất.**

Đây là Eq.(2)–(3) của bài báo: tính độ tương đồng token–patch rồi lấy giá trị cao nhất cho từng token.

**NTA không biết chắc từ nào sai.** Một token có thể khớp yếu vì ảnh mờ, vật bị che, hoặc mô hình chưa học tốt. Vì vậy, điểm nhiễu là một ước lượng, không phải nhãn đúng/sai tuyệt đối.

### 4.2 Vì sao không xử lý ngay mọi token khớp yếu?

Ở đầu quá trình học, mô hình còn nhận biết chưa tốt. Nếu mọi token đều có điểm khớp thấp và ta xử lý tất cả, câu sẽ mất quá nhiều thông tin.

Bài báo điều chỉnh điểm theo mức trung bình của các token trong câu, rồi cộng một mức cơ sở **0,2**. Cách này giữ sự phân biệt giữa token đáng nghi hơn và ít đáng nghi hơn, đồng thời tránh để mức xử lý tăng quá cao chỉ vì mô hình còn yếu.

Không nên diễn đạt thành “mỗi câu chắc chắn bị xóa đúng 20% số từ”. Đây là cơ chế xác suất; hơn nữa, xử lý bao gồm che, thay và xóa, không chỉ xóa. Chi tiết điều chỉnh xác suất nằm ở phần cuối tài liệu.

### 4.3 Nếu được chọn, token sẽ bị xử lý thế nào?

NTA có ba cách xử lý:

| Cách xử lý | Minh họa trên cụm “túi vàng” | Tỷ lệ trong các token đã được chọn theo quy tắc lý tưởng |
|---|---|---:|
| **Che — mask** | “túi [MASK]” | 60% |
| **Thay ngẫu nhiên — replace** | “túi mưa” | 20% |
| **Xóa — delete** | “túi” | 20% |

“mưa” chỉ minh họa việc thay ngẫu nhiên; code chọn một token trong từ điển.

Điểm cần nói rõ với giảng viên: **NTA không suy ra màu đúng rồi tự sửa “vàng” thành “đen”.** Nó giảm cơ hội mô hình học phụ thuộc vào token đáng ngờ. Token sạch cũng có thể bị chọn vì đây là xử lý ngẫu nhiên.

Việc che ở đây cũng không có nghĩa ViLNM thêm một nhiệm vụ bắt mô hình đoán lại từ bị che như BERT. Trong phương pháp này, che/thay/xóa phục vụ việc học biểu diễn để tìm người.

### 4.4 Kết quả được dùng ở vòng học sau

Dòng thời gian ý tưởng:

| Thời điểm | Việc xảy ra |
|---|---|
| Vòng học hiện tại | Mã hóa ảnh/câu, học từ chúng, đồng thời tính độ khớp token–patch |
| Chuyển sang vòng sau | Dùng thông tin nhiễu vừa thu được để xử lý caption |
| Vòng học tiếp theo | Tiếp tục học từ caption đã xử lý và cập nhật thông tin nhiễu |

NTA tái sử dụng đặc trưng đã có, nên không cần thêm một lượt chạy toàn bộ encoder chỉ để phát hiện nhiễu. Tuy vậy, các phép so sánh và quản lý thông tin nhiễu vẫn có chi phí tính toán.

Bài báo không mô tả đầy đủ cách khởi tạo và lưu điểm giữa các vòng. **Project chọn vòng đầu dùng caption như được cung cấp và bổ sung cơ chế cache**; đó là lựa chọn triển khai, được tách riêng ở phần 9.

**Câu trình bày ngắn:**

> “NTA so từng token với các vùng ảnh. Nếu không có vùng nào khớp tốt, token đó có khả năng được che, thay hoặc xóa trong lần học sau, nhằm giảm ảnh hưởng của mô tả sai.”

## 5. LA: đừng để chi tiết nhỏ bị bỏ qua

A và B cùng có áo trắng và túi đen. Chi tiết giúp phân biệt họ trong ví dụ là **màu giày**.

Đặc trưng toàn cục có thể phản ánh tốt phần áo lớn trong ảnh, nhưng chưa nhấn đủ chi tiết ở đôi giày. LA tạo thêm một biểu diễn được tổng hợp từ các token cục bộ.

### 5.1 LA làm ba việc

**Biến đổi thông tin:** mỗi token đi qua một mạng nhỏ để học cách biểu diễn chi tiết hữu ích. Bài báo mô tả việc giảm số chiều rồi tăng lại.

**Bổ sung một đường ngắn:** token đồng thời đi qua một lớp biến đổi khác, rồi hai kết quả được cộng lại. Đây là ý tưởng đường nối tắt, giúp bổ sung thông tin khi tạo biểu diễn. Đường ngắn này vẫn có tham số được học.

**Giữ phản hồi mạnh theo từng chiều:** sau đó, LA dùng **max pooling** để tổng hợp nhiều token thành một vector.

Có thể đọc Eq.(1) như sau:

> **LA = biến đổi từng token theo hai đường → cộng kết quả → lấy giá trị lớn nhất ở từng chiều.**

### 5.2 Hiểu max pooling bằng một bảng nhỏ

Giả sử ta có ba nhóm thông tin minh họa:

| Token ảnh | Tín hiệu “áo trắng” | Tín hiệu “túi đen” | Tín hiệu “giày đỏ” |
|---|---:|---:|---:|
| Gần thân người | **0,90** | 0,05 | 0,10 |
| Gần chiếc túi | 0,10 | **0,95** | 0,05 |
| Gần đôi giày | 0,10 | 0,05 | **0,85** |
| **Lấy lớn nhất theo từng cột** | **0,90** | **0,95** | **0,85** |

Kết quả tổng hợp giữ được tín hiệu mạnh về cả áo, túi và giày, dù chúng đến từ những token khác nhau.

**Max pooling không chọn một patch duy nhất rồi bỏ mọi patch khác.** Nó chọn giá trị lớn nhất ở từng chiều; mỗi chiều có thể lấy từ một token khác nhau.

Tên các cột chỉ là cách minh họa. Trong mô hình thật, các chiều được học tự động, không nhất thiết có một chiều tên là “giày đỏ”.

LA áp dụng cho cả ảnh và văn bản. Mỗi bên tạo ra một vector cục bộ tổng hợp; khi tính điểm tìm kiếm, ViLNM so **hai vector tổng hợp này**. Đừng nhầm với NTA, nơi mô hình so trực tiếp token chữ với patch ảnh.

Max pooling có thể giúp giữ tín hiệu nổi bật, nhưng không đảm bảo tín hiệu lớn nhất luôn đúng: nhiễu cũng có thể tạo phản hồi mạnh. Hiệu quả phải được kiểm tra bằng thực nghiệm.

**Câu trình bày ngắn:**

> “LA bổ sung góc nhìn chi tiết bên cạnh góc nhìn tổng thể. Nó tổng hợp thông tin nổi bật từ các token, giúp mô hình có thêm cơ sở phân biệt những người mặc gần giống nhau.”

## 6. JII, ID và NDF: mô hình biết cần học theo hướng nào?

CLIP và LA tạo ra các vector. Để các vector đó có ích, ta cần một cách đánh giá mô hình đang làm tốt hay chưa. Đó là vai trò của **hàm mất mát**, thường gọi là **loss**.

Bạn có thể hiểu loss như các tiêu chí chấm bài: mô hình điều chỉnh trọng số để đáp ứng tốt hơn những tiêu chí này.

### 6.1 JII: vừa đối chiếu ảnh–câu, vừa phân biệt trong từng loại dữ liệu

JII gồm hai phần.

**InterC — giữa ảnh và văn bản.** Mô tả gắn với ảnh A cần khớp ảnh A tốt hơn các cặp không tương ứng trong nhóm mẫu đang học. Phép so sánh được thực hiện theo cả chiều ảnh tìm câu và câu tìm ảnh.

**IntraC — trong cùng một loại dữ liệu.** Chỉ nhìn ảnh với ảnh, biểu diễn của A và B không nên quá giống nhau chỉ vì cùng áo trắng. Chỉ nhìn câu với câu, mô tả gắn với các danh tính khác nhau cũng cần có khả năng phân biệt.

| Quan hệ | Điều JII khuyến khích |
|---|---|
| Ảnh A ↔ câu mô tả gắn với A | Khớp tốt hơn |
| Ảnh A ↔ ảnh của người B | Giảm sự nhầm lẫn giữa hai danh tính |
| Câu của A ↔ câu của người B | Giảm sự nhầm lẫn giữa hai danh tính |

“Gần” và “xa” nói về **các vector trong không gian biểu diễn**, không phải vị trí của người trong ảnh.

Phần IntraC chỉ xét các mẫu **khác danh tính** làm đối tượng cần tách biệt. Ảnh khác của cùng người không bị coi là người khác chỉ vì khác góc chụp.

Bài báo kết hợp hai phần bằng:

**JII = InterC + 0,1 × IntraC.**

Đây là trực giác của Eq.(6)–(8). Công thức IntraC còn giữ điểm của cặp ảnh–câu tương ứng làm mốc, chứ không chỉ là một phép đẩy các ảnh ra xa tùy ý.

### 6.2 ID: đặc trưng phải chứa thông tin về danh tính

ID loss yêu cầu mô hình dự đoán đúng nhãn người của ảnh hoặc câu trong tập huấn luyện. Nó giúp biểu diễn phục vụ việc phân biệt người, thay vì chỉ nhận ra những nhóm chung như “áo trắng” hoặc “có túi”.

Bộ phân loại ID dùng trong lúc học. Khi tra cứu, hệ thống xếp hạng bằng độ tương đồng, không bắt buộc người trong kho ảnh phải là một nhãn đã từng xuất hiện trong tập train.

### 6.3 NDF: hướng dẫn phân bố điểm khớp và giảm ảnh hưởng của giám sát nhiễu

Thay vì chỉ xem một điểm đơn lẻ, NDF đối chiếu **cách mô hình phân bố điểm khớp cho các mẫu** với phân bố mục tiêu từ nhãn. Bài báo sử dụng NDF nhằm hạn chế sự quá tự tin khi học từ dữ liệu có nhiễu.

Trong cách triển khai đã chọn của project, nhiều mẫu cùng ID đều được đưa vào phân bố mục tiêu. Không cần trình bày phép tính KL chi tiết để giải thích vai trò này.

NDF không phải bộ phát hiện từ sai như NTA, và không bảo đảm nhãn sai sẽ tự được sửa.

### 6.4 Ghép các yêu cầu lại

| Thành phần | Vai trò khi học |
|---|---|
| NTA | Xử lý đầu vào văn bản có khả năng chứa nhiễu |
| LA | Tạo thêm biểu diễn chi tiết |
| JII | Hướng dẫn khớp ảnh–câu và phân biệt các danh tính dễ nhầm |
| ID loss | Hướng dẫn nhận biết danh tính trong tập train |
| NDF loss | Hướng dẫn phân bố điểm khớp; được dùng để hỗ trợ học với nhiễu |

Hàm mục tiêu tổng ở Eq.(9) là:

**Loss tổng = NDF + ID + JII.**

NTA và LA không phải hai số hạng loss riêng trong công thức này. Chúng tác động vào dữ liệu và biểu diễn mà các loss dùng để huấn luyện.

**Câu trình bày ngắn:**

> “JII không chỉ học ảnh nào khớp câu nào, mà còn giảm nhầm lẫn giữa các danh tính trong cùng loại dữ liệu. ID và NDF là hai yêu cầu bổ sung để học biểu diễn phân biệt và ổn định hơn khi có nhiễu.”

## 7. Học xong thì tìm người như thế nào?

Cần phân biệt rõ **huấn luyện** với **tra cứu**, còn gọi là suy luận.

| Huấn luyện | Tra cứu |
|---|---|
| Có cặp ảnh–caption và nhãn người để học | Có câu truy vấn và kho ảnh cần xếp hạng |
| NTA xử lý caption theo ước lượng nhiễu | Không dùng NTA để lọc câu truy vấn |
| Tính NDF, ID, JII và cập nhật trọng số | Không tính các loss để cập nhật mô hình |
| Học cách tạo đặc trưng tốt | Dùng đặc trưng đã học để tính điểm |

Khi tra cứu:

1. Mã hóa các ảnh trong kho thành đặc trưng toàn cục và cục bộ; có thể tính sẵn nếu mô hình và ảnh không đổi.
2. Mã hóa câu cần tìm thành hai loại đặc trưng tương ứng.
3. Tính điểm toàn cục và điểm cục bộ với từng ảnh.
4. Kết hợp hai điểm rồi xếp hạng.

Câu truy vấn không qua che/thay/xóa của NTA, nhưng vẫn qua bước tách token và giới hạn độ dài của encoder.

Bài báo sử dụng:

**Điểm cuối = 0,25 × điểm toàn cục + 0,75 × điểm cục bộ.**

Ví dụ dưới đây dùng câu đúng “áo trắng, giày đỏ, túi đen” để tìm A:

| Ảnh | Điểm toàn cục | Điểm cục bộ | Điểm cuối | Hạng |
|---|---:|---:|---:|---:|
| A — đúng người | 0,62 | **0,70** | **0,6800** | **1** |
| B — giày xanh | **0,66** | 0,58 | 0,6000 | 2 |
| C — áo đen | 0,50 | 0,55 | 0,5375 | 3 |

Chỉ dùng điểm toàn cục thì B đứng đầu. Khi cộng thông tin cục bộ, A lên đầu. Đây là một ví dụ cho thấy **vì sao kết hợp hai góc nhìn có thể hữu ích**, không phải bảo đảm điểm cục bộ luôn sửa được lỗi toàn cục.

Các điểm này không phải xác suất đúng. Hệ số 0,75 cũng không có nghĩa “75% độ chính xác do LA tạo ra”; nó chỉ là trọng số khi cộng hai điểm.

## 8. Bài báo có bằng chứng gì cho các ý tưởng đó?

### 8.1 Hiểu Rank-1 trước khi đọc số liệu

**Rank-1** là tỷ lệ câu truy vấn có ảnh đúng người nằm ở vị trí đầu tiên. Ví dụ, 77 trong 100 câu có kết quả đầu tiên đúng thì Rank-1 là 77%.

**Rank-5** hỏi trong 5 ảnh đầu có ít nhất một ảnh đúng hay không. **mAP** và **mINP** xét thêm chất lượng thứ hạng của nhiều ảnh đúng; chúng hữu ích khi một người có nhiều ảnh trong kho.

Bảng rút gọn từ **Table I, trang 4 của PDF**:

| Phương pháp | CUHK-PEDES Rank-1 | ICFG-PEDES Rank-1 | RSTPReid Rank-1 |
|---|---:|---:|---:|
| IRRA | 73,38% | 63,46% | 60,20% |
| RDE | 75,94% | 67,68% | 65,35% |
| **ViLNM** | **76,95%** | **69,01%** | **66,70%** |

Có thể nói: “ViLNM đạt Rank-1 cao hơn các phương pháp đối chiếu này trên cả ba bộ dữ liệu trong bảng của bài báo.”

Không nên suy ra từ bảng này rằng ViLNM chắc chắn tốt hơn trên mọi bộ dữ liệu, hoặc project VN3K đã đạt những số đó.

### 8.2 Bỏ từng thành phần để xem tác dụng

Tác giả làm **ablation**: giữ các phần còn lại và lần lượt bỏ một thành phần. Table II, trang 4, cho kết quả:

| Cấu hình | CUHK-PEDES Rank-1 | Giảm so với đầy đủ | ICFG-PEDES Rank-1 | Giảm so với đầy đủ |
|---|---:|---:|---:|---:|
| Đầy đủ NTA + LA + JII | **76,95%** | — | **69,01%** | — |
| Bỏ NTA | 72,22% | 4,73 điểm % | 64,39% | 4,62 điểm % |
| Bỏ LA | 74,03% | 2,92 điểm % | 64,46% | 4,55 điểm % |
| Bỏ JII | 76,62% | 0,33 điểm % | 68,66% | 0,35 điểm % |

Cách diễn giải phù hợp:

- **NTA tạo chênh lệch Rank-1 lớn nhất khi bị loại bỏ trong các thí nghiệm này.**
- LA cũng có tác dụng đáng kể, đặc biệt trên ICFG-PEDES.
- JII giúp tăng Rank-1 ít hơn. Bảng không cung cấp độ biến động qua nhiều lần chạy, nên chưa đủ để kết luận mức tăng nhỏ có ý nghĩa thống kê.

Đây là “điểm phần trăm”, không phải mức tăng tương đối. Cũng không cộng ba mức giảm lại để tính đóng góp tổng, vì các thành phần có thể ảnh hưởng lẫn nhau.

Fig.3 minh họa kết quả truy vấn của hai mô hình được huấn luyện có và không có NTA. **Hình đó không có nghĩa NTA đang trực tiếp lọc câu query lúc tra cứu.**

## 9. Phần nào là bài báo, phần nào là project VN3K?

Khi báo cáo, nên nói rõ ranh giới này:

| Nội dung | Thuộc bài báo | Thuộc cách tái hiện của project |
|---|---|---|
| Backbone | CLIP ViT-B/16 và text encoder, cùng phiên bản như IRRA | Tái sử dụng mã nền từ IRRA |
| LA | Biến đổi qua MLP và FC, cộng rồi max pooling | Chọn kích thước 512→256→1024, BN và các chi tiết lớp |
| NTA | So token–patch, ước lượng nhiễu, che/thay/xóa để học ở epoch tiếp theo | Vòng đầu chưa thêm NTA, cache điểm và refresh token sau một số epoch |
| Các loss | NDF + ID + JII; JII gồm InterC và IntraC | Quy định cụ thể loss áp vào nhánh nào và cách cộng |
| Thực nghiệm | CUHK-PEDES, ICFG-PEDES, RSTPReid | VN3K tiếng Việt và các biến thể nhiễu được cung cấp |
| Kết quả | Các số ở Table I–II của PDF | Chỉ công bố sau khi có log chạy và đánh giá của project |

Bài báo nói tham số huấn luyện theo IRRA, nhưng không ghi hết các lựa chọn cài đặt. Những chi tiết phải tự quyết định không nên được giới thiệu như thông số do tác giả xác nhận.

Bản tái hiện dùng các lựa chọn sau khi chạy cấu hình mặc định.

- Hai nhánh LA có trọng số riêng. Mỗi nhánh chuẩn hóa L2 và chỉ đưa token hợp lệ qua BatchNorm.
- NTA lưu điểm theo vị trí gốc của token. Sau 5 epoch chưa cập nhật, token được giữ nguyên để lấy điểm mới. Nếu mọi token đều bị thay đổi, giữ lại token đầu.
- NDF dùng KL đối xứng theo hai chiều ảnh–câu và câu–ảnh với nhãn cùng ID. Cộng NDF và JII của hai nhánh toàn cục và cục bộ. ID loss dùng chung classifier cho hai đặc trưng toàn cục.
- Adam dùng learning rate gốc 0,00001. Bias của backbone dùng hệ số 2, LA và classifier dùng hệ số 5. Sau 5 epoch warmup, learning rate giảm theo cosine.
- Khi thử mSigLIP hoặc SigLIP 2, mô hình lấy đặc trưng toàn câu ở vị trí cuối. Mỗi patch qua lớp MAP riêng để tính LA và NTA. Các lệnh mẫu trong README giữ cố định bảng embedding của token.

Một khó khăn riêng của VN3K là **tách token tiếng Việt**. Dùng `encode_full` trong [tokenization.py](../datasets/tokenization.py) trên `vn3k_traocau_00.json`, có 6.608/8.604 câu train và 3.201/4.000 câu test vượt giới hạn 75 token nội dung của CLIP. Tỷ lệ này cho biết bao nhiêu câu bị cắt. Muốn biết bao nhiêu token bị mất cần đo thêm độ dài từng câu.

Vì vậy, hiệu quả trên VN3K còn chịu ảnh hưởng của ngôn ngữ và lượng nội dung được giữ lại. Không nên lấy kết quả VN3K để đối chiếu trực tiếp như cùng một phép thử với ba benchmark trong bài báo.

**Câu có thể đưa vào báo cáo đồ án:**

> “Em tái hiện phương pháp ViLNM trên VN3K. Em giữ các thành phần chính của bài báo và công khai những chi tiết triển khai mà bài báo chưa mô tả đầy đủ. Kết quả VN3K được đánh giá riêng, không thay thế cho kết quả tác giả công bố.”

## 10. Dàn ý trình bày khoảng 6–8 phút

| Slide | Nội dung nên đưa lên | Điều cần nói |
|---|---|---|
| **1. Bài toán** | Bảng A, B, C và câu truy vấn | “Tìm đúng người khó vì nhiều người mặc giống nhau.” |
| **2. Hai vấn đề** | Caption “túi vàng” của ảnh túi đen; A và B cùng áo trắng | “Dữ liệu có thể mô tả sai; các danh tính khác nhau còn có thể rất giống nhau.” |
| **3. Tổng quan** | Hình kiến trúc trong phần 2 | “CLIP mã hóa, NTA xử lý nhiễu, LA giữ chi tiết, JII hướng dẫn phân biệt.” |
| **4. NTA** | Bảng token–patch và ba cách che/thay/xóa | “Đây là ước lượng và xử lý ngẫu nhiên, không phải tự sửa caption thành đáp án đúng.” |
| **5. LA và JII** | Bảng max pooling; quan hệ ảnh–câu, ảnh–ảnh, câu–câu | “LA cải thiện biểu diễn; JII đặt yêu cầu học cho biểu diễn đó.” |
| **6. Tra cứu và kết quả** | Điểm kết hợp 0,25/0,75 và bảng ablation rút gọn | “NTA chỉ phục vụ huấn luyện. Khi tra cứu dùng đặc trưng để xếp hạng.” |
| **7. Phạm vi đồ án** | VN3K, giới hạn token tiếng Việt, các giả định | “Đây là tái hiện phương pháp trên dữ liệu khác; cần đánh giá riêng.” |

Có thể chèn [sơ đồ kiến trúc SVG](assets/vilnm/luong_kien_truc.svg) vào slide và giữ chú thích “hình minh họa”.

**Lời mở đầu gợi ý:**

> “Giả sử ta cần tìm một người mặc áo trắng, đi giày đỏ và đeo túi đen trong một kho ảnh. Có hai vấn đề: người viết mô tả có thể ghi sai màu túi, và nhiều người trong kho ảnh có thể cùng mặc áo trắng. ViLNM được đề xuất để học tốt hơn trong những tình huống như vậy. Phương pháp kết hợp xử lý token đáng ngờ, khai thác chi tiết cục bộ và học phân biệt các danh tính dễ nhầm.”

**Lời kết gợi ý:**

> “Điểm em rút ra từ ViLNM là một cặp ảnh–mô tả chưa hoàn hảo vẫn có thể chứa thông tin hữu ích. Phương pháp cố gắng giảm ảnh hưởng của phần đáng ngờ, đồng thời tận dụng chi tiết để phân biệt người. Kết quả ablation trong bài báo ủng hộ vai trò của các thành phần này; với VN3K, em cần kiểm chứng thêm ảnh hưởng của tiếng Việt và giới hạn độ dài đầu vào.”

## 11. Những câu giảng viên có thể hỏi

**NTA có biết từ nào thực sự sai không?**  
Không. Nó ước lượng qua độ tương đồng token–patch. Khớp yếu có thể do mô tả sai, nhưng cũng có thể do ảnh không rõ hoặc mô hình chưa học tốt.

**Tại sao không bỏ cả cặp ảnh–caption bị nhiễu?**  
Vì caption có thể chỉ sai một chi tiết, còn nhiều chi tiết đúng vẫn giúp mô hình học. NTA cố tận dụng phần còn có ích.

**Thay bằng token ngẫu nhiên có làm câu sai thêm không?**  
Có thể. Đây là một cách gây biến đổi đầu vào để giảm phụ thuộc vào token được chọn, không phải cách tạo câu đúng ngữ pháp hoặc khôi phục sự thật.

**LA khác NTA ở đâu, khi cả hai đều dùng thông tin cục bộ?**  
NTA đối chiếu token chữ với patch ảnh để ước lượng nhiễu lúc học. LA tổng hợp token thành vector chi tiết dùng cho cả học và tra cứu.

**JII có đẩy ảnh khác của cùng người ra xa không?**  
Phần IntraC chỉ dùng mẫu khác danh tính trong tập đối chiếu cùng loại dữ liệu. Không nên đánh đồng “khác ảnh” với “khác người”.

**Tại sao không dùng NTA để sửa query lúc tìm kiếm?**  
Lúc tra cứu không biết ảnh đúng để đối chiếu với query. Phương pháp sử dụng lợi ích NTA đã tạo ra trong huấn luyện, rồi mã hóa ảnh và query độc lập.

**Mô hình có tìm được người chưa xuất hiện trong tập train không?**  
Cơ chế tìm kiếm dựa trên độ tương đồng đặc trưng, không dựa vào dự đoán một nhãn ID train có sẵn. Mức độ khái quát sang người mới phải được đo trên tập đánh giá phù hợp.

**Có thể nói NTA luôn là thành phần quan trọng nhất không?**  
Chỉ nên nói việc bỏ NTA gây giảm Rank-1 lớn nhất trong các cấu hình ablation được báo cáo. Chưa có cơ sở để mở rộng thành kết luận cho mọi dữ liệu và mọi thiết lập.

**Có phải cứ nhiều chi tiết thì sẽ phân biệt được đúng người?**  
Không. Hai người có thể giống nhau ở mọi đặc điểm nhìn thấy, hoặc caption không đủ chi tiết. LA và JII không tạo ra thông tin mà đầu vào vốn không có.

## Phần đọc thêm: vài chi tiết để trả lời khi được hỏi sâu

### A. Phép điều chỉnh của NTA hoạt động ra sao?

Dùng bốn điểm khớp minh họa ở phần 4:

| Token minh họa | Điểm khớp tốt nhất | Mức nghi nhiễu = 1 − điểm khớp | Sau khi trừ trung bình và cộng 0,2 |
|---|---:|---:|---:|
| áo | 0,70 | 0,30 | 0,0625 |
| trắng | 0,65 | 0,35 | 0,1125 |
| túi | 0,60 | 0,40 | 0,1625 |
| vàng | 0,30 | 0,70 | 0,4625 |

Mức nghi nhiễu trung bình là **0,4375**. Chẳng hạn với “vàng”:

**0,70 − 0,4375 + 0,20 = 0,4625.**

Vì vậy, trong ví dụ này token “vàng” có xác suất được chọn xử lý là 46,25%, cao hơn các token còn lại. Trung bình bốn giá trị sau điều chỉnh là 0,2.

Đó vẫn là kỳ vọng xác suất, không phải yêu cầu mỗi câu phải xử lý một số token cố định. Nếu điểm ra ngoài [0,1], project kẹp lại vào miền xác suất; quy tắc refresh và giữ ít nhất một token cũng có thể làm tỷ lệ xử lý thực tế khác 20%. Các cách xử lý biên này không được bài báo mô tả đầy đủ.

### B. Có hai lưu ý khi đọc công thức loss

Eq.(6)–(7) trong PDF đặt nhiệt độ τ theo cách dễ gây nhập nhằng. Project dùng cách chia độ tương đồng cho τ **bên trong hàm mũ**, như trong [hàm tính loss](../model/objectives.py).

Ngoài ra, IntraC theo cấu trúc công thức của bài báo có thể mang giá trị âm; điều đó không tự động báo lỗi. Với cosine bị giới hạn trong [-1,1], nhiệt độ cố định dương và batch hữu hạn có negative hợp lệ, không nên nói loss này “âm vô hạn”. Phần trình bày ý tưởng chỉ cần giải thích quan hệ giữa mẫu cùng ID và khác ID.

### C. Nếu cần mở code để minh họa

| Muốn chỉ cho giảng viên xem | File |
|---|---|
| Ghép CLIP, đặc trưng toàn cục và LA | [model/build.py](../model/build.py) |
| Cách tổng hợp chi tiết bằng LA | [model/layers.py](../model/layers.py) |
| Ước lượng nhiễu và che/thay/xóa token | [model/nta.py](../model/nta.py) |
| JII, NDF và ID loss | [model/objectives.py](../model/objectives.py) |
| Kết hợp điểm và xếp hạng ảnh | [utils/metrics.py](../utils/metrics.py) |
| Các tham số mặc định khi tái hiện bài báo | [utils/options.py](../utils/options.py) |

## Nguồn để đối chiếu khi viết báo cáo

- **Bài toán và hai loại nhiễu:** PDF trang 1, Fig.1 và §I.
- **Tổng quan kiến trúc, toàn cục/cục bộ:** trang 2, Fig.2 và §III-A.
- **LA:** trang 3, Eq.(1).
- **NTA:** trang 3, §III-B, Eq.(2)–(5).
- **JII và mục tiêu huấn luyện:** trang 3–4, §III-C, Eq.(6)–(9).
- **Tham số và kết quả tác giả:** trang 4, §IV, Table I–II và Fig.3.
- Thiết kế tái hiện trên VN3K được ghi trong [cấu hình mặc định](../utils/options.py) và [README](../README.md).

Số trang ở trên tính từ trang đầu của file PDF, tương ứng các trang 1386–1390 của tạp chí. Khi trích số liệu, ghi rõ nguồn bài báo; khi dùng ví dụ A/B/C và các điểm minh họa, ghi “ví dụ giải thích”.
