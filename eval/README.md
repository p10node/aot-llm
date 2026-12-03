# Bộ đề tiếng Việt (seed)

`vi_seed.jsonl` là 30 câu hỏi do người bản ngữ viết, dùng để xem một mô hình nhỏ đã biên dịch bằng aot-llm có dùng được cho tiếng Việt hay không. `score.py` hỏi mô hình từng câu và chấm điểm.

**Tình trạng:** 30 mục `vi-001` … `vi-030` đang để trống, chờ người bản ngữ viết. Chưa có điểm số nào.

## Định dạng

Mỗi dòng là một đối tượng JSON, mã hoá UTF-8, chữ ở dạng Unicode dựng sẵn (NFC).

| trường                | bắt buộc                    | ý nghĩa                                                                                                                 |
|-----------------------|-----------------------------|-------------------------------------------------------------------------------------------------------------------------|
| `id`                  | có                          | mã duy nhất; giữ nguyên `vi-001` … `vi-030`                                                                             |
| `prompt`              | có (để trống = chưa viết)   | câu hỏi hoặc yêu cầu, viết như người dùng gõ thật                                                                      |
| `scoring`             | có                          | `exact`, `contains`, `choice` hoặc `manual` (xem dưới)                                                                  |
| `answers`             | với `exact`, `contains`, `choice` | mọi đáp án được chấp nhận; ghi đủ các cách viết đúng, ví dụ `["TP.HCM", "Thành phố Hồ Chí Minh", "Sài Gòn"]`      |
| `choices`             | với `choice`                | các lựa chọn; mô hình buộc phải trả lời đúng một trong số đó                                                            |
| `category`            | không                       | nhóm câu hỏi, để báo cáo điểm theo nhóm                                                                                 |
| `system`              | không                       | system prompt riêng cho câu này                                                                                         |
| `max_tokens`          | không                       | số token tối đa mô hình được sinh (mặc định 128)                                                                        |
| `chat`                | không                       | `false` để gửi prompt thô, không bọc chat template                                                                      |
| `author`, `reviewer`  | nên có                      | tên viết tắt của người viết và người duyệt                                                                              |
| `notes`               | không                       | nguồn, lý do chọn đáp án, khác biệt vùng miền, tiêu chí chấm tay                                                        |

Trường lạ (ví dụ gõ nhầm `answer` thay vì `answers`) bị `check` báo lỗi.

### Bốn cách chấm

* `exact`: toàn bộ câu trả lời phải trùng một đáp án. Dùng khi prompt yêu cầu trả lời đúng một từ, một cụm từ hay một câu ("Chỉ trả lời tên tỉnh.").
* `contains`: câu trả lời chứa một đáp án như một cụm từ trọn vẹn. Không khớp nửa từ: `Nộ` không khớp `Nội`, `Hoa` không khớp `Hoá`.
* `choice`: mô hình chạy với `--choice` cho từng lựa chọn nên chỉ có thể trả lời đúng một lựa chọn; đúng nếu đó là đáp án. Câu trả lời bị ép bắt đầu ngay bằng một lựa chọn, và lựa chọn được quyết định dần theo từng token (greedy), không phải bằng cách so xác suất của cả cụm. Vì vậy prompt phải yêu cầu trả lời chỉ bằng nhãn, ví dụ "Chỉ trả lời đúng một nhãn: tích cực, tiêu cực hoặc trung tính." Khi chạy thử câu vd-2 dưới đây với ba mô hình nhỏ mà thiếu câu yêu cầu đó, hai mô hình trả lời tự do là "tiêu cực" nhưng khi bị ép thì lại chọn nhãn khác. Thêm câu yêu cầu vào thì nhãn bị ép trùng với câu trả lời tự do ở cả ba mô hình.
* `manual`: câu trả lời tự do (viết tin nhắn, tóm tắt, giải thích). Người bản ngữ chấm từ 0 đến 1 vào trường `grade` của file kết quả. Ghi tiêu chí chấm trong `notes`.

### So khớp

Trước khi so, câu trả lời và đáp án được chuẩn hoá:

* Unicode NFC, không phân biệt hoa thường;
* hai kiểu đặt dấu thanh đều đúng: `hòa` = `hoà`, `thủy` = `thuỷ`, `khỏe` = `khoẻ`;
* bỏ khoảng trắng thừa và dấu câu ở đầu và cuối.

Dấu thanh và dấu mũ **không** được bỏ qua: "Ha Noi" là sai với đáp án "Hà Nội". Báo cáo có thêm một điểm "bỏ dấu" chỉ để chẩn đoán (mô hình biết đáp án nhưng viết sai chính tả); kết quả là điểm có dấu. Với câu thêm dấu, điểm bỏ dấu không nói lên gì: chỉ cần chép lại câu không dấu trong đề là đã "đúng".

## Hướng dẫn viết câu

* Viết bằng tiếng Việt tự nhiên như khi nói hay nhắn tin, không dịch từ đề tiếng Anh.
* Mỗi câu tự đủ nghĩa, không dựa vào câu khác.
* Câu chấm tự động phải có một đáp án đúng rõ ràng. Liệt kê mọi cách viết đúng trong `answers`. Muốn câu trả lời ngắn thì nói rõ trong prompt.
* Tránh kiến thức thay đổi theo thời gian (giá cả, người đương nhiệm, số liệu "mới nhất"), hoặc ghi rõ mốc thời gian trong prompt. Ví dụ: tên và số tỉnh thành đã thay đổi sau đợt sắp xếp đơn vị hành chính năm 2025, nên câu hỏi về tỉnh cần nói rõ là theo địa giới trước hay sau đợt đó.
* Tự viết câu mới. Không chép từ bộ đề công khai hay từ web: mô hình có thể đã gặp chúng khi huấn luyện.
* Không đưa thông tin cá nhân của người thật (tên, số điện thoại, địa chỉ).
* Có thể dùng từ ngữ và cách xưng hô địa phương (Bắc, Trung, Nam). Ghi biến thể trong `notes`, và thêm vào `answers` nếu cũng đúng.
* Lưu file ở dạng UTF-8, Unicode dựng sẵn. Một số bộ gõ có chế độ "Unicode tổ hợp"; `check` báo lỗi khi gặp chữ ở dạng đó.
* Mỗi câu cần một người bản ngữ thứ hai đọc lại và ghi tên vào `reviewer`.

### Gợi ý phân bổ 30 câu

Chỉ là gợi ý; người viết quyết định.

| nhóm                                                                 | số câu | cách chấm thường dùng |
|----------------------------------------------------------------------|--------|-----------------------|
| kiến thức phổ thông về Việt Nam (địa lý, lịch sử, văn hoá, ẩm thực)  | 6      | `contains`            |
| đọc hiểu một đoạn văn ngắn nằm ngay trong prompt                     | 6      | `contains`, `exact`   |
| phân loại (sắc thái, chủ đề, ý định)                                 | 6      | `choice`              |
| chính tả: thêm dấu cho câu không dấu, sửa lỗi chính tả               | 4      | `exact`               |
| việc thường ngày: viết tin nhắn, tóm tắt, giải thích đơn giản        | 4      | `manual`              |
| từ ngữ địa phương, cách xưng hô                                      | 4      | `contains`, `manual`  |

### Ví dụ định dạng (không thuộc bộ đề)

```json
{"id": "vd-1", "category": "kiến thức", "prompt": "Thủ đô của Việt Nam là thành phố nào? Chỉ trả lời tên thành phố.", "scoring": "exact", "answers": ["Hà Nội"], "author": "AB", "reviewer": "CD", "notes": ""}
{"id": "vd-2", "category": "phân loại", "prompt": "Câu sau mang sắc thái tích cực, tiêu cực hay trung tính? \"Quán phục vụ chậm, chờ cả tiếng chưa có món.\" Chỉ trả lời đúng một nhãn: tích cực, tiêu cực hoặc trung tính.", "scoring": "choice", "choices": ["tích cực", "tiêu cực", "trung tính"], "answers": ["tiêu cực"], "author": "AB", "reviewer": "CD", "notes": ""}
{"id": "vd-3", "category": "chính tả", "prompt": "Viết lại câu sau với đầy đủ dấu, không giải thích: \"hom nay troi mua to qua\"", "scoring": "exact", "answers": ["Hôm nay trời mưa to quá."], "author": "AB", "reviewer": "CD", "notes": ""}
{"id": "vd-4", "category": "việc thường ngày", "prompt": "Viết một tin nhắn ngắn, lịch sự xin phép sếp nghỉ chiều nay để đưa con đi khám bệnh.", "scoring": "manual", "answers": [], "author": "AB", "reviewer": "CD", "notes": "1: lịch sự, đủ lý do và thời gian, tự nhiên; 0.5: đủ ý nhưng gượng; 0: sai yêu cầu hoặc sai ngữ pháp nặng"}
```

## Chạy và chấm

```bash
# Kiểm tra định dạng (CI cũng chạy lệnh này)
python3 eval/score.py check

# Hỏi một mô hình đã biên dịch mọi câu đã viết (greedy, chat template), rồi in điểm
python3 eval/score.py run --binary ./qwen3 --out eval/results/qwen3-0.6b.jsonl
# binary ARM dưới giả lập:  --runner "qemu-aarch64"
# mô hình không có chat template:  --raw

# Điền "grade" (0 đến 1) cho các câu manual trong file kết quả, rồi tính lại điểm
python3 eval/score.py report eval/results/qwen3-0.6b.jsonl
# (dùng bộ đề mà `run` đã ghi trong file kết quả; bộ đề khác: report SEED RESULTS)
```

`run` không ghi đè file kết quả đã có (có thể đang chứa điểm chấm tay) trừ khi có `--force`. File kết quả có điểm chấm tay nên được commit cùng bộ đề. `report` chấm được cả file kết quả do hệ thống khác sinh ra (mỗi dòng `{"id": ..., "output": ...}`), nên có thể so sánh với mô hình chạy bằng công cụ khác trên cùng bộ đề.

Kết quả thuộc về đúng binary đã chạy. Cùng một mô hình chạy trên CPU khác nhau có thể cho output lệch nhau đôi chút, vì thứ tự cộng số thực khác nhau.

Test của script (không cần mô hình):

```bash
python3 -m unittest discover -s eval -p 'test_*.py'
```
