
import os
import requests
import json
import base64
import datetime



image_path = "/home/cntt/OCR_CELERY/test_image.png"
def encode_image_to_base64(image_path):
    with open(image_path, "rb") as img_file:
        return base64.b64encode(img_file.read()).decode("utf-8")

def main():
    # image_path = input("Nhập đường dẫn ảnh để test mô hình Vision LLM: ").strip()
    if not os.path.isfile(image_path):
        print(f"❌ Không tìm thấy file: {image_path}")
        return

    image_b64 = encode_image_to_base64(image_path)

    # Prompt mẫu cho Vision LLM, có thể chỉnh lại theo yêu cầu mô hình
    # Prompt mới yêu cầu reasoning
    prompt = (
        "Hệ thống OCR đã trích xuất được các thông tin từ hình ảnh trên như sau: "
        '{"Cơ quan ban hành":"Ban chỉ đạo bầy cử D khóa XV và đại biểu HĐND các cấp nhiệm kì 2021-2016 Tô Giúp Việc", "Số văn bản":"40/TB-TGV", "Ngày tháng năm":"04/03/2021", "Thể loại":"", "Trích yếu văn bản": "","Người ký văn bản":"","Độ Mật":"Thường"}. '
        "Hãy kiểm định lại các thông tin trên, TRẢ VỀ thông tin đã được kiểm chứng hoặc sửa đổi dưới dạng JSON."
    )

    payload = {
        "model": "qwen3-vl:8b-thinking",
        "temperature": 0,
        "enable_thinking": False,
        "messages": [
            {
                "role": "system",
                "content": """Bạn là một trợ lý AI chuyên kiểm định thông tin OCR từ ảnh văn bản. Hãy tuân thủ nguyên tắc không bịa đặt thông tin nếu hình ảnh không có thông tin. 
                Một số thông tin cần bạn nắm được như sau:
                - Cơ quan ban hành: Tên cơ quan, tổ chức phát hành văn bản (thường nằm ở góc trên, bên trái của văn bản).
                - Số văn bản: Mã số định danh văn bản do cơ quan ban hành quy định.
                - Ngày tháng năm: Ngày phát hành văn bản (phía dưới Quốc hiệu, tiêu ngữ), định dạng ngày/tháng/năm.
                - Thể loại: Loại văn bản như thông báo, quyết định, công văn, báo cáo, v.v.
                - Trích yếu văn bản: thường đi ngay sau thể loại. Nếu thể loại là 'Công văn', trích yếu sẽ nằm trong phần 'Về việc...' hoặc 'V/v ...'.
                - Người ký văn bản: Họ và Tên người ký văn bản.
                - Độ Mật: Mức độ bảo mật của văn bản như Mật, Tối Mật, Tuyệt Mật (nếu có dấu mật ở dưới Số văn bản), nếu không có thì là Thường.
                QUAN TRỌNG:
                Chỉ trả lời kết quả cuối cùng.
                Suy luận 1 bước (không dài dòng, không WAIT).
                """
            },
            {
                "role": "user",
                "content": prompt,
                "images": [image_b64]
            }
        ],
        "stream": False,
        "options": {
            "num_ctx": 3000,
            "num_predict": 3000,
            "temperature": 0.0,
            "enable_thinking": False
        }
    }

    url = "http://172.16.30.68:11434/api/chat"
    headers = {"Content-Type": "application/json"}

    try:
        start_time = datetime.datetime.now()
        response = requests.post(
            url,
            headers=headers,
            data=json.dumps(payload),
            timeout=600
        )

        if response.status_code == 200:
            data = response.json()

            print("\n=== Full Response ===\n")
            print(data)
            print("=== Kết quả ===\n")
            try:
                result = json.loads(data.get("message").get("content").strip().split("**Reasoning**:")[0].strip())
                reasoning = json.loads(data.get("message").get("content").strip().split("**Reasoning**:")[1].strip())
                for key, value in result.items():
                    print(f"{key}: {value}")
                print("\n=== Reasoning ===\n")
                print(reasoning)
            except Exception as e:
                import re
                match = re.search(r'\{.*?\}', data.get("message").get("content").strip(), re.DOTALL)
                if match:
                    json_text = match.group(0)
                    print("\n=== JSON ===\n")
                    print(json_text)
                    with open("vision_llm_output.txt", "w", encoding="utf-8") as f:
                        f.write(json_text)

                else:
                    print("\nKhông tìm thấy cặp { } hợp lệ trong reasoning!")
                    with open("vision_llm_output.txt", "w", encoding="utf-8") as f:
                        f.write(data.get("message").get("content").strip())
        else:
            print("❌ Error:", response.status_code, response.text)

    except requests.exceptions.Timeout:
        print("⏰ Request timeout sau 5 phút")
    except requests.exceptions.RequestException as e:
        print("⚠️ Lỗi:", e)
    end_time = datetime.datetime.now()
    duration = end_time - start_time    
    print(f"\n⏱️ Thời gian xử lý: {duration}")

if __name__ == "__main__":
    main()






