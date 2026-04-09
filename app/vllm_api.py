from fastapi import FastAPI
import logging
import requests
from typing import Optional
from dotenv import load_dotenv
import os
from pydantic import BaseModel, Field
import re
import cv2
import numpy as np
import json
import base64
load_dotenv()
VLLM_MODEL_NAME=os.environ.get("VLLM_MODEL_NAME", "/home/cntt/.cache/huggingface/hub/models--5CD-AI--Vintern-1B-v3_5/snapshots/4b1419d857c09c5b38e1c06ef9ebf64ddd221a79")
VLLM_API_URL = os.environ.get("VLLM_API_URL", "http://localhost:8005/v1/chat/completions")
logger = logging.getLogger(__name__)


class ImageProcessingRequest(BaseModel):
    image: str = Field(..., description="Base64 encoded image data")
    label: str = Field(..., description="Label for OCR processing")


PROMPT_MAPPING_CHINHLY = {
    "NO": '<image>\nNhận diện TEXT trong ảnh. Chỉ trả ra TEXT nhận diện được, không trả ra gì thêm.',
    "DATE": '<image>\nNhận diện và trích xuất TEXT trong ảnh. Trả ra TEXT, không trả ra gì thêm. Nếu không có TEXT thì trả về chuỗi rỗng "".',
    "ORG": '<image>\nNhận diện TEXT trong ảnh. Trả ra TEXT trong ảnh (Giữ định dạng Caps Lock)',
    "VV": '<image>\nNhận diện toàn bộ TEXT trong ảnh. Trả ra TEXT nhận diện được, không trả ra gì thêm',
    "THELOAI": '<image>\nNhận diện TEXT trong ảnh. Trả ra TEXT, không trả ra gì thêm. Nếu không có TEXT thì trả về chuỗi rỗng "".',
    "SIGNER": '<image>\nNhận diện TEXT trong ảnh. Trích xuất và Trả ra họ và tên người ký văn bản, không trả ra gì thêm.',
    "DEFAULT": '<image>\nNhận diện TEXT trong ảnh. Chỉ trả ra TEXT không trả ra gì thêm',
    "SECURITY": '<image>\nVăn bản có dấu "Mật" không? Chỉ đưa ra câu trả lời "Có" hoặc "Không", không đưa ra giải thích gì thêm.',
    "NUMBERPAGE": '<image>\nExtract handwriting number on image. ONLY RETURN THE NUMBER, NOTHING ELSE. If there is no handwriting number or blank, return empty string "".',
    "MAIN/COPY": '<image>\nFrom this image of signature, determine if it is a main signature or a copy signature (IF RED STAMP in picture, It is MAIN,.IF Black STAMP, It is COPY). ONLY RETURN "MAIN" or "COPY", NOTHING ELSE. If it is not possible to determine, return empty string "".',
    "GET_ALL_FIELD": '''<image>\n Trích xuất thông tin trong ảnh và chỉ trả về các trường thông tin sau đây dưới dạng JSON:
                                {
                                    "NO": "Số văn bản (không có thì trả về chuỗi rỗng)",
                                    "DATE": "Ngày tháng ban hành văn bản (theo định dạng DD/MM/YYYY)",
                                    "THELOAI": "Thể loại văn bản hành chính",
                                    "VV": "Trích yếu hoặc tóm tắt nội dung văn bản",
                                    "ORG": "Cơ quan ban hành văn bản",
                                    "MAIN/COPY": "Văn bản là Bản chính hay bản sao",
                                    "NUMBERPAGE": "Trang số"
                                }
                                '''
}

app = FastAPI(
    title="OCR using vLLM Service",
    description="Asynchronous OCR",
    version="3.0.0")

def call_vllm_base64(prompt: str, image_base64: Optional[str] = None) -> str:
    """
    Synchronous call to vLLM server for single, final calls.
    
    Args:
        prompt (str): Text prompt for the vLLM model
        image_base64 (Optional[str]): base64 image
        
    Returns:
        str: Stripped content from the vLLM response
    """
    headers = {"Content-Type": "application/json"}
    content = [{"type": "text", "text": prompt}]
    
    if image_base64:        
        content.insert(
            0,
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"}}
        )
    
    data = {
        "model": VLLM_MODEL_NAME,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": 1400,
        "temperature": 0.0
    }
    
    response = requests.post(VLLM_API_URL, headers=headers, json=data, timeout=5000)
    response.raise_for_status()
    print(response.json()["choices"][0]["message"]["content"].strip())
    return response.json()["choices"][0]["message"]["content"].strip()


def _ocr_cropped_image_processing(image_base64, label) -> str:
    """
    A helper function to process cropped images for OCR.
    """
    prompt= PROMPT_MAPPING_CHINHLY.get(label, "DEFAULT")
    print(f"Using prompt: {prompt} for label: {label}")
    try:
        result = call_vllm_base64(prompt, image_base64)
        print(result)
    except Exception as e:
        result = ""
    return result

def reverse_after_first_newline(s):
    first, sep, rest = s.partition('\n')
    if sep == '':   # không có \n
        return s
    return rest + '\n' + first

def extract_so_van_ban(text):
    # regex:
    # ^\s*S[ốỐoO]\s*:?\s*  -> khớp các dạng "Số", "SỐ", "So", "Số :", ...
    # (.+)$ -> giữ lại phần còn lại
    m = re.match(r"^\s*S[ốỐoO]\s*:?\s*(.+)$", text, flags=re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return text.strip()


def ocr_digit_fix(x: str):
    """Chuyển ký tự sai OCR → số."""
    if not x or x.strip() == "":
        return ""
    
    mapping = {
        'o': '0', 'O': '0', 'Q': '0',
        'l': '1', 'I': '1', '|': '1',
        'Z': '2',
        'S': '5', 
        'B': '8',
        'g': '9',
        'M': '11',   # OCR nhầm "11" thành chữ M
        'H': '4',    # OCR nhầm 4 → H
    }

    result = ""

    for ch in x:
        if ch.isdigit():
            result += ch
        elif ch in mapping:
            result += mapping[ch]
        else:
            # bỏ ký tự rác
            continue

    return result


def extract_date_format(text):
    raw = text.strip()

    # ===== 1) Regex bắt dạng có đầy đủ 3 phần tử NGÀY - THÁNG - NĂM =====
    pattern = r"ngày\s*([\w]{0,3})\s*tháng\s*([\w]{0,3})\s*năm\s*(\d{4})"
    m = re.search(pattern, raw, flags=re.IGNORECASE)

    if m:
        d_raw, m_raw, y = m.groups()

        # Sửa OCR từng nhóm
        d = ocr_digit_fix(d_raw)
        mth = ocr_digit_fix(m_raw)

        # Kiểm tra hợp lệ
        if d.isdigit() and mth.isdigit():
            day = max(1, min(31, int(d)))
            month = max(1, min(12, int(mth)))
            year = int(y)

            return f"{day:02d}/{month:02d}/{year:04d}"

    # ===== 2) Fallback dạng dd/mm/yyyy hoặc dd-mm-yyyy =====
    pattern2 = r"(\d{1,2})[/.\-](\d{1,2})[/.\-](\d{4})"
    m2 = re.search(pattern2, raw)
    if m2:
        d, mth, y = m2.groups()
        return f"{int(d):02d}/{int(mth):02d}/{int(y):04d}"

    # ===== 3) Không nhận dạng được → trả lại chuỗi gốc =====
    return raw

def detect_colors_in_image(image_base64):
    """
    Kiểm tra sự hiện diện của các màu xanh da trời, đỏ, và đen trong ảnh
    Args:
        image_base64, ảnh base64
    Returns:
        dict: Dictionary chứa kết quả kiểm tra màu sắc
    """
    img_bytes = base64.b64decode(image_base64)
    img_arr = np.frombuffer(img_bytes, dtype=np.uint8)
    image = cv2.imdecode(img_arr, flags=cv2.IMREAD_COLOR)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lower_blue = np.array([100, 50, 50])
    upper_blue = np.array([130, 255, 255])
    lower_red1 = np.array([0, 50, 50])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([160, 50, 50])
    upper_red2 = np.array([180, 255, 255])
    lower_black = np.array([0, 0, 0])
    upper_black = np.array([180, 255, 30])
    blue_mask = cv2.inRange(hsv, lower_blue, upper_blue)
    red_mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    red_mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    red_mask = red_mask1 + red_mask2
    black_mask = cv2.inRange(hsv, lower_black, upper_black)
    min_pixels = 100
    blue_detected = bool(np.sum(blue_mask) > min_pixels)
    red_detected = bool(np.sum(red_mask) > min_pixels)
    black_detected = bool(np.sum(black_mask) > min_pixels)
    result = {
        "Blue": blue_detected,
        "Red": red_detected,
        "Black": black_detected
    }
    return result

def detect_colors_json(image_base64):
    """
    Wrapper function trả về kết quả dưới dạng JSON string
    """
    result = detect_colors_in_image(image_base64)
    return json.dumps(result)

@app.post("/api/ocr-vision")
async def crop_ocr_request(input: ImageProcessingRequest):
    """
    OCR image
    """
    logger.info(f"Received Cropped OCR request with image: ")
    confidence_type = "bản chính"
    if input.label=="MAIN/COPY":
        color= detect_colors_in_image(input.image)
        logger.info(f"Detected colors in SIGNER crop: {color}")
        if color.get("Red") == False and color.get("Blue") == False:
            confidence_type = "bản sao"
        else:
            confidence_type = "bản chính"
        return {"result": confidence_type.strip(), "label": input.label}
    else:
        try:
            result = _ocr_cropped_image_processing(image_base64=input.image, label=input.label)
            if input.label =="ORG":
                org_res=reverse_after_first_newline(result)
                print(f"Result: {org_res}, Input Label: {input.label}")
                return {"result": org_res.strip().upper(), "label": input.label}
            elif input.label=="NO":
                result=extract_so_van_ban(result)
                return {"result": result.strip(), "label": input.label}
            elif input.label=="DATE":
                result=extract_date_format(result)
                return {"result": result.strip(), "label": input.label}
            elif input.label=="SECURITY":
                res = "Mật" if "Có" in str(result) else ""
                return {"result": res.strip(), "label": input.label}
            else:            
                return {"result": result.strip(), "label": input.label}
        except Exception as e:
            result=""

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8006)