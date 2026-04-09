import base64
import logging
import os
import json
from typing import Optional
from concurrent.futures import ThreadPoolExecutor
import datetime
import httpx
import requests
# from langchain_openai import ChatOpenAI
from langchain.schema import HumanMessage
from PIL import Image
import io
import re
from .utils import convertPDFImage
from pdf2image import convert_from_bytes
from fastapi import FastAPI, UploadFile, HTTPException


# Configure logger
logger = logging.getLogger(__name__)

# Environment variables with default values
VLLM_API_URL = os.getenv("VLLM_API_URL", "http://localhost:8005/v1/chat/completions")
VLLM_MODEL_NAME = os.getenv(
    "LLM_MODEL",
    "/home/cntt/.cache/huggingface/hub/models--5CD-AI--Vintern-1B-v3_5/snapshots/4b1419d857c09c5b38e1c06ef9ebf64ddd221a79"
)


def resize_image(image_path: str, ratio: int) -> bytes:
    """
    Resize image to half of its original size and return bytes of the resized image.

    Args:
        image_path (str): Path to the image file

    Returns:
        bytes: Resized image in bytes (JPEG format)
        
    Raises:
        IOError: If the image file cannot be opened or saved
    """
    try:
        with Image.open(image_path) as img:
            # Lấy kích thước gốc
            width, height = img.size
            new_size = (width // ratio, height // ratio)

            # Resize
            resized_img = img.resize(new_size, Image.LANCZOS)

            # Chuyển về bytes buffer
            buffer = io.BytesIO()
            resized_img.save(buffer, format="JPEG")
            return buffer.getvalue()
    except IOError as e:
        logger.error(f"Error resizing image {image_path}: {e}")
        raise



def encode_image_to_base64_resize(image_path: str, resize_ratio) -> str:
    """
    Resize an image to half size, then encode it to a Base64 string.

    Args:
        image_path (str): Path to the image file
        
    Returns:
        str: Base64 encoded string of the resized image
        
    Raises:
        IOError: If the image file cannot be read or resized
    """
    try:
        # Resize trước khi encode
        image_bytes = resize_image(image_path, ratio = resize_ratio)
        return base64.b64encode(image_bytes).decode("utf-8")
    except IOError as e:
        logger.error(f"Error processing image {image_path}: {e}")
        raise

def encode_image_to_base64(image_path: str) -> str:
    """
    Resize an image to half size, then encode it to a Base64 string.

    Args:
        image_path (str): Path to the image file
        
    Returns:
        str: Base64 encoded string of the resized image
        
    Raises:
        IOError: If the image file cannot be read or resized
    """
    try:
        # Resize trước khi encode
        image_bytes = resize_image(image_path, ratio=1)
        return base64.b64encode(image_bytes).decode("utf-8")
    except IOError as e:
        logger.error(f"Error processing image {image_path}: {e}")
        raise

def call_vllm(prompt: str, image_path: Optional[str] = None) -> str:
    """
    Synchronous call to vLLM server for single, final calls.
    
    Args:
        prompt (str): Text prompt for the vLLM model
        image_path (Optional[str]): Path to an optional image file
        
    Returns:
        str: Stripped content from the vLLM response
    """
    headers = {"Content-Type": "application/json"}
    content = [{"type": "text", "text": prompt}]
    
    if image_path:
        base64_image = encode_image_to_base64(image_path)
        content.insert(
            0,
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}}
        )
    
    data = {
        "model": VLLM_MODEL_NAME,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": 1300,
        "temperature": 0.0
    }
    
    response = requests.post(VLLM_API_URL, headers=headers, json=data, timeout=3000)
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"].strip()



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
        "max_tokens": 1300,
        "temperature": 0.0
    }
    
    response = requests.post(VLLM_API_URL, headers=headers, json=data, timeout=5000)
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"].strip()


async def call_vllm_async(client: httpx.AsyncClient, prompt: str, image_path: str) -> str:
    """
    Asynchronous call to vLLM server for concurrent requests.
    
    Args:
        client (httpx.AsyncClient): HTTPX async client instance
        prompt (str): Text prompt for the vLLM model
        image_path (str): Path to the image file
        
    Returns:
        str: Stripped content from the vLLM response or empty string on failure
    """
    headers = {"Content-Type": "application/json"}
    base64_image = encode_image_to_base64(image_path)
    content = [
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}},
        {"type": "text", "text": prompt}
    ]
    
    data = {
        "model": VLLM_MODEL_NAME,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": 1000,
        "temperature": 0.0
    }
    
    try:
        response = await client.post(VLLM_API_URL, headers=headers, json=data, timeout=3000.0)
        response.raise_for_status()
        response_json = response.json()
        return response_json["choices"][0]["message"]["content"].strip()
    except (httpx.RequestError, KeyError, IndexError) as e:
        logger.error(f"Async VLLM call failed for {image_path}: {e}")
        return ""

def call_llm_for_profile_name(info: str) -> str:
    """
    Call LLM to get profile name.
    
    Args:
        info (str): all information about files in profile
        
    Returns:
        str: Profile name generated by the LLM
    """
    organization_name= os.getenv("ORG_NAME_1")
    organization_name_2= os.getenv("ORG_NAME_4")
    prompt = f"""
    Thông tin:
    <info>
    {info}         
    </info>
    Yêu cầu:
    Hãy sử dụng thông tin đã cho ở trên đây đặt tên cho bộ hồ sơ chứa các văn bản đó trong khoảng 50 từ (Không cần giải thích, không cần đưa ra lý do, chỉ trả về tên hồ sơ).. Ví dụ như sau:
    Thông tin ví dụ:
    <thông tin ví dụ>
    Ngày tháng\tTên loại và trích yếu\tTác giả
    02/11/2020\t"THÔNG BÁO
    Về việc thay đổi Lịch tiếp công dân của Bí thư Tỉnh ủy tháng 11 năm 2020"\t VĂN PHÒNG {organization_name_2}\n
    21/12/2020\t"THÔNG BÁO
    Về việc thay đổi Lịch tiếp dân của Bí thư Tỉnh ủy Tháng 12 năm 2020"\t VĂN PHÒNG {organization_name_2}\n
    14/01/2021\t"THÔNG BÁO
    Về việc thay đổi Lịch tiếp dân của Bí thư Tỉnh ủy tháng 01 năm 2021"\t VĂN PHÒNG {organization_name_2}\n
    17/06/2021\t"THÔNG BÁO
    Về việc thay đổi Lịch tiếp dân của Bí thư Tỉnh ủy tháng 6 năm 2021"\t VĂN PHÒNG {organization_name_2}\n
    22/07/2021\t"THÔNG BÁO
    Về việc thay đổi Lịch tiếp công dân của Bí thư Tỉnh ủy thasngg 7 năm 2021"\t VĂN PHÒNG {organization_name_2}\n
    19/10/2021\t"THÔNG BÁO
    Về việc thay đổi Lịch tiếp dân của Bí thư Tỉnh ủy tháng 10 năm 2021"\t VĂN PHÒNG {organization_name_2}\n
    14/05/2022\t"THÔNG BÁO
    Về việc thay đổi Lịch tiếp dân của Bí thư Tỉnh ủy tháng 5 năm 2022"\t VĂN PHÒNG {organization_name_2}\n
    14/10/2022\t"THÔNG BÁO
    Về việc thay đổi Lịch tiếp dân của Bí thư Tỉnh ủy tháng 10 năm 2022"\t VĂN PHÒNG {organization_name_2}\n
    22/05/2023\t"THÔNG BÁO
    Về việc thay đổi Lịch tiếp dân của Bí thư Tỉnh ủy tháng 5 năm 2023"\t VĂN PHÒNG {organization_name_2}\n
    22/09/2023\t"THÔNG BÁO
    Về việc thay đổi Lịch tiếp dân của Bí thư Tỉnh ủy tháng 9 năm 2023"\t VĂN PHÒNG {organization_name_2}\n
    23/11/2023\t"THÔNG BÁO
    Về việc thay đổi Lịch tiếp dân của Bí thư Tỉnh ủy tháng 11 năm 2023"\t VĂN PHÒNG {organization_name_2}\n
    22/03/2024\t"THÔNG BÁO
    Về việc thay đổi Lịch tiếp dân của đồng chí Bí thư Tỉnh ủy tháng 3 năm 2024"\t VĂN PHÒNG {organization_name_2}\n\n
    16/04/2024\t"THÔNG BÁO
    Về việc thay đổi Lịch tiếp dân của đồng chí Bí thư Tỉnh ủy tháng 4 năm 2024"\t VĂN PHÒNG {organization_name_2}\n\n
    23/05/2024\t"THÔNG BÁO
    Về việc thay đổi Lịch tiếp dân của đồng chí Bí thư Tỉnh ủy tháng 5 năm 2024"\t VĂN PHÒNG {organization_name_2}\n\n
    07/06/2024\t"THÔNG BÁO
    Về lịch tiếp dân của đồng chí Bí thư Tỉnh ủy tháng 5 năm 2024"\t VĂN PHÒNG {organization_name_2}\n\n
    21/06/2024\t"THÔNG BÁO
    Về việc thay đổi Lịch tiếp công dân của đồng chí Bí thư Tỉnh ủy tháng 6 năm 2024"\t VĂN PHÒNG {organization_name_2}\n\n
    24/07/2024\t"THÔNG BÁO
    Về việc thay đổi Lịch tiếp công dân của đồng chí Bí thư Tỉnh ủy tháng 7 năm 2024"\t VĂN PHÒNG {organization_name_2}\n\n
    30/07/2024\t"THÔNG BÁO
    Lịch tiếp dân của đồng chí Bí thư Tỉnh ủy tháng 6 năm 202"\t VĂN PHÒNG {organization_name_2}\n\n
    23/10/2024\t"THÔNG BÁO
    Về việc thay đổi Lịch tiếp dân của đồng chí Bí thư Tỉnh ủy tháng 10 năm 2024"\t VĂN PHÒNG {organization_name_2}\n\n
    </thông tin ví dụ>
    Kết quả sinh tên của ví dụ:
    Thông báo của Văn phòng {organization_name_2} về lịch và thay đổi lịch tiếp dân của Bí thư Tỉnh uỷ. Tháng 11/2020 - 2024
    """
    # Lưu ý quan trọng:
    # Bạn có thể tham khảo các tên hồ sơ sau để có cách đặt tên hồ sơ phù hợp:
    # 1. Hồ sơ đợt kiểm tra việc lãnh đạo chỉ đjao thực hiện nhiệm vụ chính trị của chi bộ và thực hiện chức trách, nhiệm vụ được giao của đảng viên ĐU VPTU {organization_name_2} đối với các chi bộ: CNTT, Lưu trữ, Tài chính Đảng năm 2016\n
    # 2. Hồ sơ đợt kiểm tra việc lãnh đạo chỉ đjao thực hiện nhiệm vụ chính trị của chi bộ và thực hiện chức trách, nhiệm vụ được giao của đảng viên ĐU VPTU {organization_name_2} đối với các chi bộ: Phòng xây dựng Đảng và phòng Tài chính Đảng năm 2017\n
    # 3. Hồ sơ các cuộc kiểm tra, giám sát của UBKT Đảng ủy và Đảng ủy VPTU {organization_name_2} đối với các chi bộ trực thuộc T7-T12/2017\n
    # 4. Hồ sơ đợt giám sát việc thực hiện chỉ thị số 05 ngày 15/6/2016 của bộ chính trị về "Đẩy mạnh học tập và làm theo tư tưởng đạo đức, phong cách HCM" của ĐU VPTU {organization_name_2} đối với 2 chi bộ: Phòng tổng hợp và phòng Tài chính quản trị năm 2019\n
    # 5. Hồ sơ kiểm tra việc triển khiaa thực hiện các chỉ thị, nghị quyết của cấp ủy cấp trên và của ĐU đối với 4 chi bộ: Hành chính cơ yếu, CNTT, Tài chính Đảng, KTXH của UBKT ĐU VPTU {organization_name_2} năm 2015\n
    # 6. Hồ sơ giám sát và thi hành kỷ luật trong ĐU chi bộ phòng Hành chính cơ yếu và phòng quản trị của UBKT ĐUVPTU {organization_name_2} năm 2016\n




    url = "http://172.16.30.69:11434/api/generate"


    payload = {
        "model": "qwen3:8b",
        "prompt": prompt,
        "stream": False,
        "options": {
            "disable_thinking": True
        }
    }
    headers = {"Content-Type": "application/json"}

    try:
        response = requests.post(
            url,
            headers=headers,
            data=json.dumps(payload),
            timeout=300  # 5 phút
        )

        if response.status_code == 200:
            data = response.json()
            clean = re.sub(r"<think\b[^>]*>.*?</think>", "", data.get("response", data), flags=re.DOTALL)
            clean = re.sub(r"\n\s*\n+", "\n\n", clean).strip()
            return clean
        else:
            logger.error(f"Error: {response.status_code}, {response.text}")
            return ""
    except requests.exceptions.Timeout:
        return ""
    except requests.exceptions.RequestException as e:
        return ""
def call_llm_for_id_info(front_id_base64: str, back_id_base64: str) -> dict:
    """
    Call vLLM for front and back ID images concurrently and merge JSON results.
    """
    headers = {"Content-Type": "application/json"}

    prompt_front = (
        "Trích xuất các thông tin sau từ mặt trước của thẻ ID và trả về dưới dạng JSON:\n\n"
        "{\n"
        "\"name\": \"Họ và tên\",\n"
        "\"date_of_birth\": \"Ngày sinh\",\n"
        "\"number\": \"Số ID\",\n"
        "\"place_of_origin\": \"Nơi sinh\",\n"
        "\"place_of_residence\": \"Nơi thường trú\",\n"
        "\"sex\": \"Giới tính\",\n"
        "\"nationality\": \"Quốc tịch\",\n"
        "\"date_of_expiry\": \"Ngày hết hạn\"\n"
        "}"
    )
    prompt_back = (
        "Trích xuất các thông tin sau từ mặt sau của thẻ ID và trả về dưới dạng JSON:\n\n"
        "{\n"
        "\"date_month_year\": \"Ngày tháng năm theo định dạng dd/mm/yyyy\",\n"
        "\"issue_place\": \"Nơi cấp\"\n"
        "}\n"
    )

    def build_payload(prompt: str, image_b64: str) -> dict:
        content = [{"type": "text", "text": prompt}]
        if image_b64:
            content.insert(0, {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}})
        return {
            "model": VLLM_MODEL_NAME,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": 1500,
            "temperature": 0.0,
        }

    def do_request(payload: dict) -> str:
        resp = requests.post(VLLM_API_URL, headers=headers, json=payload, timeout=3000.0)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()

    def parse_json(text: str) -> dict:
        if not isinstance(text, str):
            return {}
        cleaned = text.strip().replace("```json", "").replace("```", "").strip()
        try:
            return json.loads(cleaned)
        except Exception:
            logger.warning("Failed to parse JSON from LLM response")
            return {}

    payload_front = build_payload(prompt_front, front_id_base64)
    payload_back = build_payload(prompt_back, back_id_base64)

    with ThreadPoolExecutor(max_workers=2) as ex:
        fut_front = ex.submit(do_request, payload_front)
        fut_back = ex.submit(do_request, payload_back)
        front_text, back_text = "", ""
        try:
            front_text = fut_front.result()
        except Exception as e:
            logger.error(f"Front ID LLM error: {e}")
        try:
            back_text = fut_back.result()
        except Exception as e:
            logger.error(f"Back ID LLM error: {e}")

    front_data = parse_json(front_text)
    back_data = parse_json(back_text)

    result = dict(front_data) if isinstance(front_data, dict) else {}
    for k in ("date_month_year", "issue_place"):
        v = back_data.get(k)
        if v:
            result[k] = v

    if "number" in result:
        try:
            result["number"] = str(result["number"]).strip().replace(" ", "")
        except Exception:
            pass

    return result
    # try:
    #     response = await client.post(VLLM_API_URL, headers=headers, json=data_front, timeout=3000.0)
    #     response.raise_for_status()
    #     response_json = response.json()
    #     logger.info(f"LLM response for front ID: {response_json}")
    #     return response_json["choices"][0]["message"]["content"].strip()
    # except (httpx.RequestError, KeyError, IndexError) as e:
    #     logger.error(f"Error: {e}")
    #     return {}


def call_llm_for_hoso_info(image_base64) -> dict:
    """
    Call vLLM for images concurrently and merge JSON results.
    """
    headers = {"Content-Type": "application/json"}
    prompt = (
        "Trích xuất các thông tin từ bảng tương ứng các hàng(toàn bộ thông tin không tóm tắt hoặc bỏ sót) và trả về các trường thông tin dưới dạng JSON:\n\n"
        "{\n"
        "\"nhiem_ky\": \"Từ năm nào đến năm nào\",\n"
        "\"tieu_de_ho_so\": \"Tiêu đề hồ sơ (bao gồm cả năm nếu có)\",\n"
        "\"tong_so_trang\": \"Tổng số trang\",\n"
        "\"thoi_han_bao_quan\": \"Thời hạn bảo quản\",\n"
        "\"muc_luc_so\": \"Mục lục số\",\n"
        "\"don_vi_bao_quan\": \"Đơn vị bảo quản\",\n"
        "}"
    )

    def build_payload(prompt: str, image_b64: str) -> dict:
        content = [{"type": "text", "text": prompt}]
        if image_b64:
            content.insert(0, {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}})
        return {
            "model": VLLM_MODEL_NAME,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": 1500,
            "temperature": 0.0,
        }
    def do_request(payload: dict) -> str:
        resp = requests.post(VLLM_API_URL, headers=headers, json=payload, timeout=3000.0)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()

    def parse_json(text: str) -> dict:
        if not isinstance(text, str):
            return {}
        cleaned = text.strip().replace("```json", "").replace("```", "").strip()
        try:
            return json.loads(cleaned)
        except Exception:
            logger.warning("Failed to parse JSON from LLM response")
            return {}
    payload = build_payload(prompt, image_base64)
    with ThreadPoolExecutor(max_workers=2) as ex:
        fut_front = ex.submit(do_request, payload)
        text =""
        logger.info(f"text result LLM hoso : {text}")
        try:
            text = fut_front.result()
        except Exception as e:
            logger.error(f"LLM error: {e}")
    data = parse_json(text)
    result = dict(data) if isinstance(data, dict) else {}

    return result