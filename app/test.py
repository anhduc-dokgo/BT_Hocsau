# from celery.utils.log import get_task_logger
# celery_logger = get_task_logger(__name__)
# import os
# import pdf2image
# image_paths="/home/cntt/OCR_CHINHLY/temp_processing/257.pdf"
# from collections import defaultdict
# import cv2
# from detectron2.config import get_cfg
# from detectron2.engine import DefaultPredictor
# from detectron2 import model_zoo
# from detectron2.data import MetadataCatalog
# from dotenv import load_dotenv
# import base64
# import asyncio
# import httpx
# import requests
# import multiprocessing

# load_dotenv()

# VLLM_API_URL = os.getenv("VLLM_API_URL", "http://localhost:8005/v1/chat/completions")
# VLLM_MODEL_NAME = os.getenv(
#     "VLLM_MODEL_NAME",
#     "/home/cntt/.cache/huggingface/hub/models--5CD-AI--Vintern-1B-v3_5/snapshots/115975aca0407d3c54bb0beb8a1da54d31de3f20"
# )


# PROMPT_MAPPING = {
#     "NO": '<image>\nNhận diện TEXT trong ảnh. Chỉ trả ra TEXT nhận diện được, không trả ra gì thêm.',
#     "DATE": '<image>\nNhận diện và trích xuất TEXT trong ảnh. Trả ra TEXT, không trả ra gì thêm. Nếu không có TEXT thì trả về chuỗi rỗng "".',
#     "ORG": '<image>\nNhận diện TEXT trong ảnh. Trả ra TEXT trong ảnh, không trả ra gì thêm. Nếu không có TEXT thì trả về chuỗi rỗng "".',
#     "VV": '<image>\nNhận diện TEXT trong ảnh. Trả ra TEXT, không trả ra gì thêm. Nếu không có TEXT thì trả về chuỗi rỗng "".',
#     "THELOAI": '<image>\nNhận diện TEXT trong ảnh. Trả ra TEXT, không trả ra gì thêm. Nếu không có TEXT thì trả về chuỗi rỗng "".',
#     "DEFAULT": '<image>\nNhận diện TEXT trong ảnh. Chỉ trả ra các trường sau dưới dạng TEXT, không trả ra gì thêm',
#     "SECURITY": '<image>\nChỉ đưa ra câu trả lời Có hoặc Không, không đưa ra giải thích gì thêm. Văn bản có dấu Mật không?',
#     "NUMBERPAGE": '<image>\nTừ thông tin trong ảnh, hãy trả về số viết tay ở góc trên bên trái của ảnh. Chỉ trả về số, không trả lời gì thêm.'
# }

# import unicodedata
# def clean_text(text):
#     BANG_XOA_DAU = str.maketrans(
#         "ÁÀẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬĐÈÉẺẼẸÊẾỀỂỄỆÍÌỈĨỊÓÒỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÚÙỦŨỤƯỨỪỬỮỰÝỲỶỸỴáàảãạăắằẳẵặâấầẩẫậđèéẻẽẹêếềểễệíìỉĩịóòỏõọôốồổỗộơớờởỡợúùủũụưứừửữựýỳỷỹỵ",
#         "A"*17 + "D" + "E"*11 + "I"*5 + "O"*17 + "U"*11 + "Y"*5 + "a"*17 + "d" + "e"*11 + "i"*5 + "o"*17 + "u"*11 + "y"*5
#     )
#     if not unicodedata.is_normalized("NFC", text):
#         text = unicodedata.normalize("NFC", text)
#     return text.translate(BANG_XOA_DAU)


# # --- Global Cache for the Predictor ---
# # We initialize it to None. It will be created on the first use inside a worker process.
# _predictor = None

# # --- Configuration is defined globally, which is fine ---
# thing_classes = ["BLANK","CHUCVU", "DATE", "NO", "ORG", "PHULUC", "RECEIVE", "SENDTO", "SIGNER", "TEXT", "THELOAI", "VV"]

# def get_detectron_predictor():
#     """
#     Initializes and returns a singleton Detectron2 predictor instance.
#     This function ensures the model is loaded only once per worker process.
#     """
#     global _predictor
#     # This is the key: check if the predictor has been initialized in this process.
#     if _predictor is None:
#         print("--- Initializing Detectron2 predictor for this worker process... ---")
        
#         cfg = get_cfg()
#         cfg.merge_from_file(model_zoo.get_config_file("COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml"))
        
#         weights_path = os.getenv("DETECTRON_WEIGHTS")
#         if not weights_path or not os.path.exists(weights_path):
#             raise FileNotFoundError(f"Detectron weights not found at path: {weights_path}")
            
#         cfg.MODEL.WEIGHTS = weights_path
#         cfg.MODEL.ROI_HEADS.NUM_CLASSES = len(thing_classes)
#         cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.75
#         cfg.MODEL.DEVICE = "cuda"  # Let Detectron2 handle the device mapping

#         # Create the predictor object and cache it in the global variable
#         _predictor = DefaultPredictor(cfg)
        
#         # This setup only needs to be done once alongside the predictor
#         MetadataCatalog.get("custom_metadata").set(thing_classes=thing_classes)
#         print("--- Detectron2 predictor initialized. ---")

#     return _predictor

# def detectron_process(image_path: str) -> list:
#     """
#     Processes an image using the lazily-initialized Detectron2 predictor.
#     """
#     img = cv2.imread(image_path)
#     if img is None:
#         print(f"[Skipped] Cannot read image: {image_path}")
#         return []

#     # Get the predictor. This will initialize it on the first call in this process.
#     predictor = get_detectron_predictor()

#     outputs = predictor(img)
    
#     instances = outputs["instances"]
#     result = []
#     for box, label, confidence_score in zip(instances.pred_boxes.tensor.cpu().numpy(), instances.pred_classes.cpu().numpy(), instances.scores.cpu().numpy()):
#         x1, y1, x2, y2 = box
#         # Use the globally registered metadata
#         class_name = MetadataCatalog.get("custom_metadata").thing_classes[label]
#         result.append([int(x1), int(y1), int(x2), int(y2), class_name, float(confidence_score)])
        
#     return result



# def convertPDFImage(pdf_file_path: str, output_folder: str) -> list[str]:
#     if not os.path.exists(output_folder):
#         os.makedirs(output_folder)
#     try:
#         thread_count = multiprocessing.cpu_count()
#         print(f"Số logical CPU cores: {thread_count}")
#         images = pdf2image.convert_from_path(pdf_file_path,dpi=150, thread_count=thread_count)
#         image_paths = []
#         for i, image in enumerate(images):
#             image_path = os.path.join(output_folder, f"page_{i+1}.jpg")
#             image.save(image_path, "JPEG", quality=50, optimize=True)
#             image_paths.append(image_path)
#         return image_paths
#     except Exception as e:
#         raise

# def encode_image_to_base64(image_path: str) -> str:
#     """
#     Encode an image file to base64 string.
    
#     Args:
#         image_path (str): Path to the image file
        
#     Returns:
#         str: Base64 encoded string of the image
        
#     Raises:
#         IOError: If the image file cannot be read
#     """
#     try:
#         with open(image_path, "rb") as image_file:
#             return base64.b64encode(image_file.read()).decode("utf-8")
#     except IOError as e:
#         # logger.error(f"Error reading image file {image_path}: {e}")
#         raise

# async def call_vllm_async(client: httpx.AsyncClient, prompt: str, image_path: str) -> str:
#     """
#     Asynchronous call to vLLM server for concurrent requests.
    
#     Args:
#         client (httpx.AsyncClient): HTTPX async client instance
#         prompt (str): Text prompt for the vLLM model
#         image_path (str): Path to the image file
        
#     Returns:
#         str: Stripped content from the vLLM response or empty string on failure
#     """
#     headers = {"Content-Type": "application/json"}
#     base64_image = encode_image_to_base64(image_path)
#     content = [
#         {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}},
#         {"type": "text", "text": prompt}
#     ]
    
#     data = {
#         "model": VLLM_MODEL_NAME,
#         "messages": [{"role": "user", "content": content}],
#         "max_tokens": 1500,
#         "temperature": 0.0
#     }
    
#     try:
#         response = await client.post(VLLM_API_URL, headers=headers, json=data, timeout=60.0)
#         response.raise_for_status()
#         response_json = response.json()
#         return response_json["choices"][0]["message"]["content"].strip()
#     except (httpx.RequestError, KeyError, IndexError) as e:
#         # logger.error(f"Async VLLM call failed for {image_path}: {e}")
#         return ""



# def _run_detection_and_ocr(image_paths, logger):
#     """A helper function to run the common detection and OCR logic."""
#     raw_result = []
#     temp_folder_base = os.path.dirname(os.path.dirname(image_paths[0]))
#     order = int(1)
#     for i, img_path in enumerate(image_paths[1:]):
#         image = cv2.imread(img_path)
#         detected_objects = detectron_process(img_path)
#         label_list = []
#         label_info= []
#         for box_info in detected_objects:
#             x1, y1, x2, y2, label, _ = box_info
#             label_list.append(label)
#             if label not in ["BLANK", "TEXT", "RECEIVE", "CHUCVU","SENDTO","SIGNER"]:
#                 label_info.append((label, x1, y1, x2, y2))
#             else:
#                 continue
#         if "BLANK" in label_list:
#             if raw_result!= []:
#                 # print(raw_result[-1])
#                 raw_result[-1]["doc_type"] = "copy"
#             continue
#         else:
#             raw_result.append({"order": order, "doc_type": "main/root", "image_path": img_path, "label_info": label_info})          
#             order = order + 1
#     for doc in raw_result:
#         image = cv2.imread(doc["image_path"])
#         crop_paths = []
#         img_h, img_w = image.shape[:2]
#         first_page_crop_img = image[0:img_h // 2, 0:img_w // 2]
#         number_page_img =image[0:img_h // 10, (img_w // 2) :img_w]
#         crop_path_security = os.path.join(temp_folder_base, f"doc_{doc['order']}_first_page_crop_half.jpg")
#         crop_path_number = os.path.join(temp_folder_base, f"doc_{doc['order']}_numberpage.jpg")
#         cv2.imwrite(crop_path_security, first_page_crop_img)
#         cv2.imwrite(crop_path_number, number_page_img)
#         crop_paths.append({"label": "SECURITY", "crop_path": crop_path_security})
#         crop_paths.append({"label": "NUMBERPAGE", "crop_path": crop_path_number})
#         for label in doc['label_info']:
#             label_name, x1 , y1 , x2 , y2 = label
#             crop_img = image[y1:y2, x1:x2]
#             cv2.imwrite(os.path.join(temp_folder_base, f"doc_{doc['order']}_crop_{label_name}_{x1}.jpg"), crop_img)
#             crop_paths.append({"label":label_name,"crop_path":os.path.join(temp_folder_base, f"doc_{doc['order']}_crop_{label_name}_{x1}.jpg")})
#         async def run_async_ocr():
#             async with httpx.AsyncClient() as client:
#                 tasks = [call_vllm_async(client, PROMPT_MAPPING.get(c["label"], "DEFAULT"), c["crop_path"]) for c in crop_paths]
#                 return await asyncio.gather(*tasks)
#         ocr_texts = asyncio.run(run_async_ocr())
#         final_ocr = defaultdict(list)
#         # final_ocr = defaultdict()
#         for crop, text in zip(crop_paths, ocr_texts):
#             if text:
#                 label = crop["label"]
#                 if label == "NO": 
#                     text = text.replace("=", "-")
#                 elif label == "ORG":
#                     text_clean = clean_text(text)
#                     if text == os.getenv('ORG_NAME_1') or text.lower()==os.getenv('ORG_NAME_2'):
#                         continue
#                     elif text.startswith(os.getenv('ORG_NAME_1')) or text.lower().startswith(os.getenv('ORG_NAME_2')) or text_clean.lower().startswith(os.getenv('ORG_NAME_3')):
#                         text = text[17:]
#                         text = text.replace("\n"," ").upper() + " " + os.getenv('ORG_NAME_1')
#                     else:
#                         text = text.replace("\n"," ")[1:].upper() if text.startswith(" ") else text.replace("\n"," ").upper()
#                 final_ocr[label].append(text) 
#         final_ocr = dict(final_ocr)
#         for label in final_ocr:
#             doc[label] = " ".join(final_ocr[label]).strip()
#         del doc["label_info"]
#         del doc["image_path"]
#     return raw_result

# image_paths = convertPDFImage(image_paths, "/home/cntt/OCR_CHINHLY/temp_processing/pages")

# print(_run_detection_and_ocr(image_paths, celery_logger))


# from PyPDF2 import PdfReader
# def get_pdf_metadata(pdf_path: str) -> dict:
#     """
#     Extract metadata from a PDF file.
#     """
#     try:
#         reader = PdfReader(pdf_path)
#         metadata = reader.metadata
#         # logger.info(f"Extracted metadata from {pdf_path}: {metadata}")
#         return metadata
#     except Exception as e:
#         # logger.error(f"Error extracting metadata from PDF {pdf_path}: {e}")
#         return {}

from utils import get_pdf_metadata

pdf_path = "/home/cntt/OCR_CELERY/temp_processing/001-02-0003-001.pdf"

metadata = get_pdf_metadata(pdf_path)
print(metadata["/Author"])