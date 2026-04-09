from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, HttpUrl, Field
from typing import Dict, Any, Optional
import logging
import datetime
from fastapi.middleware.cors import CORSMiddleware
from celery.result import AsyncResult
from celery import chain
from .celery_app import celery_app
import requests
import os
from PIL import Image
from dotenv import load_dotenv
from fastapi import FastAPI, File, UploadFile
from io import BytesIO
from pdf2image import convert_from_bytes
import base64
from .vision_service import call_vllm_async
import asyncio
import httpx
import json
from .config import rabbitmq_url
from .utils import detect_and_warp

load_dotenv()   

from .vision_service import call_llm_for_profile_name, call_llm_for_id_info, call_llm_for_hoso_info
# Import the new task names
from .tasks import (
    routing_and_preparation_task,
    dispatch_and_process_task,
    send_webhook_task,
    ocr_process_task,
    save_results_to_db_task,
    verify_queue_task,
    resend_webhook_task
)

from .models import (
    OCRRequest, SubmitResponse,
    StatusResponse, ImageProcessingRequest,
    ResponseImageProcessingRequest, ProfileRequest,
    ProfileResponse, IdRequest, IdResponse, HosoViettayResponse,
    QueueStatusResponse, QueueControlResponse, WorkerInfo,
    # Worker Management Models
    WorkerStartRequest, WorkerStopRequest, WorkerRestartRequest, WorkerStatusRequest,
    WorkerStartResponse, WorkerStopResponse, WorkerRestartResponse,
    WorkerStatusResponse, WorkerPresetsResponse, WorkerPreset
)

# Import worker manager
from .worker_manager import (
    start_workers, stop_workers, restart_workers,
    get_worker_status, get_presets,
    pause_queue, resume_queue, get_pause_status,
    force_pause_queue
)


logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)




# env_var = requests.get("http://172.16.30.66:8989/config/ocr-service")
# env_var.raise_for_status()
# env_var = env_var.json() 
# for key, value in env_var.items():
#     os.environ[key] = str(value)
# logger.info(f"OCR Service Env: {os.getenv('VISION_MODEL')}")
# logger.info(f"OCR Service Env: {os.getenv('CELERY_BROKER_URL')}")
# logger.info(f"OCR Service Env: {os.getenv('CELERY_RESULT_BACKEND')}")

app = FastAPI(
    title="Dynamic OCR Webhook Service (Celery)",
    description="Asynchronous OCR processing API with dynamic workflow routing",
    version="3.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/api/create_profile_name", response_model=ProfileResponse,status_code=200)
async def create_profile_name(request: ProfileRequest):
    """
    Receive a list of file subject and return the name of the profile
    """
    logger.info(f"Received profile creation request for customer_id: {request.customer_id}, config_template_id: {request.config_template_id} at {datetime.datetime.now().isoformat()}")
    profile_name = call_llm_for_profile_name(request.info)
    logger.info(f"profile name is {profile_name}")
    return ProfileResponse(
        customer_id=request.customer_id,
        config_template_id=request.config_template_id,
        profile_name=profile_name)

@app.post("/api/id_card_extraction", response_model=IdResponse,status_code=200)
async def id_info_extract(request: IdRequest):
    """
    Receive 2 images of front and back of ID card and return the extracted information
    """
    id_info = call_llm_for_id_info(front_id_base64=request.front_id_base64,back_id_base64=request.back_id_base64)
    logger.info(f"ID info is {id_info}")
    return IdResponse(
        name=id_info['name'],
        date_of_birth=id_info['date_of_birth'],
        number=id_info['number'],
        place_of_origin=id_info['place_of_origin'],
        place_of_residence=id_info['place_of_residence'],
        date_of_expiry=id_info['date_of_expiry'],
        sex=id_info["sex"],
        nationality=id_info['nationality'],
        date_month_year=id_info['date_month_year'],
        issue_place=id_info['issue_place'])

@app.post("/api/hoso_viettay", status_code=200)
async def hoso_info_extract(upload_file: UploadFile = File(...)):
    """
    Receive pdf/image of handwritten profile and return the extracted information
    """
    if upload_file.content_type != "application/pdf":
        raise HTTPException(status_code=400, detail="File must be a PDF")
    pdf_bytes = await upload_file.read()
    try:
        # Convert chỉ trang đầu
        images = convert_from_bytes(pdf_bytes, first_page=1, last_page=1)
        first_image = images[0]

        first_image = detect_and_warp(first_image)
        a4_width_px = int(210 / 25.4 * 100)
        a4_height_px = int(297 / 25.4 * 100)
        resized_image = first_image.resize((a4_width_px, a4_height_px), Image.LANCZOS)
        resized_image.save("./resized_image.jpg")
        crops=[ resized_image.crop((245, 120, 602, 194)),
                resized_image.crop((27, 438, 774, 831)),
                resized_image.crop((34, 867, 348, 1121)),
                resized_image.crop((422, 855, 788, 1111))]

        for i, img in enumerate(crops, start=1):
            img.save(f"./temp_processing/temp_image/crop{i}.jpg")
        image_list_paths = [
            f"./temp_processing/temp_image/crop{i}.jpg"
            for i in range(1, 5)
        ]
        async def run_async_ocr():
            async with httpx.AsyncClient() as client:
                tasks = [call_vllm_async(client, ["Trích xuất thông tin về Khóa hoặc Nhiệm kì trong ảnh","Trích xuất tất cả Text trong ảnh và trả ra dạng text","""Trích xuất thông tin các trường sau và trả về dưới dạng JSON: {"Số trang":"Số trang",\n"Hồ sơ (đvbq)":"Hồ sơ (đvbq)",\n"Mục lục số":"Mục lục số"}""","Trích xuất thông tin về thời hạn bảo quản, chỉ trả ra thời hạn bảo quản, không trả ra gì thêm"][index], path) for index,path in enumerate(image_list_paths)]
                return await asyncio.gather(*tasks)
        # ocr_texts = asyncio.run(run_async_ocr())
        ocr_texts = await run_async_ocr()
        logger.info(f"Kết quả sau khi gọi VLLM : {ocr_texts}")
        print(ocr_texts)       
        return HosoViettayResponse(
                nhiem_ky =  ocr_texts[0],        
                tieu_de_ho_so = ocr_texts[1].replace("\n"," ").strip(),
                tong_so_trang =  json.loads(ocr_texts[2].replace("```json", "").replace("```", "").strip())["Số trang"],
                thoi_han_bao_quan =  ocr_texts[3].replace("Thời hạn bảo quản:","").strip(),
                muc_luc_so = json.loads(ocr_texts[2].replace("```json", "").replace("```", "").strip())["Mục lục số"],
                don_vi_bao_quan = json.loads(ocr_texts[2].replace("```json", "").replace("```", "").strip())["Hồ sơ (đvbq)"])
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error converting PDF: {e}")
 

@app.post("/api/submit-ocr", response_model=SubmitResponse, status_code=202)
async def submit_ocr_request(request: OCRRequest):
    """
    Submits an OCR processing job. This starts a 3-stage pipeline
    with dynamic workflow routing in the second stage.
    """
    logger.info(f"Received OCR request for S3 path: {request.s3_path}, Template ID: {request.config_template_id}")
    
    # --- The new, simplified chain definition ---
    workflow = chain(
        # Task 1: Lightweight, I/O-bound, with routing logic
        routing_and_preparation_task.s(
            s3_path=request.s3_path,
            customer_id=request.customer_id,
            config_template_id=request.config_template_id,
            access_key=request.access_key,
            secret_key=request.secret_key,
            endpoint=request.endpoint,
            callback_url=str(request.callback_url),
            document_id=request.document_id
        ).set(queue='prepare_queue'),

        # Task 2: Heavy GPU task (dispatcher calls the correct flow)
        dispatch_and_process_task.s().set(queue='process_queue'),

        # Task 3: Lightweight, network-bound (callback_url now in context)
        send_webhook_task.s().set(queue='webhook_queue'),

        # Task 4: Save results to database (callback_url now in context)
        save_results_to_db_task.s().set(queue='db_queue'),

        # Task 5: Verify queue - uses qwen3-vl:8b-thinking for verification
        verify_queue_task.s().set(queue='verify_queue'),

        # Task 6: Resend webhook for verification (sends verified results)
        resend_webhook_task.s().set(queue='webhook_queue')
    )
    
    task_chain = workflow.apply_async()
    
    return SubmitResponse(
        error_code=202,
        error_message="Đã nhận yêu cầu xử lý OCR. Kết quả sẽ được gửi đến callback URL khi hoàn thành.",
        request_id=task_chain.id 
    )


@app.post("/api/crop-ocr")
async def crop_ocr_request(image: ImageProcessingRequest):
    """
    OCR cropped image
    """
    logger.info(f"Received Cropped OCR request with image: ")
    try:
        result = ocr_process_task(image_base64=image.image)   
    except Exception as e:
        result=""
    return {"result": result.strip()}

# ... (get_request_status and health_check remain the same) ...
@app.get("/api/request-status/{request_id}", response_model=StatusResponse)
async def get_request_status(request_id: str):
    """
    Checks the status of a submitted OCR job.
    """
    task_result = AsyncResult(request_id, app=celery_app)
    
    result_info = task_result.info
    if isinstance(task_result.info, Exception):
        result_info = str(task_result.info)

    return StatusResponse(
        request_id=request_id,
        status=task_result.state,
        result=result_info
    )

@app.get("/health")
async def health_check():
    return {"status": "healthy", "timestamp": datetime.datetime.now().isoformat()}


# ==============================================================================
# Queue Management APIs
# ==============================================================================

@app.get("/api/queue/process-queue/status", response_model=QueueStatusResponse)
async def get_process_queue_status():
    """
    API 1: Get status of process_queue including active workers and pending tasks.

    Returns:
    - queue_name: Name of the queue
    - total_workers: Total number of workers handling this queue
    - active_workers: Number of workers currently processing tasks
    - total_active_tasks: Number of tasks currently being executed
    - total_reserved_tasks: Number of tasks waiting in worker's queue
    - messages_in_queue: Number of messages in RabbitMQ queue
    - workers_detail: List of workers with their task counts
    - status: Overall queue status (idle/busy/paused)
    """
    try:
        from celery import current_app
        inspect = current_app.control.inspect()

        # Get active and reserved tasks
        active_tasks = inspect.active() or {}
        reserved_tasks = inspect.reserved() or {}

        # Collect information about workers handling process_queue
        workers_detail = []
        total_active = 0
        total_reserved = 0
        active_worker_count = 0

        # Get all workers
        all_workers = set(list(active_tasks.keys()) + list(reserved_tasks.keys()))

        for worker in all_workers:
            # Check if this worker handles process_queue
            if 'process_queue' not in worker:
                continue

            active_count = 0
            reserved_count = 0

            # Count active tasks
            if worker in active_tasks:
                for task in active_tasks[worker]:
                    if 'process_queue' in task.get('delivery_info', {}).get('routing_key', ''):
                        active_count += 1

            # Count reserved tasks
            if worker in reserved_tasks:
                for task in reserved_tasks[worker]:
                    if 'process_queue' in task.get('delivery_info', {}).get('routing_key', ''):
                        reserved_count += 1

            total_active += active_count
            total_reserved += reserved_count

            if active_count > 0:
                active_worker_count += 1

            workers_detail.append(WorkerInfo(
                worker_name=worker,
                active_tasks=active_count,
                reserved_tasks=reserved_count
            ))

        # Try to get RabbitMQ queue length (optional, may fail if management API not enabled)
        messages_in_queue = 0
        try:
            from requests.auth import HTTPBasicAuth
            response = requests.get(rabbitmq_url, auth=HTTPBasicAuth("guest", "guest"), timeout=2)
            if response.status_code == 200:
                queue_info = response.json()
                messages_in_queue = queue_info.get("messages_ready", 0)
        except Exception as e:
            logger.warning(f"Could not get RabbitMQ queue length: {e}")

        # Determine status
        if total_active > 0 or total_reserved > 0 or messages_in_queue > 0:
            status = "busy"
        else:
            status = "idle"

        return QueueStatusResponse(
            queue_name="process_queue",
            total_workers=len(workers_detail),
            active_workers=active_worker_count,
            total_active_tasks=total_active,
            total_reserved_tasks=total_reserved,
            messages_in_queue=messages_in_queue,
            workers_detail=workers_detail,
            status=status
        )

    except Exception as e:
        logger.error(f"Error getting process_queue status: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error getting queue status: {str(e)}")


@app.get("/api/queue/verify-queue/status", response_model=QueueStatusResponse)
async def get_verify_queue_status():
    """
    API 2: Get status of verify_queue including active workers and pending tasks.

    Returns same structure as process_queue status endpoint.
    """
    try:
        from celery import current_app
        inspect = current_app.control.inspect()

        # Get active and reserved tasks
        active_tasks = inspect.active() or {}
        reserved_tasks = inspect.reserved() or {}

        # Collect information about workers handling verify_queue
        workers_detail = []
        total_active = 0
        total_reserved = 0
        active_worker_count = 0

        # Get all workers
        all_workers = set(list(active_tasks.keys()) + list(reserved_tasks.keys()))

        for worker in all_workers:
            # Check if this worker handles verify_queue
            if 'verify_queue' not in worker:
                continue

            active_count = 0
            reserved_count = 0

            # Count active tasks
            if worker in active_tasks:
                for task in active_tasks[worker]:
                    if 'verify_queue' in task.get('delivery_info', {}).get('routing_key', ''):
                        active_count += 1

            # Count reserved tasks
            if worker in reserved_tasks:
                for task in reserved_tasks[worker]:
                    if 'verify_queue' in task.get('delivery_info', {}).get('routing_key', ''):
                        reserved_count += 1

            total_active += active_count
            total_reserved += reserved_count

            if active_count > 0:
                active_worker_count += 1

            workers_detail.append(WorkerInfo(
                worker_name=worker,
                active_tasks=active_count,
                reserved_tasks=reserved_count
            ))

        # Try to get RabbitMQ queue length
        messages_in_queue = 0
        try:
            from requests.auth import HTTPBasicAuth
            response = requests.get(rabbitmq_url, auth=HTTPBasicAuth("guest", "guest"), timeout=2)
            if response.status_code == 200:
                queue_info = response.json()
                messages_in_queue = queue_info.get("messages_ready", 0)
        except Exception as e:
            logger.warning(f"Could not get RabbitMQ queue length: {e}")

        # Determine status
        if total_active > 0 or total_reserved > 0:
        # or messages_in_queue > 0:
            status = "busy"
        else:
            status = "idle"

        return QueueStatusResponse(
            queue_name="verify_queue",
            total_workers=len(workers_detail),
            active_workers=active_worker_count,
            total_active_tasks=total_active,
            total_reserved_tasks=total_reserved,
            messages_in_queue=messages_in_queue,
            workers_detail=workers_detail,
            status=status
        )

    except Exception as e:
        logger.error(f"Error getting verify_queue status: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error getting queue status: {str(e)}")


@app.post("/api/queue/verify-queue/pause", response_model=QueueControlResponse)
async def pause_verify_queue(force: bool = False):
    """
    Pause verify_queue via Flower cancel-consumer API.
    - force=false (default): Workers stop consuming nhưng chạy hết task đã prefetch.
    - force=true: Revoke reserved tasks (trả về RabbitMQ) + terminate active tasks (dừng ngay).
    """
    try:
        if force:
            logger.info("FORCE pausing verify_queue: revoke reserved + terminate active...")
            result = force_pause_queue("verify_queue", terminate_active=True)
            status = "success" if result["status"] == "force_paused" else "error"
            msg = result["message"]
        else:
            logger.info("Pausing verify_queue via Flower...")
            result = pause_queue("verify_queue")
            status = "success" if result["status"] in ("paused", "already_paused") else "error"
            msg = result["message"]

        return QueueControlResponse(
            queue_name="verify_queue",
            action="paused",
            status=status,
            message=msg
        )
    except Exception as e:
        logger.error(f"Error pausing verify_queue: {e}", exc_info=True)
        return QueueControlResponse(
            queue_name="verify_queue",
            action="paused",
            status="error",
            message=f"Error: {str(e)}"
        )


@app.post("/api/queue/verify-queue/resume", response_model=QueueControlResponse)
async def resume_verify_queue():
    """Resume verify_queue via Flower add-consumer API."""
    try:
        logger.info("Resuming verify_queue via Flower...")
        result = resume_queue("verify_queue")

        status = "success" if result["status"] in ("resumed", "already_running") else "error"

        return QueueControlResponse(
            queue_name="verify_queue",
            action="resumed",
            status=status,
            message=result["message"]
        )
    except Exception as e:
        logger.error(f"Error resuming verify_queue: {e}", exc_info=True)
        return QueueControlResponse(
            queue_name="verify_queue",
            action="resumed",
            status="error",
            message=f"Error: {str(e)}"
        )


@app.get("/api/queue/verify-queue/pause-status")
async def get_verify_queue_pause_status():
    """Check verify_queue pause status via Flower. Returns consumers, queue length, pause state."""
    try:
        result = get_pause_status("verify_queue")
        return result
    except Exception as e:
        logger.error(f"Error getting pause status: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")


# ==============================================================================
# Worker Management APIs
# ==============================================================================

@app.post("/api/workers/start", response_model=WorkerStartResponse)
async def api_start_workers(request: WorkerStartRequest):
    """Start Celery workers for a queue."""
    try:
        logger.info(f"Starting {request.num_workers} worker(s) for {request.queue_name} (concurrency={request.concurrency})")
        result = start_workers(
            queue_name=request.queue_name,
            num_workers=request.num_workers,
            concurrency=request.concurrency
        )
        return WorkerStartResponse(**result)
    except Exception as e:
        logger.error(f"Error starting workers: {e}", exc_info=True)
        return WorkerStartResponse(
            status="error",
            message=f"Failed to start workers: {str(e)}",
            pids=[]
        )


@app.post("/api/workers/stop", response_model=WorkerStopResponse)
async def api_stop_workers(request: WorkerStopRequest):
    """Stop all workers for a queue via Flower shutdown API."""
    try:
        logger.info(f"Stopping all workers for {request.queue_name}")
        result = stop_workers(queue_name=request.queue_name)
        return WorkerStopResponse(**result)
    except Exception as e:
        logger.error(f"Error stopping workers: {e}", exc_info=True)
        return WorkerStopResponse(
            status="error",
            message=f"Failed to stop workers: {str(e)}",
            stopped=[]
        )


@app.post("/api/workers/restart", response_model=WorkerRestartResponse)
async def api_restart_workers(request: WorkerRestartRequest):
    """Restart workers: shutdown via Flower then start new ones."""
    try:
        logger.info(f"Restarting workers for {request.queue_name}")
        result = restart_workers(
            queue_name=request.queue_name,
            num_workers=request.num_workers,
            concurrency=request.concurrency
        )
        return WorkerRestartResponse(**result)
    except Exception as e:
        logger.error(f"Error restarting workers: {e}", exc_info=True)
        return WorkerRestartResponse(
            status="error",
            message=f"Failed to restart workers: {str(e)}",
            stop_result={},
            start_result={}
        )


@app.get("/api/workers/status", response_model=WorkerStatusResponse)
async def api_worker_status(queue_name: str = None):
    """Get worker status from Flower API (real-time, reliable)."""
    try:
        logger.info(f"Getting worker status (filter: {queue_name})")
        result = get_worker_status(queue_name=queue_name)
        return WorkerStatusResponse(**result)
    except Exception as e:
        logger.error(f"Error getting worker status: {e}", exc_info=True)
        return WorkerStatusResponse(
            total_workers=0,
            workers=[],
            filter=queue_name
        )


@app.get("/api/workers/presets", response_model=WorkerPresetsResponse)
async def api_worker_presets():
    """Get available worker configuration presets."""
    try:
        presets_dict = get_presets()
        # Convert to Pydantic models
        presets = {
            name: WorkerPreset(**config)
            for name, config in presets_dict.items()
        }
        return WorkerPresetsResponse(presets=presets)
    except Exception as e:
        logger.error(f"Error getting presets: {e}", exc_info=True)
        return WorkerPresetsResponse(presets={})


@app.post("/api/workers/start-preset")
async def api_start_preset(request: WorkerStopRequest):
    """Start workers using preset configuration."""
    try:
        presets = get_presets()

        if request.queue_name not in presets:
            raise HTTPException(
                status_code=400,
                detail=f"No preset found for queue '{request.queue_name}'. Available: {list(presets.keys())}"
            )

        preset = presets[request.queue_name]
        logger.info(f"Starting workers for {request.queue_name} with preset: {preset}")

        result = start_workers(
            queue_name=request.queue_name,
            num_workers=preset["num_workers"],
            concurrency=preset["concurrency"]
        )

        return WorkerStartResponse(**result)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error starting preset workers: {e}", exc_info=True)
        return WorkerStartResponse(
            status="error",
            message=f"Failed to start workers: {str(e)}",
            pids=[]
        )
