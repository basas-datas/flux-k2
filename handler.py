import os
import json
import uuid
import time
import base64
import logging
import urllib.request
import urllib.parse
import binascii
import websocket
import runpod


# 로깅 설정
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

server_address = os.getenv("SERVER_ADDRESS", "127.0.0.1")
client_id = str(uuid.uuid4())


# CUDA 검사 및 설정
def check_cuda_availability():
    """CUDA 사용 가능 여부를 확인하고 환경 변수를 설정합니다."""
    try:
        import torch

        if torch.cuda.is_available():
            logger.info("✅ CUDA is available and working")
            os.environ["CUDA_VISIBLE_DEVICES"] = "0"
            return True
        else:
            logger.error("❌ CUDA is not available")
            raise RuntimeError("CUDA is required but not available")
    except Exception as e:
        logger.error(f"❌ CUDA check failed: {e}")
        raise RuntimeError(f"CUDA initialization failed: {e}")


# CUDA 검사 실행
try:
    cuda_available = check_cuda_availability()
    if not cuda_available:
        raise RuntimeError("CUDA is not available")
except Exception as e:
    logger.error(f"Fatal error: {e}")
    logger.error("Exiting due to CUDA requirements not met")
    raise


def save_data_if_base64(data_input, temp_dir, output_filename):
    """
    입력 데이터가 Base64 문자열인지 확인하고, 맞다면 파일로 저장 후 경로를 반환합니다.
    만약 일반 경로 문자열이라면 그대로 반환합니다.
    """
    if not isinstance(data_input, str):
        return data_input

    try:
        # validate=True 로 base64가 아니면 예외 발생 (엄격)
        decoded_data = base64.b64decode(data_input, validate=True)

        os.makedirs(temp_dir, exist_ok=True)

        file_path = os.path.abspath(os.path.join(temp_dir, output_filename))
        with open(file_path, "wb") as f:
            f.write(decoded_data)

        logger.info(f"✅ Base64 입력을 '{file_path}' 파일로 저장했습니다.")
        return file_path

    except (binascii.Error, ValueError):
        logger.info(f"➡️ '{data_input}'은(는) 파일 경로로 처리합니다.")
        return data_input


def queue_prompt(prompt):
    url = f"http://{server_address}:8188/prompt"
    logger.info(f"Queueing prompt to: {url}")
    payload = {"prompt": prompt, "client_id": client_id}
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data)
    return json.loads(urllib.request.urlopen(req).read())


def get_image(filename, subfolder, folder_type):
    url = f"http://{server_address}:8188/view"
    logger.info(f"Getting image from: {url}")
    data = {"filename": filename, "subfolder": subfolder, "type": folder_type}
    url_values = urllib.parse.urlencode(data)
    with urllib.request.urlopen(f"{url}?{url_values}") as response:
        return response.read()


def get_history(prompt_id):
    url = f"http://{server_address}:8188/history/{prompt_id}"
    logger.info(f"Getting history from: {url}")
    with urllib.request.urlopen(url) as response:
        return json.loads(response.read())


def get_images(ws, prompt):
    prompt_id = queue_prompt(prompt)["prompt_id"]
    output_images = {}

    while True:
        out = ws.recv()
        if isinstance(out, str):
            message = json.loads(out)
            if message.get("type") == "executing":
                data = message.get("data", {})
                if data.get("node") is None and data.get("prompt_id") == prompt_id:
                    break
        else:
            continue

    history = get_history(prompt_id)[prompt_id]
    for node_id, node_output in history.get("outputs", {}).items():
        images_output = []
        if "images" in node_output:
            for image in node_output["images"]:
                image_data = get_image(image["filename"], image["subfolder"], image["type"])
                if isinstance(image_data, bytes):
                    image_data = base64.b64encode(image_data).decode("utf-8")
                images_output.append(image_data)
        output_images[node_id] = images_output

    return output_images


def parse_workflow_from_client(workflow_input, task_id):
    """
    Клиент может прислать workflow:
    1) dict (уже JSON)
    2) JSON-строку
    3) base64(JSON)
    4) путь к файлу внутри контейнера (НЕ рекомендуется, но поддержим)
    """
    if workflow_input is None:
        raise ValueError("Missing required field: 'workflow'")

    # 1) Уже dict
    if isinstance(workflow_input, dict):
        return workflow_input

    # 2) Строка: попробуем JSON как есть
    if isinstance(workflow_input, str):
        s = workflow_input.strip()

        # a) JSON string
        if (s.startswith("{") and s.endswith("}")) or (s.startswith("[") and s.endswith("]")):
            try:
                wf = json.loads(s)
                if not isinstance(wf, dict):
                    raise ValueError("workflow JSON must be an object (dict)")
                return wf
            except json.JSONDecodeError:
                pass  # пойдём дальше

        # b) base64(JSON) -> сохраним временно и прочитаем
        try:
            decoded = base64.b64decode(s, validate=True)
            os.makedirs(task_id, exist_ok=True)
            wf_path = os.path.abspath(os.path.join(task_id, "workflow.json"))
            with open(wf_path, "wb") as f:
                f.write(decoded)
            with open(wf_path, "r", encoding="utf-8") as f:
                wf = json.load(f)
            if not isinstance(wf, dict):
                raise ValueError("workflow JSON must be an object (dict)")
            return wf
        except (binascii.Error, ValueError, json.JSONDecodeError):
            # c) treat as file path
            if os.path.exists(s) and os.path.isfile(s):
                with open(s, "r", encoding="utf-8") as f:
                    wf = json.load(f)
                if not isinstance(wf, dict):
                    raise ValueError("workflow JSON must be an object (dict)")
                return wf

    raise ValueError("Invalid 'workflow' format. Send dict, JSON string, base64(JSON), or valid file path.")


def handler(job):
    job_input = job.get("input", {})
    logger.info(f"Received job input: {job_input}")
    task_id = f"task_{uuid.uuid4()}"

    # --- REQUIRED INPUTS ---
    # workflow: dict | json string | base64(json)
    workflow_input = job_input.get("workflow")
    prompt_text = job_input.get("prompt")
    image_input = job_input.get("image_path")

    if prompt_text is None:
        return {"error": "Missing required field: 'prompt'"}
    if image_input is None:
        return {"error": "Missing required field: 'image_path'"}

    # --- OPTIONAL INPUTS WITH DEFAULTS ---
    seed = job_input.get("seed", 0)
    guidance = job_input.get("guidance", 3.5)
    width = job_input.get("width", 1024)
    height = job_input.get("height", 1024)

    # 1) Parse workflow from client (instead of hardcoded file)
    try:
        prompt = parse_workflow_from_client(workflow_input, task_id)
    except Exception as e:
        return {"error": f"Workflow parse error: {e}"}

    # 2) Ensure image path exists (support base64 image)
    if image_input == "/example_image.png":
        image_path = "/example_image.png"
    else:
        image_path = save_data_if_base64(image_input, task_id, "input_image.jpg")

    # 3) Inject parameters into workflow (your original node ids)
    try:
        prompt["41"]["inputs"]["image"] = image_path
        prompt["6"]["inputs"]["text"] = prompt_text
        prompt["25"]["inputs"]["noise_seed"] = seed
        prompt["26"]["inputs"]["guidance"] = guidance
        prompt["27"]["inputs"]["width"] = width
        prompt["27"]["inputs"]["height"] = height
        prompt["30"]["inputs"]["width"] = width
        prompt["30"]["inputs"]["height"] = height
    except Exception as e:
        return {"error": f"Workflow injection error (check node ids 41/6/25/26/27/30): {e}"}

    ws_url = f"ws://{server_address}:8188/ws?clientId={client_id}"
    logger.info(f"Connecting to WebSocket: {ws_url}")

    # HTTP connection check
    http_url = f"http://{server_address}:8188/"
    logger.info(f"Checking HTTP connection to: {http_url}")

    max_http_attempts = 180
    for http_attempt in range(max_http_attempts):
        try:
            urllib.request.urlopen(http_url, timeout=5)
            logger.info(f"HTTP 연결 성공 (시도 {http_attempt + 1})")
            break
        except Exception as e:
            logger.warning(f"HTTP 연결 실패 (시도 {http_attempt + 1}/{max_http_attempts}): {e}")
            if http_attempt == max_http_attempts - 1:
                return {"error": "ComfyUI 서버에 연결할 수 없습니다. 서버가 실행 중인지 확인하세요."}
            time.sleep(1)

    # WebSocket connect with retry
    ws = websocket.WebSocket()
    max_attempts = int(180 / 5)  # 3 minutes
    for attempt in range(max_attempts):
        try:
            ws.connect(ws_url)
            logger.info(f"웹소켓 연결 성공 (시도 {attempt + 1})")
            break
        except Exception as e:
            logger.warning(f"웹소켓 연결 실패 (시도 {attempt + 1}/{max_attempts}): {e}")
            if attempt == max_attempts - 1:
                return {"error": "웹소켓 연결 시간 초과 (3분)"}
            time.sleep(5)

    # Execute workflow
    try:
        images = get_images(ws, prompt)
    finally:
        try:
            ws.close()
        except Exception:
            pass

    if not images:
        return {"error": "이미지를 생성할 수 없습니다."}

    # Return first image found
    for node_id in images:
        if images[node_id]:
            return {"image": images[node_id][0]}

    return {"error": "이미지를 찾을 수 없습니다."}


runpod.serverless.start({"handler": handler})
