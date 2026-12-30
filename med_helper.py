import base64
import subprocess
import cv2
from llama_cpp import Llama
from llama_cpp.llama_chat_format import Gemma4ChatHandler

# ---------- 설정 ----------
MIC_DEVICE = "plughw:1,0"
AUDIO_FILE = "src/audio/input.wav"
WHISPER_PATH = "whisper.cpp/build-cpu/bin/whisper-cli"
WHISPER_MODEL = "whisper.cpp/models/ggml-base.bin"
RECORD_SECONDS = 5

PIPER_PYTHON = ".piper_venv/bin/python"
PIPER_MODEL = "src/models/Piper/ko_KR-kss-medium.onnx"
OUTPUT_FILE = "src/audio/response.wav"

MODEL_PATH = "src/models/Gemma4/google_gemma-4-E2B-it-Q4_K_M.gguf"
MMPROJ_PATH = "src/models/Gemma4/mmproj-google_gemma-4-E2B-it-f16.gguf"
IMAGE_PATH = "src/images/med_bag.jpg"

PROMPT = """이 사진은 약 봉투입니다.
봉투에 적힌 약을 하나씩 차례대로 어르신께 말하듯 알려주세요.
아래 형식으로만 답하세요.

첫 번째 약은 (약 이름)입니다. (언제) (몇 알) 드세요.
두 번째 약은 (약 이름)입니다. (언제) (몇 알) 드세요.

별표, 기호, 번호 목록은 쓰지 마세요.
보이지 않는 내용은 추측하지 말고 '확인이 어렵습니다'라고 말하세요."""


# ---------- STT ----------
def speech_to_text():
    print("말씀을 시작해 주세요.")
    subprocess.run(
        ["pasuspender", "--", "arecord",
         "-D", MIC_DEVICE, "-f", "S16_LE", "-r", "16000", "-c", "1",
         "-d", str(RECORD_SECONDS), AUDIO_FILE],
        check=True,
    )
    result = subprocess.run(
        [WHISPER_PATH, "-m", WHISPER_MODEL, "-f", AUDIO_FILE,
         "-l", "ko", "--no-timestamps"],
        text=True, capture_output=True, check=True,
    )
    return result.stdout.strip()


# ---------- TTS ----------
def text_to_speech(text):
    for ch in ["*", "#", "-"]:
        text = text.replace(ch, "")
    subprocess.run(
        [PIPER_PYTHON, "-m", "piper", "-m", PIPER_MODEL,
         "-f", OUTPUT_FILE, "--", text],
        check=True,
    )
    subprocess.run(["aplay", OUTPUT_FILE], check=True)


# ---------- Vision-LLM ----------
chat_handler = Gemma4ChatHandler(clip_model_path=MMPROJ_PATH)
llm = Llama(
    model_path=MODEL_PATH,
    chat_handler=chat_handler,
    n_gpu_layers=-1,
    n_ctx=2048,
    n_batch=256,
    n_ubatch=256,
    verbose=False,
)

def ask_vision(image_path, prompt):
    with open(image_path, "rb") as f:
        img = base64.b64encode(f.read()).decode()
    response = llm.create_chat_completion(
        messages=[{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img}"}},
                {"type": "text", "text": prompt},
            ],
        }],
        max_tokens=200,
    )
    return response["choices"][0]["message"]["content"]


# ---------- 카메라 ----------
pipeline = (
    "nvarguscamerasrc sensor-id=0 ! "
    "video/x-raw(memory:NVMM), width=1280, height=720, framerate=30/1 ! "
    "nvvidconv ! video/x-raw, format=BGRx ! "
    "videoconvert ! video/x-raw, format=BGR ! "
    "appsink drop=true max-buffers=1 sync=false"
)
cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)

text_to_speech("약 봉투를 카메라에 비추고 스페이스바를 눌러 주세요.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    cv2.imshow("Medicine Helper (SPACE: read, Q: quit)", frame)
    key = cv2.waitKey(1) & 0xFF

    if key == ord(' '):
        small = cv2.resize(frame, (640, 360))
        cv2.imwrite(IMAGE_PATH, frame)
        text_to_speech("읽고 있어요. 잠시만 기다려 주세요.")

        answer = ask_vision(IMAGE_PATH, PROMPT)
        answer += " 정확한 복용법은 꼭 약사님께 확인하세요."
        print(answer)
        text_to_speech(answer)

    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
