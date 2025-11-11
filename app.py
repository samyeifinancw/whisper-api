from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import os
from faster_whisper import WhisperModel
import ibm_boto3
from botocore.client import Config

app = FastAPI(title="Whisper Speech-to-Text API", version="1.0")

# ===== 初始化模型 =====
model = WhisperModel("small", device="cuda", compute_type="float16")

# ===== 初始化 IBM COS =====
cos = ibm_boto3.client(
    service_name='s3',
    ibm_api_key_id=os.environ.get("COS_APIKEY"),
    ibm_auth_endpoint="https://iam.cloud.ibm.com/identity/token",
    config=Config(signature_version='oauth'),
    endpoint_url="https://s3.direct.us-south.cloud-object-storage.appdomain.cloud"
)

BUCKET = "ntu-donotdelete-pr-zxrvgkbgoglugb"

# ===== 請求模型 =====
class AudioRequest(BaseModel):
    object_key: str

# ===== API 主體 =====
@app.post("/transcribe")
def transcribe_audio(req: AudioRequest):
    file_name = req.object_key
    local_path = f"/tmp/{file_name}"

    try:
        cos.download_file(BUCKET, file_name, local_path)
    except Exception as e:
        raise HTTPException(status_code=404, detail=f"下載失敗：{e}")

    try:
        segments, info = model.transcribe(local_path, beam_size=5, initial_prompt="用繁體中文回答")
        text = "，".join([s.text for s in segments])
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"轉錄失敗：{e}")

    result_path = local_path.replace(".mp3", "_transcription.txt")
    with open(result_path, "w", encoding="utf-8") as f:
        f.write(text)

    upload_key = f"transcripts/{os.path.basename(result_path)}"
    cos.upload_file(result_path, BUCKET, upload_key)

    return {"status": "ok", "result_file": upload_key, "preview": text[:200]}

@app.get("/")
def root():
    return {"message": "Whisper API running", "endpoint": "/transcribe"}
