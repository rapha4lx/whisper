import tempfile
import warnings
import librosa
import soundfile as sf
from transformers import pipeline
import os, json
from pyannote.audio import Pipeline 
from datetime import datetime, timedelta

STATUS_FILE = "status.json"
TRANSCRICOES_DIR = "transcricoes"

diarization_pipeline = Pipeline.from_pretrained(
    "pyannote/speaker-diarization-community-1",
    token=os.getenv("HF_TOKEN"),
    revision="main"
)

asr_model = pipeline(
    "automatic-speech-recognition",
    model='openai/whisper-small',
    # model="openai/whisper-large-v3",
    generate_kwargs={"task": "transcribe", "language": "portuguese"}
)

warnings.filterwarnings("ignore", message="degrees of freedom is <= 0")
warnings.filterwarnings("ignore", module="torch")
warnings.filterwarnings("ignore", message="requested chunk")
warnings.filterwarnings("ignore", message="samples instead of the expected")

def update_status(job_id, status):
    with open(STATUS_FILE, "r+") as f:
        data = json.load(f)
        data[job_id] = status
        f.seek(0)
        json.dump(data, f)
        f.truncate()

def get_status(job_id):
    with open(STATUS_FILE, 'r') as f:
        data = json.load(f)
        return data[job_id]

def get_process():
    with open(STATUS_FILE, 'r') as f:
        data = json.load(f)
    return data

def format_time(seconds):
    """Formata segundos em mm:ss.SS"""
    if seconds is None:
        return "??:??.??"
    td = timedelta(seconds=seconds)
    total_seconds = td.total_seconds()
    minutes = int(total_seconds // 60)
    seconds = total_seconds % 60
    return f"{minutes:02d}:{seconds:05.2f}"

def process_audio(audio_path, job_id):
    try:
        update_status(job_id, {"status": "normalize_audio"})

        # 🔊 Normaliza o áudio e garante que o Whisper e o Pyannote tenham o mesmo formato
        y, sr = librosa.load(audio_path, sr=16000, mono=True)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_wav:
            sf.write(tmp_wav.name, y, sr)
            normalized_audio_path = tmp_wav.name

        update_status(job_id, {"status": "analyzing_speakers"})
        diarization_result = diarization_pipeline(normalized_audio_path)

        update_status(job_id, {"status": "transcribing"})
        asr_result = asr_model(normalized_audio_path, return_timestamps=True)

        os.makedirs("transcricoes", exist_ok=True)
        base_name = os.path.basename(audio_path).rsplit(".", 1)[0]
        output_path = f"transcricoes/{base_name}.txt"

        with open(output_path, "w", encoding="utf-8") as f:
            total_chunks = len(asr_result.get("chunks", []))

            for i, chunk in enumerate(asr_result["chunks"], start=1):
                start, end = chunk.get("timestamp", (None, None))
                text = chunk.get("text", "").strip()
                speaker = "Desconhecido"

                if start is not None and end is not None:
                    for turn, speaker_label in diarization_result.speaker_diarization:
                        if turn.start <= start <= turn.end:
                            speaker = speaker_label
                            break

                f.write(f"[{format_time(start)} - {format_time(end)}][{speaker}] {text}\n")

                progress = round((i / total_chunks) * 100, 2)
                update_status(job_id, {
                    "status": "transcribing",
                    "progress": progress
                })

        update_status(job_id, {"status": "done", "output_file": output_path})

    except Exception as e:
        update_status(job_id, {"status": "error", "message": str(e)})

def listar_transcricoes():
    """
    Lista todos os arquivos de transcrição disponíveis no diretório 'transcricoes'.
    Retorna uma lista de dicionários contendo:
      - nome do arquivo
      - tamanho (em KB)
      - data da última modificação
      - caminho relativo para download
    """
    transcricoes = []

    if not os.path.exists(TRANSCRICOES_DIR):
        os.makedirs(TRANSCRICOES_DIR)

    for arquivo in os.listdir(TRANSCRICOES_DIR):
        if arquivo.endswith(".txt"):
            caminho = os.path.join(TRANSCRICOES_DIR, arquivo)
            tamanho_kb = os.path.getsize(caminho) / 1024
            data_modificacao = datetime.fromtimestamp(os.path.getmtime(caminho))

            transcricoes.append({
                "nome": arquivo,
                "tamanho_kb": round(tamanho_kb, 2),
                "data_modificacao": data_modificacao.strftime("%Y-%m-%d %H:%M:%S"),
                "caminho": f"/transcricoes/{arquivo}"
            })

    transcricoes.sort(key=lambda x: x["data_modificacao"], reverse=True)

    return transcricoes