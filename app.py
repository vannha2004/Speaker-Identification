import streamlit as st
import torch
import torch.nn.functional as F
import numpy as np
import os
import json
import torchaudio
from model_arch import load_model, compute_fbank

DATA_DIR    = "data"
MODEL_DIR   = "models"
DB_FILE     = os.path.join(DATA_DIR, "user_db.json")
CONFIG_PATH = os.path.join(MODEL_DIR, "config_34.yaml")
MODEL_PATH  = os.path.join(MODEL_DIR, "best_model_34.ckpt")
THRESHOLD   = 0.50  # Bạn có thể điều chỉnh lại sau khi test

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# Khởi tạo DB nếu chưa có
if not os.path.exists(DB_FILE):
    with open(DB_FILE, 'w') as f:
        json.dump({}, f)

# --- 1. LOAD MODEL & VAD (CACHE) ---
@st.cache_resource
def get_models():
    # Load Embedding Model
    if not os.path.exists(CONFIG_PATH) or not os.path.exists(MODEL_PATH):
        st.error(f"⚠️ Thiếu file config hoặc model trong thư mục {MODEL_DIR}")
        return None, None, None
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    embed_model = load_model(CONFIG_PATH, MODEL_PATH, device)
    
    # Load VAD Model
    try:
        vad_model, utils = torch.hub.load(repo_or_dir='snakers4/silero-vad',
                                          model='silero_vad',
                                          force_reload=False,
                                          trust_repo=True)
        (get_speech_timestamps, save_audio, read_audio, VADIterator, collect_chunks) = utils
        vad_utils = (get_speech_timestamps, collect_chunks)
    except Exception as e:
        st.error(f"Lỗi tải VAD: {e}")
        return None, None, None

    return embed_model, vad_model, vad_utils

# --- 2. XỬ LÝ AUDIO ---
def process_audio_with_vad(audio_bytes, vad_model, vad_utils):
    import io
    try:
        wav, sr = torchaudio.load(io.BytesIO(audio_bytes), backend="soundfile")
    except:
        wav, sr = torchaudio.load(io.BytesIO(audio_bytes)) 
    
    if sr != 16000:
        resampler = torchaudio.transforms.Resample(sr, 16000)
        wav = resampler(wav)
    
    if wav.shape[0] > 1:
        wav = torch.mean(wav, dim=0, keepdim=True)
    
    # VAD Process
    wav_flat = wav.squeeze(0)
    get_speech_timestamps, collect_chunks = vad_utils
    speech_timestamps = get_speech_timestamps(wav_flat, vad_model, sampling_rate=16000, threshold=0.5)
    
    if len(speech_timestamps) == 0:
        return None, "Không phát hiện giọng nói."
    
    wav_clean = collect_chunks(speech_timestamps, wav_flat)
    
    if len(wav_clean) / 16000 < 1.0:
        return None, "Giọng nói quá ngắn (< 1s)."
        
    return wav_clean.unsqueeze(0), None

def get_embedding(model, wav_tensor, device):
    feats = compute_fbank(wav_tensor).to(device)
    with torch.no_grad():
        emb = model(feats)
        if isinstance(emb, tuple): emb = emb[-1]
    emb = F.normalize(emb, p=2, dim=1)
    return emb.cpu().numpy().flatten().tolist()

def compute_similarity(emb1, emb2):
    return torch.dot(torch.tensor(emb1), torch.tensor(emb2)).item()

# --- GIAO DIỆN CHÍNH ---
st.title("🎙️ Voice Authentication System")

embed_model, vad_model, vad_utils = get_models()
device = "cuda" if torch.cuda.is_available() else "cpu"

# Load DB
if os.path.exists(DB_FILE):
    with open(DB_FILE, 'r') as f:
        current_db = json.load(f)
else:
    current_db = {}

# --- SIDEBAR QUẢN LÝ ---
with st.sidebar:
    st.header("🗂️ Database")
    if current_db:
        st.success(f"Registered: {len(current_db)} speakers")
        for name in current_db.keys():
            st.code(f"👤 {name}")
            
        if st.button("🗑️ Delete all database", type="primary"):
            with open(DB_FILE, 'w') as f: json.dump({}, f)
            st.rerun()
    else:
        st.info("Nothing in database")

# --- TABS ---
if embed_model and vad_model:
    tab1, tab2 = st.tabs(["📝 Đăng Ký (Enroll)", "🔍 Xác Minh (Verify)"])

    # === TAB 1: ĐĂNG KÝ ===
    with tab1:
        st.subheader("1. Nhập thông tin")
        user_name = st.text_input("Tên người dùng:")
        
        st.subheader("2. Thu âm mẫu (3 mẫu)")
        col1, col2, col3 = st.columns(3)
        a1 = col1.audio_input("Mẫu 1", key="r1")
        a2 = col2.audio_input("Mẫu 2", key="r2")
        a3 = col3.audio_input("Mẫu 3", key="r3")

        if st.button("Lưu Đăng Ký"):
            if not user_name:
                st.warning("Vui lòng nhập tên!")
            elif user_name in current_db:
                st.error("Tên này đã tồn tại! Vui lòng chọn tên khác.")
            elif a1 and a2 and a3:
                with st.spinner("Đang xử lý..."):
                    valid_embs = []
                    errors = []
                    
                    for idx, aud in enumerate([a1, a2, a3]):
                        wav, err = process_audio_with_vad(aud.read(), vad_model, vad_utils)
                        if wav is not None:
                            emb = get_embedding(embed_model, wav, device)
                            valid_embs.append(emb)
                        else:
                            errors.append(f"Mẫu {idx+1}: {err}")
                    
                    if errors:
                        for e in errors: st.error(e)
                    else:
                        centroid = torch.mean(torch.tensor(valid_embs), dim=0)
                        centroid = F.normalize(centroid, p=2, dim=0).tolist()
                        
                        current_db[user_name] = centroid
                        with open(DB_FILE, 'w') as f: json.dump(current_db, f)
                        
                        st.success(f"✅ Đăng ký thành công cho: {user_name}")
                        st.rerun()
            else:
                st.warning("Vui lòng thu âm đủ 3 mẫu!")

    # === TAB 2: XÁC MINH ===
    with tab2:
        st.subheader("Kiểm tra danh tính")
        
        if len(current_db) == 0:
            st.warning("Vui lòng đăng ký ít nhất 1 người dùng trước.")
        else:
            v_audio = st.audio_input("Nói để xác minh", key="v_rec")
            
            if v_audio:
                wav, err = process_audio_with_vad(v_audio.read(), vad_model, vad_utils)
                
                if err:
                    st.error(f"❌ {err}") 
                else:
                    query_emb = get_embedding(embed_model, wav, device)
                    
                    max_score = -1.0
                    best_match = "Unknown"
                    
                    # So sánh với tất cả user trong DB
                    for user, enrolled_emb in current_db.items():
                        score = compute_similarity(query_emb, enrolled_emb)
                        if score > max_score:
                            max_score = score
                            best_match = user
                    
                    st.metric("Kết quả so khớp tốt nhất", f"{max_score:.4f}")
                    
                    if max_score >= THRESHOLD:
                        st.success(f"🎉 Xin chào, **{best_match}**! (Xác thực thành công)")
                    else:
                        st.error(f"⛔ Không nhận diện được người dùng. (Người lạ)")