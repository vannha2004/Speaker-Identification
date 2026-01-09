import streamlit as st
import torch
import torch.nn.functional as F
import numpy as np
import os
import json
import torchaudio
import random
from model_arch import load_model, compute_fbank

# --- CẤU HÌNH ---
DATA_DIR    = "data"
MODEL_DIR   = "models"
DB_FILE     = os.path.join(DATA_DIR, "user_db.json")
# Đã xóa TEXT_FILE vì không dùng nữa
CONFIG_PATH = os.path.join(MODEL_DIR, "config_34.yaml")
MODEL_PATH  = os.path.join(MODEL_DIR, "best_model_new_larger_margin.ckpt")
THRESHOLD   = 0.60

os.makedirs(DATA_DIR,  exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

DEFAULT_TEXTS = [
    "Trăm năm trong cõi người ta,\nChữ tài chữ mệnh khéo là ghét nhau.\nTrải qua một cuộc bể dâu,\nNhững điều trông thấy mà đau đớn lòng.",
    "Bốn phương phẳng lặng, hai kinh vững vàng.\nCó nhà viên ngoại họ Vương,\nGia tư nghĩ cũng thường thường bực trung.",
    "Đầu lòng hai ả tố nga,\nThúy Kiều là chị, em là Thúy Vân.\nMai cốt cách, tuyết tinh thần,\nMỗi người một vẻ, mười phân vẹn mười.",
    "Vân xem trang trọng khác vời,\nKhuôn trăng đầy đặn, nét ngài nở nang.\nHoa cười ngọc thốt đoan trang,\nMây thua nước tóc, tuyết nhường màu da.",
    "Kiều càng sắc sảo, mặn mà,\nSo bề tài, sắc, lại là phần hơn\nLàn thu thủy, nét xuân sơn,\nHoa ghen thua thắm, liễu hờn kém xanh.",
    "Thông minh vốn sẵn tính trời,\nPha nghề thi họa, đủ mùi ca ngâm.\nCung thương làu bậc ngũ âm,\nNghề riêng ăn đứt Hồ cầm một trương.",
    "Thanh minh trong tiết tháng ba,\nLễ là tảo mộ, hội là đạp Thanh.\nGần xa nô nức yến anh,\nChị em sắm sửa bộ hành chơi xuân.",
    "Nao nao dòng nước uốn quanh,\n\nDịp cầu nho nhỏ cuối ghềnh bắc ngang",
    "Bước dần theo ngọn tiểu khê,\n\nLần xem phong cảnh có bề thanh thanh.",
    "Thoi vàng vó rắc tro tiền giấy bay.\n\nTà tà bóng ngả về tây,\n\nChị em thơ thẩn dan tay ra về.",
    "Dập dìu tài tử, giai nhân,\n\nNgựa xe như nước áo quần như nêm.\n\nNgổn ngang gò đống kéo lên,",
    "Cỏ non xanh tận chân trời,\n\nCành lê trắng điểm một vài bông hoa.",
    "Ngày xuân con én đưa thoi,\n\nThiều quang chín chục đã ngoài sáu mươi\n\nCỏ non xanh tận chân trời,",
    "Êm đềm trướng rủ màn che,\n\nTường đông ong bướm đi về mặc ai.",
    "Phong lưu rất mực hồng quần,\n\nXuân xanh sấp xỉ tới tuần cập kê",
     "Khúc nhà tay lựa nên chương,\n\nMột thiên bạc mệnh, lại càng não nhân.",
     "Gia tư nghĩ cũng thường thường bực trung.\n\nMột trai con thứ rốt lòng,\n\nVương Quan là chữ, nối dòng nho gia."
]

# Khởi tạo DB nếu chưa có
if not os.path.exists(DB_FILE):
    with open(DB_FILE, 'w') as f: json.dump({}, f, indent=2)

def get_unique_texts(amount=1):
    pool = list(DEFAULT_TEXTS)
    if len(pool) < amount:
        pool = pool * (amount // len(pool) + 1)
    return random.sample(pool, amount)

# --- LOAD MODELS ---
@st.cache_resource
def get_models():
    if not os.path.exists(CONFIG_PATH) or not os.path.exists(MODEL_PATH):
        st.error(f"⚠️ Thiếu file config hoặc model trong thư mục {MODEL_DIR}")
        return None, None, None
    
    device      = "cuda" if torch.cuda.is_available() else "cpu"
    embed_model = load_model(CONFIG_PATH, MODEL_PATH, device)
    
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

# --- XỬ LÝ AUDIO  ---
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
st.set_page_config(page_title="Voice Auth", layout="centered") 
st.title("🎙️ Hệ Thống Xác Thực Giọng Nói")

embed_model, vad_model, vad_utils = get_models()
device = "cuda" if torch.cuda.is_available() else "cpu"

if os.path.exists(DB_FILE):
    with open(DB_FILE, 'r') as f: current_db = json.load(f)
else:
    current_db = {}

# --- QUẢN LÝ TEXT TRONG SESSION ---
if 'enroll_texts' not in st.session_state:
    # Lấy 3 câu khác nhau cho việc đăng ký ngay từ đầu
    st.session_state.enroll_texts = get_unique_texts(3)

if 'verify_text' not in st.session_state:
    # Lấy 1 câu cho xác minh
    st.session_state.verify_text = get_unique_texts(1)[0]

# --- SIDEBAR ---
with st.sidebar:
    st.header("🗂️ Quản Lý Dữ Liệu")
    st.success(f"Đã lưu: {len(current_db)} người")
    for name in current_db.keys():
        col1, col2 = st.columns([3, 1])
        with col1:
            st.code(f"👤 {name}")
        with col2:
            if st.button("🗑️", key=f"del_{name}"):
                del current_db[name]
                with open(DB_FILE, 'w') as f: json.dump(current_db, f, indent=2)
                st.rerun()

# --- TABS ---
if embed_model and vad_model:
    tab1, tab2 = st.tabs(["📝 Đăng Ký (Enroll)", "🔍 Xác Minh (Verify)"])

    # === TAB 1: ĐĂNG KÝ ===
    with tab1:
        st.subheader("1. Nhập tên người dùng")
        user_name = st.text_input("Họ và tên:", placeholder="Ví dụ: Nguyen Van A")
        
        st.subheader("2. Thu âm mẫu giọng nói")
        st.caption("Vui lòng đọc to, rõ ràng đoạn văn bản trong khung tương ứng.")
        
        # Mẫu 1
        with st.container(border=True):
            st.markdown(f"**Mẫu 1:**")
            st.info(st.session_state.enroll_texts[0], icon="📜")
            a1 = st.audio_input("Ghi âm mẫu 1", key="r1")

        # Mẫu 2
        with st.container(border=True):
            st.markdown(f"**Mẫu 2:**")
            st.info(st.session_state.enroll_texts[1], icon="📜")
            a2 = st.audio_input("Ghi âm mẫu 2", key="r2")

        # Mẫu 3
        with st.container(border=True):
            st.markdown(f"**Mẫu 3:**")
            st.info(st.session_state.enroll_texts[2], icon="📜")
            a3 = st.audio_input("Ghi âm mẫu 3", key="r3")

        # Nút Lưu
        if st.button("💾 LƯU ĐĂNG KÝ", type="primary", use_container_width=True):
            if not user_name:
                st.warning("⚠️ Vui lòng nhập tên người dùng trước!")
            elif user_name in current_db:
                st.error(f"⚠️ Tên '{user_name}' đã tồn tại! Vui lòng chọn tên khác.")
            elif a1 and a2 and a3:
                with st.spinner("⏳ Đang phân tích giọng nói..."):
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
                        with open(DB_FILE, 'w') as f: json.dump(current_db, f, indent=2)
                        
                        st.success(f"✅ Đăng ký thành công: **{user_name}**")
                        
                        # --- CẬP NHẬT: Reset bằng 3 text mới ---
                        st.session_state.enroll_texts = get_unique_texts(3)
                        st.rerun()
            else:
                st.warning("⚠️ Vui lòng thu âm đủ cả 3 mẫu!")

    # === TAB 2: XÁC MINH ===
    with tab2:
        st.subheader("Kiểm tra danh tính")
        
        if len(current_db) == 0:
            st.warning("Vui lòng đăng ký ít nhất 1 người dùng trước.")
        else:
            with st.container(border=True):
                st.markdown("**Mời bạn đọc đoạn văn bản sau:**")
                st.info(st.session_state.verify_text, icon="📖")
                v_audio = st.audio_input("Nói để xác minh", key="v_rec")
            
            if v_audio:
                wav, err = process_audio_with_vad(v_audio.read(), vad_model, vad_utils)
                if err:
                    st.error(f"❌ {err}") 
                else:
                    query_emb = get_embedding(embed_model, wav, device)
                    max_score = -1.0
                    best_match = "Unknown"
                    
                    for user, enrolled_emb in current_db.items():
                        score = compute_similarity(query_emb, enrolled_emb)
                        if score > max_score:
                            max_score = score
                            best_match = user
                    
                    st.metric("Consine Similarity", f"{max_score:.4f}")
                    
                    if max_score >= THRESHOLD:
                        st.balloons()
                        st.success(f"🎉 XÁC THỰC THÀNH CÔNG: **{best_match}**")
                    else:
                        st.error(f"⛔ KHÔNG NHẬN DIỆN ĐƯỢC (Người lạ)")
                    
                    st.session_state.verify_text = get_unique_texts(1)[0]