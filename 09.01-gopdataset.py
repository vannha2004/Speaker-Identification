import os
import shutil
import random
from pathlib import Path
import torch
import torch.nn.functional as F
import torchaudio
import csv
import numpy as np
from openpyxl import Workbook
from openpyxl.styles import PatternFill, Font, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from model_arch import load_model, compute_fbank

# --- CẤU HÌNH ---
DATASET_DIR = r"D:\Viettel\dataset\vox-merged\full"   # Thư mục gốc hiện tại
OUTLIER_DIR = "behon3"    # Thư mục chứa speaker ít sample
OUTPUT_DIR = "dataset_processed"  # Thư mục đầu ra
CONFIG_PATH = os.path.join("models", "config_34.yaml")
MODEL_PATH  = os.path.join("models", "best_model_new_larger_margin.ckpt")
THRESHOLD   = 0.55

MIN_MAX_CLUSTER_SIZE = 7  # Cụm lớn nhất tối thiểu
MAX_SAMPLES_PER_SPEAKER = 10  # Giới hạn samples mỗi speaker

# Tạo thư mục behon3 nếu chưa có
os.makedirs(OUTLIER_DIR, exist_ok=True)

def get_embedding(model, wav_tensor, device):
    """Tính embedding từ waveform"""
    feats = compute_fbank(wav_tensor).to(device)
    with torch.no_grad():
        emb = model(feats)
        if isinstance(emb, tuple):
            emb = emb[-1]
    emb = F.normalize(emb, p=2, dim=1)
    return emb.cpu().numpy().flatten().tolist()

def compute_similarity(emb1, emb2):
    """Tính cosine similarity giữa hai embedding"""
    return torch.dot(torch.tensor(emb1), torch.tensor(emb2)).item()

def cluster_speakers(similarity_matrix, file_names, threshold=0.70):
    """
    Gom nhóm các file audio thành các cụm dựa trên similarity threshold
    Sử dụng clustering đơn giản: nếu similarity > threshold thì cùng cụm
    """
    n = len(file_names)
    clusters = []
    assigned = set()
    
    for i in range(n):
        if i in assigned:
            continue
        
        # Tạo cụm mới với file i
        cluster = [i]
        assigned.add(i)
        
        # Tìm các file khác có similarity > threshold với i
        for j in range(i + 1, n):
            if j not in assigned:
                # Kiểm tra xem j có similarity > threshold với ít nhất một file trong cluster
                has_high_sim = False
                for member in cluster:
                    if similarity_matrix[member][j] > threshold:
                        has_high_sim = True
                        break
                
                if has_high_sim:
                    cluster.append(j)
                    assigned.add(j)
        
        clusters.append(cluster)
    
    return clusters

def check_speaker_similarity(speaker_folder, model, device):
    """Kiểm tra similarity và clustering audio files"""
    wav_files = []
    for file in os.listdir(speaker_folder):
        if file.endswith(".wav"):
            wav_files.append(os.path.join(speaker_folder, file))
    
    wav_files.sort()
    if len(wav_files) < 2:
        return None
    
    # Tính embedding
    embeddings = {}
    for wav_file in wav_files:
        file_name = os.path.basename(wav_file)
        try:
            wav, sr = torchaudio.load(wav_file)
            if sr != 16000:
                resampler = torchaudio.transforms.Resample(sr, 16000)
                wav = resampler(wav)
            if wav.shape[0] > 1:
                wav = torch.mean(wav, dim=0, keepdim=True)
            emb = get_embedding(model, wav, device)
            embeddings[file_name] = emb
        except Exception as e:
            pass
    
    if len(embeddings) < 2:
        return None
    
    # Tạo ma trận similarity
    file_names = sorted(list(embeddings.keys()))
    n = len(file_names)
    similarity_matrix = np.zeros((n, n))
    
    for i in range(n):
        for j in range(n):
            if i == j:
                similarity_matrix[i][j] = 1.0
            else:
                similarity_matrix[i][j] = compute_similarity(embeddings[file_names[i]], embeddings[file_names[j]])
    
    # Clustering
    clusters = cluster_speakers(similarity_matrix, file_names, THRESHOLD)
    return clusters

def scan_dataset_and_analyze(model, device, max_speakers=None, debug=False):
    """Scan toàn bộ dataset và thống kê cụm lớn nhất của mỗi speaker"""
    print(f"📁 Scanning dataset: {DATASET_DIR}")
    
    all_items = os.listdir(DATASET_DIR)
    speaker_dirs = []
    skipped_dirs = []
    
    for item in all_items:
        item_path = os.path.join(DATASET_DIR, item)
        if os.path.isdir(item_path):
            # Kiểm tra xem folder có file .wav không
            has_wav_files = any(f.endswith('.wav') for f in os.listdir(item_path) if os.path.isfile(os.path.join(item_path, f)))
            
            if has_wav_files:
                speaker_dirs.append((item, item_path))
            else:
                skipped_dirs.append(item)
    
    speaker_dirs.sort()
    
    # Giới hạn số lượng speaker nếu có
    if max_speakers:
        speaker_dirs = speaker_dirs[:max_speakers]
    
    print(f"🎤 Tìm thấy {len(speaker_dirs)} speaker (từ {len(all_items)} folder)")
    
    if debug and skipped_dirs:
        print(f"⚠️  {len(skipped_dirs)} folder không có file .wav:")
        for d in sorted(skipped_dirs)[:20]:  # Show first 20
            print(f"   - {d}")
        if len(skipped_dirs) > 20:
            print(f"   ... và {len(skipped_dirs) - 20} folder khác")
    
    # Thống kê
    stats = []
    speakers_with_small_max_cluster = 0  # Speaker có cụm lớn nhất < 3
    max_cluster_sizes = []
    
    for speaker_name, speaker_path in speaker_dirs:
        print(f"\n  Xử lý {speaker_name}...", end=" ")
        clusters = check_speaker_similarity(speaker_path, model, device)
        
        if clusters is None:
            print("(< 2 files)")
            continue
        
        # Tìm cụm lớn nhất
        max_cluster_size = max(len(cluster) for cluster in clusters)
        max_cluster_sizes.append(max_cluster_size)
        
        if max_cluster_size < 3:
            speakers_with_small_max_cluster += 1
        
        stats.append({
            'speaker': speaker_name,
            'total_files': sum(len(c) for c in clusters),
            'num_clusters': len(clusters),
            'max_cluster_size': max_cluster_size
        })
        
        print(f"✓ (cụm lớn nhất: {max_cluster_size})")
    
    return stats, speakers_with_small_max_cluster, max_cluster_sizes

def save_statistics_to_excel(stats, speakers_with_small_max_cluster, max_cluster_sizes):
    """Lưu thống kê ra Excel"""
    wb = Workbook()
    
    # === Sheet 1: Statistics ===
    ws = wb.active
    ws.title = "Statistics"
    
    # Header
    ws.cell(1, 1, "Speaker").font = Font(bold=True, color="FFFFFF")
    ws.cell(1, 1).fill = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
    ws.cell(1, 2, "Tổng files").font = Font(bold=True, color="FFFFFF")
    ws.cell(1, 2).fill = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
    ws.cell(1, 3, "Số cụm").font = Font(bold=True, color="FFFFFF")
    ws.cell(1, 3).fill = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
    ws.cell(1, 4, "Cụm lớn nhất").font = Font(bold=True, color="FFFFFF")
    ws.cell(1, 4).fill = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
    
    # Data
    for idx, s in enumerate(stats, 2):
        ws.cell(idx, 1, s['speaker'])
        ws.cell(idx, 2, s['total_files'])
        ws.cell(idx, 3, s['num_clusters'])
        
        cell = ws.cell(idx, 4, s['max_cluster_size'])
        if s['max_cluster_size'] < 3:
            cell.fill = PatternFill(start_color="FFB6C6", end_color="FFB6C6", fill_type="solid")
    
    # Summary
    summary_row = len(stats) + 3
    ws.cell(summary_row, 1, "THỐNG KÊ TỔNG HỢP").font = Font(bold=True, size=12)
    
    ws.cell(summary_row + 1, 1, "Tổng speaker:")
    ws.cell(summary_row + 1, 2, len(stats))
    
    ws.cell(summary_row + 2, 1, "Speaker có cụm lớn nhất < 3:")
    ws.cell(summary_row + 2, 2, speakers_with_small_max_cluster)
    
    if max_cluster_sizes:
        ws.cell(summary_row + 3, 1, "Cụm lớn nhất trung bình:")
        ws.cell(summary_row + 3, 2, f"{np.mean(max_cluster_sizes):.2f}")
        
        ws.cell(summary_row + 4, 1, "Cụm lớn nhất lớn nhất:")
        ws.cell(summary_row + 4, 2, max(max_cluster_sizes))
        
        ws.cell(summary_row + 5, 1, "Cụm lớn nhất nhỏ nhất:")
        ws.cell(summary_row + 5, 2, min(max_cluster_sizes))
    
    # Set column widths
    ws.column_dimensions['A'].width = 25
    ws.column_dimensions['B'].width = 15
    ws.column_dimensions['C'].width = 15
    ws.column_dimensions['D'].width = 15
    
    # === Sheet 2: Speaker có cụm lớn nhất < 3 ===
    ws2 = wb.create_sheet("Small Clusters")
    ws2.cell(1, 1, "Speaker").font = Font(bold=True, color="FFFFFF")
    ws2.cell(1, 1).fill = PatternFill(start_color="FF6B6B", end_color="FF6B6B", fill_type="solid")
    ws2.cell(1, 2, "Tổng files").font = Font(bold=True, color="FFFFFF")
    ws2.cell(1, 2).fill = PatternFill(start_color="FF6B6B", end_color="FF6B6B", fill_type="solid")
    ws2.cell(1, 3, "Số cụm").font = Font(bold=True, color="FFFFFF")
    ws2.cell(1, 3).fill = PatternFill(start_color="FF6B6B", end_color="FF6B6B", fill_type="solid")
    ws2.cell(1, 4, "Cụm lớn nhất").font = Font(bold=True, color="FFFFFF")
    ws2.cell(1, 4).fill = PatternFill(start_color="FF6B6B", end_color="FF6B6B", fill_type="solid")
    
    row = 2
    for s in stats:
        if s['max_cluster_size'] < 3:
            ws2.cell(row, 1, s['speaker'])
            ws2.cell(row, 2, s['total_files'])
            ws2.cell(row, 3, s['num_clusters'])
            ws2.cell(row, 4, s['max_cluster_size'])
            row += 1
    
    ws2.column_dimensions['A'].width = 25
    ws2.column_dimensions['B'].width = 15
    ws2.column_dimensions['C'].width = 15
    ws2.column_dimensions['D'].width = 15
    
    # === Sheet 3: Distribution ===
    ws3 = wb.create_sheet("Distribution")
    ws3.cell(1, 1, "Cụm lớn nhất (từ-đến)").font = Font(bold=True, color="FFFFFF")
    ws3.cell(1, 1).fill = PatternFill(start_color="70AD47", end_color="70AD47", fill_type="solid")
    ws3.cell(1, 2, "Số speaker").font = Font(bold=True, color="FFFFFF")
    ws3.cell(1, 2).fill = PatternFill(start_color="70AD47", end_color="70AD47", fill_type="solid")
    ws3.cell(1, 3, "Tỷ lệ (%)").font = Font(bold=True, color="FFFFFF")
    ws3.cell(1, 3).fill = PatternFill(start_color="70AD47", end_color="70AD47", fill_type="solid")
    
    # Distribution buckets
    buckets = [(1, 3), (3, 5), (5, 10), (10, 20), (20, 100)]
    row = 2
    for min_val, max_val in buckets:
        count = sum(1 for s in stats if min_val <= s['max_cluster_size'] < max_val)
        pct = (count / len(stats) * 100) if stats else 0
        ws3.cell(row, 1, f"{min_val}-{max_val-1}")
        ws3.cell(row, 2, count)
        ws3.cell(row, 3, f"{pct:.2f}%")
        row += 1
    
    ws3.column_dimensions['A'].width = 20
    ws3.column_dimensions['B'].width = 15
    ws3.column_dimensions['C'].width = 15
    
    wb.save("dataset_statistics.xlsx")
    print(f"\n✅ Lưu: dataset_statistics.xlsx (3 sheets)")

def create_speaker_audio_excel(speaker_path, speaker_name, output_path, model, device):
    """
    Tạo file excel thống kê similarity của các audio files trong speaker folder
    Excel được lưu cùng cấp với các audio files
    """
    wav_files = sorted([f for f in os.listdir(speaker_path) if f.endswith('.wav')])
    
    if not wav_files or len(wav_files) < 2:
        return
    
    # Tính embedding cho tất cả files
    embeddings = {}
    for filename in wav_files:
        filepath = os.path.join(speaker_path, filename)
        try:
            wav, sr = torchaudio.load(filepath)
            if sr != 16000:
                resampler = torchaudio.transforms.Resample(sr, 16000)
                wav = resampler(wav)
            if wav.shape[0] > 1:
                wav = torch.mean(wav, dim=0, keepdim=True)
            emb = get_embedding(model, wav, device)
            embeddings[filename] = torch.tensor(emb)
        except Exception as e:
            print(f"  ⚠️  Lỗi tính embedding {filename}: {e}")
    
    if len(embeddings) < 2:
        return
    
    # Tính similarity matrix
    file_names = sorted(list(embeddings.keys()))
    n = len(file_names)
    similarity_matrix = np.zeros((n, n))
    
    for i in range(n):
        for j in range(n):
            if i == j:
                similarity_matrix[i][j] = 1.0
            else:
                sim = torch.dot(embeddings[file_names[i]], embeddings[file_names[j]]).item()
                similarity_matrix[i][j] = sim
    
    # Tạo Excel
    wb = Workbook()
    
    # === Sheet 1: Similarity Matrix ===
    ws = wb.active
    ws.title = "Similarity Matrix"
    
    # Header - file names
    ws.cell(1, 1, "Files")
    for col, filename in enumerate(file_names, 2):
        ws.cell(1, col, filename[:20])  # Shorten for display
    
    # Data - similarity values
    for row, filename in enumerate(file_names, 2):
        ws.cell(row, 1, filename[:20])
        for col, sim_val in enumerate(similarity_matrix[row-2], 2):
            cell = ws.cell(row, col, f"{sim_val:.4f}")
            # Color code: xanh nếu > 0.7, vàng nếu 0.5-0.7, đỏ nếu < 0.5
            if sim_val > 0.7:
                cell.fill = PatternFill(start_color="C6EFCE", end_color="C6EFCE", fill_type="solid")
            elif sim_val > 0.5:
                cell.fill = PatternFill(start_color="FFEB9C", end_color="FFEB9C", fill_type="solid")
            elif sim_val < 1.0:  # Exclude 1.0 (same file)
                cell.fill = PatternFill(start_color="FFC7CE", end_color="FFC7CE", fill_type="solid")
    
    # Set column widths
    ws.column_dimensions['A'].width = 20
    for col in range(2, n + 2):
        ws.column_dimensions[chr(64 + col)].width = 12
    
    # === Sheet 2: Statistics ===
    ws2 = wb.create_sheet("Stats")
    
    # Tính thống kê
    similarity_values = []
    for i in range(n):
        for j in range(i + 1, n):
            similarity_values.append(similarity_matrix[i][j])
    
    ws2.cell(1, 1, "Thống kê Similarity").font = Font(bold=True, size=12)
    ws2.cell(2, 1, "Số files:")
    ws2.cell(2, 2, len(file_names))
    ws2.cell(3, 1, "Similarity trung bình:")
    ws2.cell(3, 2, f"{np.mean(similarity_values):.4f}")
    ws2.cell(4, 1, "Similarity cao nhất:")
    ws2.cell(4, 2, f"{np.max(similarity_values):.4f}")
    ws2.cell(5, 1, "Similarity thấp nhất:")
    ws2.cell(5, 2, f"{np.min(similarity_values):.4f}")
    ws2.cell(6, 1, "Similarity std dev:")
    ws2.cell(6, 2, f"{np.std(similarity_values):.4f}")
    
    # Histogram-like data
    ws2.cell(8, 1, "Phân bố Similarity").font = Font(bold=True)
    ws2.cell(9, 1, "Range")
    ws2.cell(9, 2, "Count")
    ws2.cell(9, 3, "%")
    
    ranges = [(0.0, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 1.0)]
    for row_idx, (min_val, max_val) in enumerate(ranges, 10):
        count = sum(1 for s in similarity_values if min_val <= s < max_val)
        pct = (count / len(similarity_values) * 100) if similarity_values else 0
        ws2.cell(row_idx, 1, f"{min_val:.1f}-{max_val:.1f}")
        ws2.cell(row_idx, 2, count)
        ws2.cell(row_idx, 3, f"{pct:.2f}%")
    
    ws2.column_dimensions['A'].width = 15
    ws2.column_dimensions['B'].width = 15
    ws2.column_dimensions['C'].width = 15
    
    # Lưu file
    excel_filename = f"{speaker_name}_similarity.xlsx"
    excel_path = os.path.join(output_path, excel_filename)
    wb.save(excel_path)
    print(f"    📊 Lưu: {excel_filename}")

def process_dataset_with_filters(stats, model, device):
    """
    Xử lý dataset với các điều kiện:
    1. Giữ lại speaker có cụm lớn nhất >= 7
    2. Chuyển speaker có cụm lớn nhất <= 6 vào folder 'behon3'
    3. Giới hạn tối đa 10 audio cho speaker có cụm lớn nhất >= 10
    Lưu ra folder OUTPUT_DIR
    Mỗi speaker sẽ có file excel thống kê các audio files
    """
    print(f"\n" + "="*60)
    print(f"🔄 ĐANG XỬ LÝ DATASET")
    print(f"="*60)
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    behon3_output = os.path.join(OUTPUT_DIR, "behon3")
    os.makedirs(behon3_output, exist_ok=True)
    
    stats_processed = {
        'kept': [],
        'behon3': [],
        'filtered_out': []
    }
    
    # Xử lý tất cả stats (đã được giới hạn trong scan_dataset_and_analyze)
    print(f"ℹ️  Xử lý {len(stats)} speaker")
    
    for stat in stats:
        speaker_name = stat['speaker']
        max_cluster_size = stat['max_cluster_size']
        speaker_path = os.path.join(DATASET_DIR, speaker_name)
        
        # Lấy danh sách file .wav
        wav_files = [f for f in os.listdir(speaker_path) if f.endswith('.wav')]
        
        if max_cluster_size <= 6:
            # Chuyển vào behon3 (max_cluster_size <= 6)
            print(f"📦 {speaker_name}: cụm lớn {max_cluster_size} <= 6 -> behon3", end="")
            dest_path = os.path.join(behon3_output, speaker_name)
            
            if not os.path.exists(dest_path):
                shutil.copytree(speaker_path, dest_path)
                print(f" ✓ ({len(wav_files)} files)")
                stats_processed['behon3'].append(speaker_name)
            else:
                print(f" (skip - đã tồn tại)")
            
        else:
            # Giữ lại (max_cluster_size >= 7)
            output_speaker_path = os.path.join(OUTPUT_DIR, speaker_name)
            
            if max_cluster_size >= MAX_SAMPLES_PER_SPEAKER:
                # Giới hạn tối đa 10 files
                print(f"📝 {speaker_name}: cụm lớn {max_cluster_size} >= {MAX_SAMPLES_PER_SPEAKER}", end="")
                print(f" -> giữ {MAX_SAMPLES_PER_SPEAKER} files", end="")
                
                os.makedirs(output_speaker_path, exist_ok=True)
                
                # Copy ngẫu nhiên MAX_SAMPLES_PER_SPEAKER files
                selected_files = random.sample(wav_files, min(MAX_SAMPLES_PER_SPEAKER, len(wav_files)))
                for file in selected_files:
                    src = os.path.join(speaker_path, file)
                    dst = os.path.join(output_speaker_path, file)
                    shutil.copy2(src, dst)
                
                print(f" ✓")
                stats_processed['kept'].append({
                    'name': speaker_name,
                    'max_cluster': max_cluster_size,
                    'files_kept': len(selected_files)
                })
                # Tạo file excel thống kê
                create_speaker_audio_excel(output_speaker_path, speaker_name, output_speaker_path, model, device)
            else:
                # Copy toàn bộ
                print(f"✅ {speaker_name}: cụm lớn {max_cluster_size} -> giữ toàn bộ {len(wav_files)} files")
                shutil.copytree(speaker_path, output_speaker_path)
                stats_processed['kept'].append({
                    'name': speaker_name,
                    'max_cluster': max_cluster_size,
                    'files_kept': len(wav_files)
                })
                # Tạo file excel thống kê
                create_speaker_audio_excel(output_speaker_path, speaker_name, output_speaker_path, model, device)
    
    # In báo cáo
    print(f"\n" + "="*60)
    print(f"📊 BÁOÁO XỬ LÝ")
    print(f"="*60)
    print(f"✓ Speaker được giữ lại (>= {MIN_MAX_CLUSTER_SIZE}): {len(stats_processed['kept'])}")
    print(f"📦 Speaker chuyển vào behon3 (<= 6): {len(stats_processed['behon3'])}")
    print(f"📁 Output folder: {OUTPUT_DIR}")
    print(f"📁 Behon3 folder: {behon3_output}")
    print(f"✅ Mỗi speaker đều có file excel thống kê các audio files")
    
    return stats_processed

# Chạy
if __name__ == "__main__":
    import sys
    
    if not os.path.exists(CONFIG_PATH) or not os.path.exists(MODEL_PATH):
        print(f"❌ Thiếu config hoặc model")
        sys.exit(1)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🔧 Load model ({device})...\n")
    
    try:
        model = load_model(CONFIG_PATH, MODEL_PATH, device)
        # Chỉ scan 10 speaker đầu tiên
        stats, speakers_with_small, max_sizes = scan_dataset_and_analyze(model, device, max_speakers=10, debug=True)
        
        print(f"\n" + "="*60)
        print(f"📊 THỐNG KÊ DATASET")
        print(f"="*60)
        print(f"✓ Tổng speaker: {len(stats)}")
        print(f"✓ Speaker có cụm lớn nhất < 3: {speakers_with_small}")
        if max_sizes:
            print(f"✓ Cụm lớn nhất trung bình: {np.mean(max_sizes):.2f}")
            print(f"✓ Cụm lớn nhất lớn nhất: {max(max_sizes)}")
            print(f"✓ Cụm lớn nhất nhỏ nhất: {min(max_sizes)}")
        
        save_statistics_to_excel(stats, speakers_with_small, max_sizes)
        
        # Xử lý dataset với các điều kiện lọc
        stats_result = process_dataset_with_filters(stats, model, device)
        
    except Exception as e:
        print(f"❌ Lỗi: {e}")
        import traceback
        traceback.print_exc()