

import os
import sys
import subprocess
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any

import threading
import time
from datetime import datetime
import gc

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

import torch
import open_clip
import torchvision.transforms as T
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed

# ---------- ЛОГГЕР ----------
def log(msg: str):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)

try:
    cv2.setNumThreads(0)
except Exception:
    pass

# ---------- НАСТРОЙКИ ----------
MOVIES_DIR = "movies"
OUT_DIR = "clips"
SAMPLE_FPS = 3
CLIP_SEC = 5
SMOOTH_SEC = 2.0
MIN_GAP_SEC = 12.0
TOP_PER_MOV = None
BATCH = 125 

FFMPEG_LOGLVL = "error"

ANTI_BLACK_MIN_NB = 0.08
ANTI_BLACK_MIN_ED = 0.008

FAST_ACCEPT_MARGIN = 0.010
THR_FLOOR_MIN = 0.05
THR_FLOOR_KSIG = 2.8
THR_ALPHA = 1.2

ROBUST_Z_MIN = 2.0

DIVERSITY_BASE = 0.11
DIVERSITY_BOOST_MAX = 0.03
DINO_DIVERSITY_THRESHOLD = 0.40


DINO_DIV_LOW_THR = 0.35
TEMPORAL_VAR_THR = 0.25

MOTION_THRESHOLD_BASE = 3.0
WIN_ABOVE_MIN = 0.60

DEBUG_FRAMES = False

MAX_MOVIE_WORKERS = 2     
MAX_FFMPEG_WORKERS = 6     


_thread_counter = 0
_thread_lock = threading.Lock()
def get_thread_id() -> str:
    global _thread_counter
    with _thread_lock:
        tid = _thread_counter
        _thread_counter += 1
        return f"T{tid:02d}"

def bgr_to_pil(frame: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

def iter_sampled_frames(video_path: str, sample_fps: int):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {video_path}")
    native = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(int(round(native / max(sample_fps, 1))), 1)
    frame_idx = 0
    while True:
        ret = cap.grab()
        if not ret:
            break
        if frame_idx % step == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            ts = frame_idx / native
            yield frame, ts, frame_idx
        frame_idx += 1
    cap.release()

def ffmpeg_cut(src: str, dst: str, start: float, duration: float):
    from shutil import which
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = which("ffmpeg") or "ffmpeg"
    back = 1.0
    rough = max(0.0, start - back)
    precise = start - rough
    base_cmd = [
        ffmpeg, "-hide_banner", "-loglevel", FFMPEG_LOGLVL,
        "-ss", f"{rough:.3f}", "-i", src,
        "-ss", f"{precise:.3f}", "-t", f"{duration:.3f}",
        "-map", "0:v:0", "-map", "0:a:0?",
        "-vf", "format=yuv420p",
        "-c:v", "h264_nvenc", "-preset", "p4", "-cq", "23",
        "-c:a", "aac", "-b:a", "160k",
        "-movflags", "+faststart", "-shortest", "-sn",
        "-map_metadata", "-1", "-map_chapters", "-1", "-y", dst,
    ]
    try:
        subprocess.run(base_cmd, check=True)
    except subprocess.CalledProcessError:
        cmd_fb = base_cmd[:]
        for i in range(len(cmd_fb) - 1):
            if cmd_fb[i] == "-c:v":
                cmd_fb[i + 1] = "libx264"
        subprocess.run(cmd_fb, check=True)

def smooth_1d(x: np.ndarray, k: int) -> np.ndarray:
    if k <= 1: return x
    ker = np.ones(k, dtype=np.float32) / max(k, 1)
    return np.convolve(x, ker, mode="same")

def cheap_metrics(frame_bgr: np.ndarray, down_w: int = 160) -> Tuple[float, float]:
    h, w = frame_bgr.shape[:2]
    if w == 0 or h == 0: return 0.0, 0.0
    new_h = int(h * (down_w / float(max(w, 1))))
    small = cv2.resize(frame_bgr, (down_w, max(1, new_h)), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    nb_ratio = float((gray > 18).mean())
    edge_density = float(gray.std() / 255.0)
    return nb_ratio, edge_density

def window_indices(center_i: int, half_w: int, n: int) -> Tuple[int, int]:
    l = max(0, center_i - half_w)
    r = min(n, center_i + half_w + 1)
    return l, r

def topk_mean_window(arr: np.ndarray, l: int, r: int, k: int = 5) -> float:
    size = r - l
    if size <= 0: return 0.0
    kk = min(k, size)
    part = np.partition(arr[l:r], size - kk)
    return float(np.mean(part[size - kk:]))

def robust_z(x: np.ndarray) -> np.ndarray:
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    madn = mad * 1.4826
    if madn <= 1e-8: return np.zeros_like(x)
    return (x - med) / madn

def dino_diversity_score(feats: np.ndarray) -> float:
    """1 - средняя косинусная похожесть по всем парам (чем больше, тем разнообразнее)."""
    if len(feats) < 2: return 0.0
    norms = np.linalg.norm(feats, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    feats_norm = feats / norms
    sim_mat = np.dot(feats_norm, feats_norm.T)
    n = sim_mat.shape[0]
    triu_mask = np.triu_indices(n, k=1)
    if len(triu_mask[0]) == 0: return 0.0
    avg_sim = float(np.mean(sim_mat[triu_mask]))
    return 1.0 - avg_sim

def dino_temporal_var(feats: np.ndarray) -> float:
    """Temporal DINO Variance: средняя (1 - cos_sim) между соседними кадрами в окне."""
    n = len(feats)
    if n < 2: return 0.0
    norms = np.linalg.norm(feats, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    fn = feats / norms
    cos = np.sum(fn[:-1] * fn[1:], axis=1)
    diffs = 1.0 - cos
    return float(np.mean(diffs))


class DinoV2Encoder:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitl14')
        self.model.eval().to(self.device)
        self.transform = T.Compose([
            T.Resize(224, interpolation=T.InterpolationMode.BICUBIC),
            T.CenterCrop(224),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    @torch.no_grad()
    def encode_images(self, images: List[Image.Image], max_batch: Optional[int] = None) -> np.ndarray:
        """Адаптивное кодирование: режем на куски, уменьшаем bs при OOM."""
        if not images:
            return np.empty((0, 1024), dtype=np.float32)
        max_batch = max(1, int(max_batch or 64))
        feats_out = []
        i = 0
        bs = min(max_batch, len(images))
        while i < len(images):
            try:
                chunk_imgs = images[i:i+bs]
             
                batch = torch.stack([self.transform(img) for img in chunk_imgs]).to(self.device, non_blocking=True)
                if self.device == "cuda":
                    with torch.amp.autocast('cuda'):
                        feats = self.model(batch)
                else:
                    feats = self.model(batch)
                feats_out.append(feats.detach().cpu().float())
                i += bs
               
                del batch, feats
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except RuntimeError as e:
                emsg = str(e).lower()
                if ("out of memory" in emsg or "cuda error" in emsg) and bs > 1 and self.device == "cuda":
                    new_bs = max(1, bs // 2)
                    log(f"[{self.__class__.__name__}] CUDA OOM/cuda error -> уменьшаю bs: {bs} → {new_bs}")
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    bs = new_bs
                    continue
                raise
        return torch.cat(feats_out, dim=0).numpy().astype(np.float32)


class ClipEncoder:
    def __init__(self, model_name: str = "ViT-L-14", pretrained: str = "openai"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained
        )
        self.model.eval().to(self.device)
        self.tokenizer = open_clip.get_tokenizer(model_name)
        if self.device == "cuda":
            try:
                self.model = self.model.half()
            except Exception:
                pass

    @torch.no_grad()
    def encode_text(self, text: str) -> np.ndarray:
        toks = self.tokenizer([text]).to(self.device)
        if self.device == "cuda":
            with torch.amp.autocast('cuda'):
                t = self.model.encode_text(toks)
        else:
            t = self.model.encode_text(toks)
        t = t / t.norm(dim=-1, keepdim=True)
        return t.detach().cpu().float().numpy()[0].astype(np.float32)

    @torch.no_grad()
    def encode_images(self, images: List[Image.Image], max_batch: Optional[int] = None) -> np.ndarray:
        """Адаптивное кодирование: режем на куски, уменьшаем bs при OOM."""
        if not images:
            return np.empty((0, 1), dtype=np.float32)
        max_batch = max(1, int(max_batch or 64))
        feats_out = []
        i = 0
        bs = min(max_batch, len(images))
        while i < len(images):
            try:
                chunk_imgs = images[i:i+bs]
               
                batch = torch.stack([self.preprocess(im) for im in chunk_imgs]).to(self.device, non_blocking=True)
                if self.device == "cuda":
                    batch = batch.half()
                    with torch.amp.autocast('cuda'):
                        x = self.model.encode_image(batch)
                else:
                    x = self.model.encode_image(batch)
                x = x / x.norm(dim=-1, keepdim=True)
                feats_out.append(x.detach().cpu().float())
                i += bs
               
                del batch, x
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except RuntimeError as e:
                emsg = str(e).lower()
                if ("out of memory" in emsg or "cuda error" in emsg) and bs > 1 and self.device == "cuda":
                    new_bs = max(1, bs // 2)
                    log(f"[{self.__class__.__name__}] CUDA OOM/cuda error -> уменьшаю bs: {bs} → {new_bs}")
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    bs = new_bs
                    continue
                raise
        return torch.cat(feats_out, dim=0).numpy().astype(np.float32)

# ---------- ДВИЖЕНИЕ (скаляр) ----------
def _avg_motion_in_window(motion_vals: List[float], l: int, r: int) -> float:
    if r - l <= 0:
        return 0.0
    return float(np.mean(motion_vals[l:r]))



def _process_movie_with_encoders(
    mpath: str, query: str, sample_fps: int, clip_sec: float,
    smooth_sec: float, min_gap_sec: float, top_per_movie: Optional[int],
    batch: int, class_dir: str, debug_frames: bool,
    clip_enc: "ClipEncoder", dino_enc: "DinoV2Encoder",
):
    thread_id = get_thread_id()
    mname = os.path.basename(mpath)
    tqdm.write(f"[{thread_id}] 🎞️ СТАРТ: {mname}")
    start_t = time.time()
    log(f"[{thread_id}] ▶️ Начал фильм: {mname}")

  
    cap_est = cv2.VideoCapture(mpath)
    total_frames = int(cap_est.get(cv2.CAP_PROP_FRAME_COUNT))
    native_fps = cap_est.get(cv2.CAP_PROP_FPS) or 25.0
    duration_sec = total_frames / native_fps
    cap_est.release()
    total_sampled_est = max(1, int(duration_sec * sample_fps))

    qvec = clip_enc.encode_text(query)

    tss, nb_list, ed_list = [], [], []
    frames_pil = []
    sim_list, dino_feats_list = [], []
    motion_vals: List[float] = []
    prev_gray_small = None

    frame_iter = iter_sampled_frames(mpath, sample_fps)
    for frame_bgr, ts, _ in tqdm(frame_iter, total=total_sampled_est, desc=f"[{thread_id}] Кадры {mname[:20]}", leave=False):
        nb, ed = cheap_metrics(frame_bgr)
        h, w = frame_bgr.shape[:2]
        down_w = 160
        new_h = int(h * (down_w / float(max(w, 1))))
        gray_small = cv2.cvtColor(cv2.resize(frame_bgr, (down_w, max(1, new_h)), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        if prev_gray_small is None:
            motion_vals.append(0.0)
        else:
            motion_vals.append(float(np.mean(cv2.absdiff(gray_small, prev_gray_small))))
        prev_gray_small = gray_small

        frames_pil.append(bgr_to_pil(frame_bgr))
        tss.append(float(ts))
        nb_list.append(float(nb))
        ed_list.append(float(ed))

        if len(frames_pil) >= batch:
            # АДАПТИВНЫЙ ИНФЕРЕНС
            clip_feats = clip_enc.encode_images(frames_pil, max_batch=batch)
            sims = clip_feats @ qvec
            sim_list.extend(sims.tolist())

            dino_feats = dino_enc.encode_images(frames_pil, max_batch=batch).astype(np.float16)
            dino_feats_list.append(dino_feats)

            frames_pil.clear()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if frames_pil:
        clip_feats = clip_enc.encode_images(frames_pil, max_batch=batch)
        sims = clip_feats @ qvec
        sim_list.extend(sims.tolist())

        dino_feats = dino_enc.encode_images(frames_pil, max_batch=batch).astype(np.float16)
        dino_feats_list.append(dino_feats)

        frames_pil.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if not sim_list:
        tqdm.write(f"[{thread_id}] ⚠️ Нет данных: {mname}")
        log(f"[{thread_id}] ⚠️ Нет данных по фильму: {mname}")
        return [], [], []

    all_dino_feats = np.vstack(dino_feats_list).astype(np.float32)
    tss_np = np.asarray(tss, dtype=np.float32)
    nb_np = np.asarray(nb_list, dtype=np.float32)
    ed_np = np.asarray(ed_list, dtype=np.float32)
    sims_np = np.asarray(sim_list, dtype=np.float32)

    k = max(int(round(smooth_sec * sample_fps)), 1)
    sims_sm = smooth_1d(sims_np, k)

    nb_p = float(np.percentile(nb_np, 20))
    ed_p = float(np.percentile(ed_np, 20))
    nb_thr_adapt = max(ANTI_BLACK_MIN_NB, min(0.60, nb_p))
    ed_thr_adapt = max(ANTI_BLACK_MIN_ED, min(0.070, ed_p))

    thr_mean = float(np.mean(sims_sm))
    thr_std = float(np.std(sims_sm))
    thr_floor = max(THR_FLOOR_MIN, thr_mean + THR_FLOOR_KSIG * thr_std)
    auto_thr = max(thr_floor, thr_mean + THR_ALPHA * thr_std)

    rzs = robust_z(sims_sm)

    order = np.argsort(-sims_sm)
    taken = np.zeros_like(sims_sm, dtype=bool)
    min_gap_frames = max(int(round(min_gap_sec * sample_fps)), 1)

    peaks_candidates = []
    for idx in order:
        if sims_sm[idx] < auto_thr: continue
        if taken[idx]: continue
        l = max(0, idx - min_gap_frames)
        r = min(len(sims_sm), idx + min_gap_frames + 1)
        taken[l:r] = True
        peaks_candidates.append(int(idx))
        if top_per_movie and len(peaks_candidates) >= top_per_movie: break

    half_w = int(round((clip_sec / 2.0) * sample_fps))
    kept_rows, rejected_rows = [], []
    filtered_peaks = []
    dino_rejections = 0
    temporal_rejections = 0

    for pi in peaks_candidates:
        l, r = window_indices(pi, half_w, len(sims_sm))
        nb_ratio_win = float(np.mean(nb_np[l:r])) if r > l else 0.0
        ed_ratio_win = float(np.mean(ed_np[l:r])) if r > l else 0.0
        window_above_thr = float(np.mean(sims_sm[l:r] > (auto_thr - 0.002))) if r > l else 0.0
        avg_sim_topk = topk_mean_window(sims_sm, l, r, k=5)
        avg_motion_win = _avg_motion_in_window(motion_vals, l, r)
        motion_needed = max(2.0, MOTION_THRESHOLD_BASE - (ed_ratio_win - ed_thr_adapt) * 10.0)

        strict_pass = (
            (window_above_thr >= WIN_ABOVE_MIN) and
            (avg_sim_topk >= auto_thr + FAST_ACCEPT_MARGIN) and
            (nb_ratio_win >= nb_thr_adapt) and
            ((ed_ratio_win >= ed_thr_adapt) or (avg_motion_win >= motion_needed))
        )
        robust_pass = (rzs[pi] >= ROBUST_Z_MIN) and (avg_motion_win >= motion_needed * 1.15)

        if not (strict_pass or robust_pass):
            rejected_rows.append({"movie": mname, "query": query, "t_center": float(tss_np[pi]), "idx": int(pi),
                                  "stage": "rejected:window", "reason": "below thresholds"})
            continue

        dino_win = all_dino_feats[l:r]
        dino_div = dino_diversity_score(dino_win)
        temporal_var = dino_temporal_var(dino_win)

        if dino_div < DINO_DIVERSITY_THRESHOLD:
            dino_rejections += 1
            rejected_rows.append({
                "movie": mname, "query": query, "t_center": float(tss_np[pi]), "idx": int(pi),
                "stage": "rejected:dino_diversity",
                "reason": f"DINOv2 diversity too low ({dino_div:.3f} < {DINO_DIVERSITY_THRESHOLD})",
                "dino_div": float(dino_div), "temporal_var": float(temporal_var)
            })
            continue

        if (dino_div < DINO_DIV_LOW_THR) and (temporal_var < TEMPORAL_VAR_THR):
            temporal_rejections += 1
            rejected_rows.append({
                "movie": mname, "query": query, "t_center": float(tss_np[pi]), "idx": int(pi),
                "stage": "rejected:temporal_var",
                "reason": f"Low temporal dynamics ({temporal_var:.3f} < {TEMPORAL_VAR_THR}) together with low diversity ({dino_div:.3f} < {DINO_DIV_LOW_THR})",
                "dino_div": float(dino_div), "temporal_var": float(temporal_var)
            })
            continue

        filtered_peaks.append(pi)
        kept_rows.append({})

    if dino_rejections > 0:
        tqdm.write(f"[{thread_id}] 🧠 DINOv2 отсёк {dino_rejections} кандидатов в {mname} (низкая разнообразность)")
        log(f"[{thread_id}] DINOv2 отсёк {dino_rejections} кандидатов: {mname}")
    if temporal_rejections > 0:
        tqdm.write(f"[{thread_id}] 🔁 TemporalVar отсёк {temporal_rejections} кандидатов в {mname} (низкая межкадровая динамика)")
        log(f"[{thread_id}] TemporalVar отсёк {temporal_rejections} кандидатов: {mname}")

    final_peaks = sorted(filtered_peaks, key=lambda i: -sims_sm[i])
    cut_tasks, csv_rows = [], []

    for i, pi in enumerate(final_peaks, 1):
        t_center = float(tss_np[pi])
        start = max(0.0, t_center - clip_sec / 2.0)
        out_name = f"{Path(mpath).stem}_{int(start)}_{query}_{i:03d}.mp4"
        out_path = str(Path(class_dir) / out_name)
        cut_tasks.append((mpath, out_path, start, clip_sec))

        l, r = window_indices(pi, half_w, len(sims_sm))
        dino_win = all_dino_feats[l:r]
        dino_div_final = dino_diversity_score(dino_win)
        temporal_var_final = dino_temporal_var(dino_win)

        ed_mean = float(np.mean(ed_np[l:r])) if r > l else 0.0
        need_div = DIVERSITY_BASE + DIVERSITY_BOOST_MAX * min(
            1.0,
            max(0.0, (ed_mean - ed_thr_adapt) / max(ed_thr_adapt, 1e-6))
        )

        csv_rows.append({
            "outfile": out_path, "movie": mname, "start_sec": float(start), "end_sec": float(start + clip_sec),
            "t_center": float(tss_np[pi]), "frame_index": int(pi), "query": query,
            "sim_sm": float(sims_sm[pi]), "avg_sim_topk": float(topk_mean_window(sims_sm, l, r, k=5)),
            "nb_win": float(np.mean(nb_np[l:r])) if r > l else 0.0,
            "ed_win": ed_mean,
            "avg_motion_win": float(_avg_motion_in_window(motion_vals, l, r)),
            "win_above_thr": float(np.mean(sims_sm[l:r] > (auto_thr - 0.002))) if r > l else 0.0,
            "auto_thr": float(auto_thr), "thr_mean": float(thr_mean), "thr_std": float(thr_std),
            "nb_thr_adapt": float(nb_thr_adapt), "ed_thr_adapt": float(ed_thr_adapt),
            "need_div": float(need_div),
            "diversity_base": float(DIVERSITY_BASE), "motion_base": float(MOTION_THRESHOLD_BASE),
            "robust_z": float(rzs[pi]), "dino_div": float(dino_div_final),
            "temporal_var": float(temporal_var_final),
        })

    elapsed = time.time() - start_t
    tqdm.write(f"[{thread_id}] ✅ ГОТОВО: {mname} | клипов: {len(cut_tasks)}")
    log(f"[{thread_id}] ✅ Закончил фильм: {mname} | клипов: {len(cut_tasks)} | заняло: {elapsed:.1f}s")

    # уборка
    del dino_feats_list, sim_list, nb_list, ed_list, tss, motion_vals, prev_gray_small, all_dino_feats
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return cut_tasks, csv_rows, rejected_rows


_GLOBAL_MODELS: Dict[str, Any] = {"clip": None, "dino": None, "inited": False}

class _ClipDinoSingleton:
    @staticmethod
    def get() -> Tuple["ClipEncoder", "DinoV2Encoder"]:
        if not _GLOBAL_MODELS["inited"]:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            try:
                if device == "cuda":
                    torch.backends.cudnn.benchmark = True
            except Exception:
                pass
            clip_enc = ClipEncoder()
            dino_enc = DinoV2Encoder()
            _GLOBAL_MODELS["clip"] = clip_enc
            _GLOBAL_MODELS["dino"] = dino_enc
            _GLOBAL_MODELS["inited"] = True
            log(f"[WORKER-{os.getpid()}] Модели созданы: ClipEncoder id={id(clip_enc)}, DinoV2Encoder id={id(dino_enc)}; device={device}")
        return _GLOBAL_MODELS["clip"], _GLOBAL_MODELS["dino"]

def worker_process_movie(args: Dict[str, Any]):
    mpath = args["mpath"]
    query = args["query"]
    class_dir = args["class_dir"]
    clip_sec = args["clip_sec"]
    sample_fps = args["sample_fps"]
    smooth_sec = args["smooth_sec"]
    min_gap_sec = args["min_gap_sec"]
    top_per_movie = args["top_per_movie"]
    batch = args["batch"]
    debug_frames = args["debug_frames"]

    clip_enc, dino_enc = _ClipDinoSingleton.get()
    return _process_movie_with_encoders(
        mpath, query, sample_fps, clip_sec, smooth_sec, min_gap_sec, top_per_movie,
        batch, class_dir, debug_frames, clip_enc, dino_enc
    )


def _submit_cut_tasks(cut_executor: ThreadPoolExecutor, tasks: List[Tuple[str,str,float,float]]):
    futures = []
    for (src, dst, start, duration) in tasks:
        futures.append(cut_executor.submit(ffmpeg_cut, src, dst, start, duration))
    return futures


# ОСНОВНОЙ ПОИСК 


def search_once_parallel(query: str, **kwargs):
    Path(OUT_DIR).mkdir(parents=True, exist_ok=True)
    class_dir = str(Path(OUT_DIR) / query)
    Path(class_dir).mkdir(parents=True, exist_ok=True)

    movie_paths = []
    for ext in ("*.mp4", "*.mkv", "*.avi", "*.mov"):
        movie_paths.extend(Path(MOVIES_DIR).rglob(ext))
    movie_paths = sorted(map(str, movie_paths))

    if not movie_paths:
        log(f"[!] Нет фильмов в {MOVIES_DIR}")
        return pd.DataFrame()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        log(f"[INIT] CUDA доступна | GPU(0)='{torch.cuda.get_device_name(0)}' | кол-во GPU: {torch.cuda.device_count()}")
    else:
        log("[INIT] CUDA недоступна, работаю на CPU.")
    log(f"[INIT] Параллель фильмов: MAX_MOVIE_WORKERS={MAX_MOVIE_WORKERS} | Параллель ffmpeg: MAX_FFMPEG_WORKERS={MAX_FFMPEG_WORKERS}")

    tasks = [{
        "mpath": mpath,
        "query": query,
        "class_dir": class_dir,
        "clip_sec": CLIP_SEC,
        "sample_fps": SAMPLE_FPS,
        "smooth_sec": SMOOTH_SEC,
        "min_gap_sec": MIN_GAP_SEC,
        "top_per_movie": TOP_PER_MOV,
        "batch": BATCH,
        "debug_frames": DEBUG_FRAMES,
    } for mpath in movie_paths]

    all_csv_rows: List[Dict[str, Any]] = []
    all_rej_rows: List[Dict[str, Any]] = []
    cut_futures_map: Dict[str, Any] = {}
    successful_outfiles: set = set()

    results_path = Path(OUT_DIR) / f"results_{query}.csv"
    

    with ThreadPoolExecutor(max_workers=MAX_FFMPEG_WORKERS) as cut_executor:
        with ProcessPoolExecutor(max_workers=MAX_MOVIE_WORKERS) as movie_executor:
            fut2movie = {movie_executor.submit(worker_process_movie, t): t["mpath"] for t in tasks}

            for fut in tqdm(as_completed(fut2movie), total=len(fut2movie), desc="Фильмы обработаны"):
                mpath = fut2movie[fut]
                mname = os.path.basename(mpath)
                try:
                    cut_tasks, csv_rows, rej_rows = fut.result()
                except Exception as e:
                    log(f"[ERROR] {mname}: {e}")
                    continue

                log(f"[OK] {mname}: кандидатов к резке={len(cut_tasks)} | принятых={len(csv_rows)} | отклонённых={len(rej_rows)}")
                if cut_tasks:
                    log(f"[CUT][START] {mname}: отправляю {len(cut_tasks)} задач в ffmpeg пул")
                    futures = _submit_cut_tasks(cut_executor, cut_tasks)
                    for task, f in zip(cut_tasks, futures):
                        outfile = task[1]
                        cut_futures_map[outfile] = f

                all_csv_rows.extend(csv_rows)
                all_rej_rows.extend(rej_rows)

        log("[CUT] Жду завершения всех операций ffmpeg ...")
        for outfile, f in tqdm(list(cut_futures_map.items()), total=len(cut_futures_map), desc="Резка клипов"):
            try:
                f.result()
                successful_outfiles.add(outfile)
            except Exception as e:
                log(f"[CUT][FAIL] {outfile}: {e}")

    final_rows = [row for row in all_csv_rows if row.get("outfile") in successful_outfiles]
    df_full = pd.DataFrame(final_rows)

  
    keep_cols = ["outfile", "start_sec", "end_sec", "query"]
    if not df_full.empty:
        for col in keep_cols:
            if col not in df_full.columns:
                df_full[col] = np.nan

        df_meta = df_full[keep_cols].copy()

     
        df_meta["start_sec"] = df_meta["start_sec"].astype(float).round(3)
        df_meta["end_sec"]   = df_meta["end_sec"].astype(float).round(3)

        df_meta.to_csv(results_path, index=False, encoding="utf-8")
        log(f"[OK] Сохранено: {results_path} | Клипов успешно вырезано: {len(df_meta)}")
    else:
        pd.DataFrame(columns=keep_cols).to_csv(results_path, index=False, encoding="utf-8")
        log(f"[OK] Сохранено пустой результат: {results_path} (клипы не найдены)")

    # очистка
    del all_csv_rows, cut_futures_map
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return df_meta if 'df_meta' in locals() else pd.DataFrame(columns=keep_cols)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print('Использование: python video_search.py "<запрос>"')
        sys.exit(1)
    query = sys.argv[1]
    search_once_parallel(query)
