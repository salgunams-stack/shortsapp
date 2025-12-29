import streamlit as st
import cv2
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
import yt_dlp
import os
import time
from youtube_transcript_api import YouTubeTranscriptApi

# --- 페이지 설정 ---
st.set_page_config(page_title="Shorts AI Master Lab", layout="wide", page_icon="🧪")
st.title("🧪 YouTube Shorts AI 마스터 분석기")
st.markdown("Vision(편집 호흡) + Audio(텐션) + NLP(대본)를 통합 분석합니다.")

# --- 파일 정리 함수 ---
def cleanup_files(file_path):
    if os.path.exists(file_path):
        os.remove(file_path)

# --- 1. 영상 다운로드 (yt-dlp) ---
# --- 1. 영상 다운로드 (yt-dlp) : 수정된 버전 ---
def download_video(url):
    # 브라우저인 척 위장하는 헤더 설정
    ydl_opts = {
        'format': 'best[ext=mp4]/best',  # MP4 포맷 우선
        'outtmpl': 'temp_video.%(ext)s',
        'quiet': True,
        'no_warnings': True,
        'overwrites': True,
        # 봇 탐지 회피를 위한 User-Agent 설정
        'http_headers': {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
            'Referer': 'https://www.youtube.com/'
        },
        # 에러 발생 시 멈추지 않고 진행
        'ignoreerrors': True 
    }
    
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            
            # 다운로드 실패 시 처리
            if not info:
                raise Exception("유튜브가 다운로드를 거부했습니다 (Bot 탐지).")
            
            # 파일이 실제로 존재하는지 확인
            filename = "temp_video.mp4"
            if not os.path.exists(filename) or os.path.getsize(filename) == 0:
                 # 포맷이 달라서 이름이 다를 수 있으니 확인
                if 'entries' not in info:
                    filename = ydl.prepare_filename(info)
                
                if not os.path.exists(filename) or os.path.getsize(filename) == 0:
                    raise Exception("다운로드된 파일이 비어있습니다.")

            return filename, info.get('duration', 0), info.get('id')
            
    except Exception as e:
        # 에러 메시지를 호출한 곳으로 던짐
        raise Exception(f"다운로드 실패: {str(e)}")
# --- 2. Vision 분석 (OpenCV): 장면 전환 감지 ---
def analyze_vision(video_path):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    prev_frame = None
    scene_changes = 0
    diffs = []
    
    # 처리 속도를 위해 5프레임마다 하나씩 검사
    step = 5 
    
    for i in range(0, frame_count, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ret, frame = cap.read()
        if not ret: break
        
        # 흑백 변환 및 크기 축소 (속도 최적화)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (64, 64))
        
        if prev_frame is not None:
            # 이전 프레임과 현재 프레임의 차이 계산
            score = np.mean(np.abs(gray - prev_frame))
            diffs.append(score)
            
            # 차이가 15(임계값) 이상이면 장면 전환으로 간주
            if score > 15:
                scene_changes += 1
        
        prev_frame = gray
        
    cap.release()
    
    # 편집 속도 계산
    duration = frame_count / fps
    cuts_per_min = (scene_changes * (60 / duration)) if duration > 0 else 0
    
    return scene_changes, cuts_per_min, diffs

# --- 3. Audio 분석 (Librosa): 오디오 에너지 ---
def analyze_audio(video_path):
    # 영상에서 오디오 로드 (처음 60초만 분석)
    y, sr = librosa.load(video_path, duration=60)
    
    # RMS (에너지/볼륨) 계산
    rms = librosa.feature.rms(y=y)[0]
    times = librosa.times_like(rms)
    
    return times, rms, np.mean(rms)

# --- 메인 UI ---
url = st.text_input("분석할 Shorts 링크 입력", placeholder="https://www.youtube.com/shorts/...")

if st.button("AI 정밀 분석 시작 🧬"):
    if not url:
        st.error("링크를 입력하세요.")
    else:
        status = st.empty()
        progress = st.progress(0)
        
        try:
            # 1. 다운로드
            status.text("📥 영상을 다운로드 중입니다... (AI 분석용)")
            video_path, duration, video_id = download_video(url)
            progress.progress(30)
            
            # 2. Vision 분석
            status.text("👁️ Vision AI가 영상을 시청 중입니다... (컷 편집 분석)")
            cuts, cuts_per_min, diffs = analyze_vision(video_path)
            progress.progress(60)
            
            # 3. Audio 분석
            status.text("👂 Audio AI가 소리를 듣고 있습니다... (텐션/파형 분석)")
            times, audio_rms, avg_vol = analyze_audio(video_path)
            progress.progress(90)
            
            # 4. 자막 추출
            transcript = ""
            try:
                ts_list = YouTubeTranscriptApi.get_transcript(video_id, languages=['ko', 'en'])
                transcript = " ".join([t['text'] for t in ts_list])
            except:
                transcript = "(자막 없음)"
            
            progress.progress(100)
            status.success("분석 완료!")
            
            # --- 결과 리포트 ---
            st.divider()
            
            # [섹션 1] 요약 대시보드
            col1, col2, col3 = st.columns(3)
            col1.metric("⏱️ 영상 길이", f"{int(duration)}초")
            col1.caption("짧을수록 완주율에 유리할 수 있음")
            
            col2.metric("✂️ 장면 전환(컷)", f"{cuts}회")
            col2.caption(f"분당 약 {int(cuts_per_min)}회 전환")
            
            tension_label = "높음 🔥" if avg_vol > 0.1 else "보통 😐"
            col3.metric("🔊 평균 텐션(볼륨)", tension_label)
            col3.caption("초반 후킹 강도 추정")

            # [섹션 2] 상세 그래프 (탭)
            tab1, tab2, tab3 = st.tabs(["👁️ 시각(편집 호흡)", "🔊 청각(오디오 파형)", "📜 대본(내용)"])
            
            with tab1:
                st.subheader("편집 호흡 분석")
                st.markdown("""
                - 그래프가 **위로 솟구친 부분**이 장면이 바뀐(Cut) 지점입니다.
                - 피크가 많을수록 **화면 전환이 빠르고 지루할 틈이 없는 영상**입니다.
                """)
                fig_v, ax_v = plt.subplots(figsize=(10, 3))
                ax_v.plot(diffs, color='#ff4b4b', linewidth=1)
                ax_v.set_title("Frame Difference (Visual Pacing)", fontsize=10)
                ax_v.axis('off')
                st.pyplot(fig_v)
                
                if cuts_per_min > 30:
                    st.info("🚀 **빠른 호흡!** 2초마다 장면이 바뀌는 다이내믹한 편집입니다. (숏폼 트렌드 적합)")
                else:
                    st.info("🐢 **차분한 호흡.** 설명 중심이거나 롱테이크 영상일 수 있습니다.")

            with tab2:
                st.subheader("오디오 에너지(텐션) 분석")
                st.markdown("""
                - **초반 0~5초 구간**의 그래프가 높다면 '오프닝 후킹'이 강한 것입니다.
                - 빈 공간(0에 가까운 곳)이 적을수록 '오디오가 꽉 찬' 영상입니다.
                """)
                fig_a, ax_a = plt.subplots(figsize=(10, 3))
                ax_a.plot(times, audio_rms, color='#4b9eff', linewidth=1)
                ax_a.fill_between(times, audio_rms, alpha=0.3, color='#4b9eff')
                ax_a.set_xlim(0, duration)
                ax_a.set_title("Audio Loudness/Energy", fontsize=10)
                ax_a.axis('off')
                st.pyplot(fig_a)

            with tab3:
                st.subheader("추출된 스크립트")
                st.text_area("내용", transcript, height=200)

            # 파일 정리
            cleanup_files(video_path)
            
        except Exception as e:
            st.error(f"분석 중 오류 발생: {e}")
            # 에러 발생 시 파일 정리 시도

            if 'video_path' in locals(): cleanup_files(video_path)
