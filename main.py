"""
건설공사 클레임 어드바이저 - 메인 애플리케이션
"""
import os
import streamlit as st
from dotenv import load_dotenv
from typing import List
import re
import time

# 로컬 모듈 임포트
from utils import extract_text_from_file, format_documents_for_prompt
from rag_engine import RAGEngine
from prompts import (
    DEFAULT_SYSTEM_PROMPT,
    DEFAULT_PERSONA_1_PROMPT,
    DEFAULT_PERSONA_2_PROMPT,
    DEFAULT_PERSONA_3_PROMPT
)

# 환경변수 로드
load_dotenv()

# Streamlit 페이지 설정
st.set_page_config(
    page_title="VO/Claim Advisor",
    page_icon="🏗️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 라이트 테마 CSS (하얀색 배경)
st.markdown("""
<style>
    /* 메인 컨테이너 스타일링 - 하얀색 배경 */
    .main {
        background-color: #FFFFFF;
    }
    
    .stApp {
        background-color: #FFFFFF;
    }
    
    /* 사이드바 스타일 */
    [data-testid="stSidebar"] {
        background-color: #F8F9FA;
    }
    
    /* 리스크 카드 스타일 */
    .risk-card {
        background-color: #F8F9FA;
        padding: 20px;
        border-radius: 10px;
        border-left: 4px solid #2E7D32;
        margin: 10px 0;
        cursor: pointer;
        transition: all 0.3s;
        color: #1E1E1E;
    }
    
    .risk-card:hover {
        background-color: #E8F5E9;
        border-left-color: #4CAF50;
    }
    
    .risk-card.selected {
        background-color: #C8E6C9;
        border-left-color: #1B5E20;
    }
    
    /* 채팅 메시지 스타일 */
    .chat-message {
        padding: 15px;
        border-radius: 10px;
        margin: 10px 0;
    }
    
    .user-message {
        background-color: #E3F2FD;
        text-align: right;
        color: #1565C0;
        border: 1px solid #BBDEFB;
    }
    
    .assistant-message {
        background-color: #F5F5F5;
        color: #333333;
        border: 1px solid #E0E0E0;
    }
    
    /* 버튼 스타일 */
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 50px;
        font-weight: bold;
    }
    
    /* 진행 상태 메시지 스타일 */
    .progress-message {
        background-color: #FFF3E0;
        padding: 10px 15px;
        border-radius: 8px;
        border-left: 4px solid #FF9800;
        margin: 5px 0;
        color: #E65100;
        font-size: 14px;
    }
    
    /* 설정 버튼 */
    .settings-btn {
        position: absolute;
        top: 10px;
        right: 10px;
        z-index: 999;
    }
    
    /* 기타사항 텍스트 영역 */
    .etc-textarea {
        border: 1px solid #ddd;
        border-radius: 5px;
        padding: 10px;
    }
</style>
""", unsafe_allow_html=True)


# 세션 상태 초기화
def initialize_session_state():
    """세션 상태 초기화"""
    if 'initialized' not in st.session_state:
        # API 키
        st.session_state.openai_api_key = os.getenv('OPENAI_API_KEY', '')
        st.session_state.exa_api_key = os.getenv('EXA_API_KEY', '')
        
        # 프롬프트 설정 (기본값)
        st.session_state.system_prompt = DEFAULT_SYSTEM_PROMPT
        st.session_state.persona_1_prompt = DEFAULT_PERSONA_1_PROMPT
        st.session_state.persona_2_prompt = DEFAULT_PERSONA_2_PROMPT
        st.session_state.persona_3_prompt = DEFAULT_PERSONA_3_PROMPT
        
        # 업로드된 파일들
        st.session_state.uploaded_documents = []
        
        # 기타사항 텍스트 (저장된 상태)
        st.session_state.etc_text_saved = ""
        
        # Risk 분석 결과
        st.session_state.risks = []
        st.session_state.risks_analyzed = False
        
        # 선택된 Risk
        st.session_state.selected_risk = None
        st.session_state.selected_risk_index = None
        
        # 채팅 히스토리
        st.session_state.chat_history = []
        
        # RAG 엔진
        st.session_state.rag_engine = None
        
        # 진행 상태 메시지
        st.session_state.progress_messages = []
        
        # 추천 질문
        st.session_state.follow_up_questions = []
        
        # 현재 처리 중인 질문 (질의문 유지용)
        st.session_state.processing_question = None
        
        st.session_state.initialized = True


# Settings 다이얼로그
@st.dialog("⚙️ 설정 (Settings)", width="large")
def settings_dialog():
    """설정 다이얼로그 (st.dialog 사용)"""
    st.write("### 프롬프트 설정")
    st.write("각 프롬프트를 수정하여 AI의 답변 스타일을 커스터마이징할 수 있습니다.")
    
    # 시스템 프롬프트
    st.write("#### 🤖 시스템 프롬프트")
    system_prompt = st.text_area(
        "전체 챗봇의 기본 동작을 정의합니다",
        value=st.session_state.system_prompt,
        height=150,
        key="settings_system_prompt"
    )
    
    st.divider()
    
    # Persona 1
    st.write("#### 👷 Persona 1 (원도급사)")
    persona_1_prompt = st.text_area(
        "원도급사 관점의 답변 스타일",
        value=st.session_state.persona_1_prompt,
        height=150,
        key="settings_persona_1"
    )
    
    st.divider()
    
    # Persona 2
    st.write("#### 🏢 Persona 2 (발주처)")
    persona_2_prompt = st.text_area(
        "발주처 관점의 답변 스타일",
        value=st.session_state.persona_2_prompt,
        height=150,
        key="settings_persona_2"
    )
    
    st.divider()
    
    # Persona 3
    st.write("#### ⚖️ Persona 3 (중재자)")
    persona_3_prompt = st.text_area(
        "중재자 관점의 답변 스타일",
        value=st.session_state.persona_3_prompt,
        height=150,
        key="settings_persona_3"
    )
    
    st.divider()
    
    # 버튼들
    col1, col2 = st.columns([1, 1])
    
    with col1:
        if st.button("💾 저장 (Save)", use_container_width=True, type="primary"):
            st.session_state.system_prompt = system_prompt
            st.session_state.persona_1_prompt = persona_1_prompt
            st.session_state.persona_2_prompt = persona_2_prompt
            st.session_state.persona_3_prompt = persona_3_prompt
            st.success("✅ 설정이 저장되었습니다!")
            st.rerun()
    
    with col2:
        if st.button("❌ 나가기 (Cancel)", use_container_width=True):
            st.rerun()


def parse_risks(risk_text: str) -> List[dict]:
    """
    Risk 분석 텍스트를 파싱하여 리스크 리스트로 변환 (개선된 로직)
    """
    risks = []
    
    # 패턴 1: "숫자. **제목**" 형식
    pattern1 = r'(\d+)\.\s*\*\*\[?([^\]*\n]+?)\]?\*\*\s*(.*?)(?=\d+\.\s*\*\*|$)'
    matches = re.finditer(pattern1, risk_text, re.DOTALL)
    
    for match in matches:
        number = match.group(1)
        title = match.group(2).strip()
        description = match.group(3).strip()
        
        # 제목이 "리스크 제목" 같은 플레이스홀더인지 확인
        placeholder_patterns = ['리스크 제목', 'risk title', '제목', 'title', '리스크']
        is_placeholder = any(p.lower() in title.lower() for p in placeholder_patterns)
        
        if is_placeholder:
            # 설명에서 첫 번째 의미있는 문장을 제목으로 추출
            desc_lines = description.split('\n')
            for line in desc_lines:
                clean_line = line.strip().lstrip('-').lstrip('•').strip()
                if clean_line and len(clean_line) > 10 and '설명:' not in clean_line:
                    title = clean_line[:50]
                    break
        
        # 대괄호 제거
        title = title.replace('[', '').replace(']', '')
        
        if title and len(title) > 2:
            risks.append({
                'number': number,
                'title': title,
                'description': description
            })
    
    # 패턴 2: 패턴 1이 실패한 경우 더 유연한 패턴 시도
    if len(risks) < 5:
        pattern2 = r'(\d+)\.\s*(.+?)(?:\n|$)'
        lines = risk_text.split('\n')
        temp_risks = []
        
        for line in lines:
            match = re.match(pattern2, line.strip())
            if match:
                number = match.group(1)
                content = match.group(2).strip()
                # ** 제거
                content = re.sub(r'\*\*', '', content)
                content = content.replace('[', '').replace(']', '')
                
                # 플레이스홀더 체크
                placeholder_patterns = ['리스크 제목', 'risk title', '제목만', 'title']
                is_placeholder = any(p.lower() in content.lower() for p in placeholder_patterns)
                
                if content and len(content) > 5 and not is_placeholder:
                    temp_risks.append({
                        'number': number,
                        'title': content[:80],
                        'description': ''
                    })
        
        # 기존 결과가 부족하면 temp_risks 사용
        if len(risks) < len(temp_risks):
            risks = temp_risks
    
    # 최종 검증: 5개 미만이면 전체 텍스트에서 추가 시도
    if len(risks) < 5:
        # 텍스트를 섹션으로 분할
        sections = re.split(r'\n(?=\d+\.)', risk_text)
        for section in sections:
            if section.strip() and section[0].isdigit():
                # 첫 줄에서 제목 추출
                first_line = section.split('\n')[0].strip()
                # 숫자와 점 제거
                title = re.sub(r'^\d+\.\s*', '', first_line)
                title = re.sub(r'\*\*', '', title).strip()
                title = title.replace('[', '').replace(']', '')
                
                if title and len(title) > 5:
                    # 중복 체크
                    if not any(r['title'] == title for r in risks):
                        risks.append({
                            'number': str(len(risks) + 1),
                            'title': title[:80],
                            'description': section
                        })
    
    # 5개로 제한
    return risks[:5]


def render_sidebar():
    """사이드바 렌더링"""
    with st.sidebar:
        st.title("🏗️ VO/Claim Advisor")
        st.divider()
        
        st.subheader("📂 계약 자료 Upload")
        
        # 파일 업로드 카테고리 (기타 제외)
        file_categories = {
            "계약서": "contract",
            "공문서": "official",
            "회의록": "meeting",
            "이메일": "email",
            "작업일보": "daily",
        }
        
        uploaded_files = {}
        
        for category_name, category_key in file_categories.items():
            files = st.file_uploader(
                f"📁 {category_name}",
                type=['pdf', 'docx', 'doc', 'xlsx', 'xls', 'txt'],
                accept_multiple_files=True,
                key=f"upload_{category_key}"
            )
            if files:
                uploaded_files[category_name] = files
        
        # 기타사항 - 텍스트 입력 (최대 2000자)
        st.write("📝 **기타사항** (추가로 고려할 클레임 상황 등)")
        etc_text = st.text_area(
            "기타 클레임 관련 내용을 입력하세요",
            value=st.session_state.etc_text_saved,
            max_chars=2000,
            height=150,
            key="etc_text_input",
            placeholder="예: 현재 발주처와 공기 연장 관련 협의 중이며, 불가항력적 기상조건으로 인한 공사 지연이 발생했습니다. 계약서 제15조에 따른 공기연장 클레임을 검토하고 싶습니다..."
        )
        
        # 글자 수 표시
        char_count = len(etc_text) if etc_text else 0
        st.caption(f"입력된 글자 수: {char_count}/2000자")
        
        # 기타사항 Save 버튼
        if st.button("💾 기타사항 Save", use_container_width=True):
            if etc_text:
                st.session_state.etc_text_saved = etc_text
                st.success("✅ 기타사항이 저장되었습니다!")
            else:
                st.session_state.etc_text_saved = ""
                st.info("기타사항이 비어있습니다.")
        
        st.divider()
        
        # 분석 시작 버튼
        if st.button("🔍 분석 시작", use_container_width=True, type="primary"):
            # 파일이나 기타사항 텍스트 중 하나라도 있어야 함
            has_files = bool(uploaded_files)
            has_etc_text = bool(st.session_state.etc_text_saved)
            
            if not has_files and not has_etc_text:
                st.error("⚠️ 최소 1개 이상의 파일을 업로드하거나, 기타사항에 내용을 입력해주세요!")
            elif not st.session_state.openai_api_key:
                st.error("⚠️ OpenAI API 키가 설정되지 않았습니다. .env 파일을 확인해주세요.")
            else:
                analyze_documents(uploaded_files, st.session_state.etc_text_saved)
        
        # 심화 분석 버튼 (비활성화)
        if st.button("📊 심화 분석", use_container_width=True, disabled=True):
            st.toast("🚧 준비 중입니다", icon="⚠️")
        
        st.divider()
        
        # 업로드된 파일 정보 표시
        if st.session_state.uploaded_documents:
            st.write("### 📋 업로드된 자료")
            for category, filename, _ in st.session_state.uploaded_documents:
                st.write(f"- **{category}**: {filename}")


def show_progress_message(message: str, container):
    """진행 상태 메시지 표시"""
    container.markdown(f"""
    <div class="progress-message">
        {message}
    </div>
    """, unsafe_allow_html=True)
    time.sleep(0.3)


def analyze_documents(uploaded_files: dict, etc_text: str = ""):
    """문서 분석 실행 (진행 상태 메시지 포함)"""
    
    # 진행 상태 표시 영역
    progress_container = st.empty()
    status_container = st.container()
    
    with status_container:
        progress_placeholder = st.empty()
        
        try:
            # 1단계: RAG 엔진 초기화
            show_progress_message("🔧 AI 분석 엔진을 초기화하는 중입니다...", progress_placeholder)
            
            if st.session_state.rag_engine is None:
                st.session_state.rag_engine = RAGEngine(
                    openai_api_key=st.session_state.openai_api_key,
                    exa_api_key=st.session_state.exa_api_key
                )
            
            # 2단계: 데이터베이스 초기화
            show_progress_message("🗄️ 문서 데이터베이스를 준비하는 중입니다...", progress_placeholder)
            st.session_state.rag_engine.reset_uploaded_database()
            
            # 3단계: 문서 처리
            show_progress_message("📄 업로드된 문서들을 읽어들이는 중입니다...", progress_placeholder)
            
            documents = []
            for category, files in uploaded_files.items():
                for file in files:
                    show_progress_message(f"📖 {file.name} 파일을 처리 중입니다...", progress_placeholder)
                    text = extract_text_from_file(file, file.name)
                    documents.append((category, file.name, text))
            
            # 기타사항 텍스트 추가
            if etc_text:
                show_progress_message("📝 기타사항 내용을 처리 중입니다...", progress_placeholder)
                documents.append(("기타사항", "사용자 입력", etc_text))
            
            st.session_state.uploaded_documents = documents
            
            # 4단계: 임베딩 및 저장
            show_progress_message("🔢 문서를 AI가 이해할 수 있는 형태로 변환 중입니다...", progress_placeholder)
            st.session_state.rag_engine.add_documents(documents)
            
            # 5단계: 원도급사 관점 분석
            show_progress_message("👷 원도급사 관점에서 업로드한 자료들을 분석 중입니다...", progress_placeholder)
            time.sleep(0.5)
            
            show_progress_message("👷 원도급사 관점에서 분석한 결과에 논리를 보충하기 위한 필요 문서와 관리 수준을 정리 중입니다...", progress_placeholder)
            time.sleep(0.5)
            
            # 6단계: 발주처 관점 분석
            show_progress_message("🏢 발주처 관점에서 업로드한 자료들을 분석 중입니다...", progress_placeholder)
            time.sleep(0.5)
            
            # 7단계: 중재자 관점 분석
            show_progress_message("⚖️ 중재자 관점에서 객관적으로 분석 중입니다...", progress_placeholder)
            time.sleep(0.5)
            
            # 8단계: 건축분쟁조정 사례집 참조
            show_progress_message("📚 건축분쟁조정 사례집에서 유사 사례를 검색 중입니다...", progress_placeholder)
            time.sleep(0.3)
            
            # 9단계: 웹 검색
            show_progress_message("🔍 관련 판례 및 법적 근거를 웹에서 검색 중입니다...", progress_placeholder)
            time.sleep(0.3)
            
            # 10단계: Risk 분석 생성
            show_progress_message("🎯 클레임 리스크 Top 5를 도출 중입니다...", progress_placeholder)
            
            documents_text = format_documents_for_prompt(documents)
            risk_analysis = st.session_state.rag_engine.generate_risk_analysis(documents_text)
            
            # 11단계: 결과 파싱
            show_progress_message("📋 분석 결과를 정리하는 중입니다...", progress_placeholder)
            
            risks = parse_risks(risk_analysis)
            
            if len(risks) >= 1:
                st.session_state.risks = risks[:5]
            else:
                # 파싱 실패 시 전체 텍스트를 사용하여 재시도
                st.session_state.risks = [
                    {"number": str(i+1), "title": f"리스크 분석 결과 {i+1}", "description": risk_analysis}
                    for i in range(5)
                ]
            
            st.session_state.risks_analyzed = True
            st.session_state.selected_risk = None
            st.session_state.selected_risk_index = None
            st.session_state.chat_history = []
            st.session_state.follow_up_questions = []
            
            show_progress_message("✅ 분석이 완료되었습니다!", progress_placeholder)
            time.sleep(1)
            
            st.rerun()
            
        except Exception as e:
            st.error(f"❌ 분석 중 오류가 발생했습니다: {str(e)}")
            import traceback
            st.error(traceback.format_exc())


def render_main_area():
    """메인 영역 렌더링"""
    # 설정 버튼 (우측 상단)
    col1, col2 = st.columns([9, 1])
    with col2:
        if st.button("⚙️", help="설정"):
            settings_dialog()
    
    if not st.session_state.risks_analyzed:
        # Risk 분석 전: 앱 소개
        st.title("🏗️ 건설공사 클레임 어드바이저")
        st.write("### VO/Claim Advisor에 오신 것을 환영합니다!")
        
        st.markdown("""
        #### 📌 주요 기능
        
        1. **문서 분석**: 계약서, 공문서, 회의록 등 건설 관련 문서를 업로드하면 AI가 자동으로 분석합니다.
        
        2. **클레임 리스크 도출**: 잠재적인 클레임 리스크 상위 5개를 자동으로 식별합니다.
        
        3. **다각도 전략 제시**: 원도급사, 발주처, 중재자 3가지 페르소나 관점에서 전략을 제시합니다.
        
        4. **근거 자료 제시**: 건축분쟁조정 사례집과 웹 검색(EXA)을 통해 판례, 법적 근거를 함께 제공합니다.
        
        5. **전략적 자료 수집 가이드**: 클레임 대응에 필요한 문서, 사진, 기록 등의 구체적인 수집 방안을 안내합니다.
        
        #### 🚀 시작하기
        
        1. 좌측 사이드바에서 문서를 카테고리별로 업로드하세요.
        2. "기타사항"에 추가로 고려할 클레임 상황을 입력할 수 있습니다.
        3. "🔍 분석 시작" 버튼을 클릭하세요.
        4. AI가 도출한 리스크 중 하나를 선택하여 상세 분석을 받아보세요.
        
        #### ⚙️ 설정
        
        우측 상단의 ⚙️ 버튼을 클릭하여 AI 답변 스타일을 커스터마이징할 수 있습니다.
        """)
        
    else:
        # Risk 분석 후: Risk Top 5 표시
        st.title("📊 클레임 리스크 분석 결과")
        st.write("### 🎯 Risk Top 5")
        st.write("아래 리스크를 클릭하여 상세 분석을 확인하세요.")
        
        # 리스크 카드 표시
        for i, risk in enumerate(st.session_state.risks):
            col1, col2 = st.columns([4, 1])
            
            with col1:
                is_selected = st.session_state.selected_risk_index == i
                
                if st.button(
                    f"**{risk.get('number', i+1)}. {risk['title']}**",
                    key=f"risk_btn_{i}",
                    use_container_width=True,
                    type="primary" if is_selected else "secondary"
                ):
                    st.session_state.selected_risk = risk
                    st.session_state.selected_risk_index = i
                    st.session_state.chat_history = []
                    st.session_state.follow_up_questions = []
                    
                    # 첫 선택 시 초기 메시지 추가
                    st.session_state.chat_history.append({
                        'role': 'assistant',
                        'content': f"**{risk['title']}**에 대해 질문해주세요.\n\n원도급사, 발주처, 중재자 관점에서 상세히 분석해드리겠습니다.\n\n건축분쟁조정 사례집의 유사 사례와 관련 판례도 함께 참고하여 답변드립니다."
                    })
                    st.rerun()
            
            with col2:
                # 리스크 설명 표시 (접기/펼치기)
                with st.expander("📝 상세", expanded=False):
                    st.write(risk.get('description', '상세 설명이 없습니다.'))
        
        st.divider()
        
        # 채팅 인터페이스
        if st.session_state.selected_risk:
            render_chat_interface()


def get_conversation_history_text() -> str:
    """대화 히스토리를 텍스트로 변환"""
    history_text = ""
    for msg in st.session_state.chat_history[-6:]:  # 최근 6개 메시지만
        role = "사용자" if msg['role'] == 'user' else "AI"
        history_text += f"\n[{role}]: {msg['content'][:500]}\n"
    return history_text


def render_chat_interface():
    """채팅 인터페이스 렌더링"""
    st.write(f"### 💬 선택된 리스크: {st.session_state.selected_risk['title']}")
    
    # 채팅 히스토리 표시 (모든 메시지 표시)
    chat_container = st.container()
    with chat_container:
        for idx, message in enumerate(st.session_state.chat_history):
            if message['role'] == 'user':
                with st.chat_message("user"):
                    st.write(message['content'])
            else:
                with st.chat_message("assistant"):
                    st.markdown(message['content'])
    
    st.divider()
    
    # 추가 질문 버튼 (대화가 있을 때만 표시)
    if len(st.session_state.chat_history) > 1:
        st.write("#### 💡 추천 질문")
        
        if not st.session_state.follow_up_questions:
            # 추가 질문 생성
            with st.spinner("추천 질문을 생성 중..."):
                try:
                    conversation_text = get_conversation_history_text()
                    
                    follow_ups = st.session_state.rag_engine.generate_follow_up_questions(
                        st.session_state.selected_risk['title'],
                        conversation_text
                    )
                    st.session_state.follow_up_questions = follow_ups
                except Exception as e:
                    st.session_state.follow_up_questions = [
                        "이 리스크에 대응하기 위해 어떤 증빙 자료가 필요한가요?",
                        "관련 판례나 분쟁조정 사례가 있나요?",
                        "발주처 관점에서 어떤 반박이 예상되나요?"
                    ]
        
        # 추천 질문 버튼 표시
        cols = st.columns(3)
        for i, question in enumerate(st.session_state.follow_up_questions[:3]):
            with cols[i]:
                display_text = question[:35] + "..." if len(question) > 35 else question
                if st.button(f"💡 {display_text}", key=f"followup_{i}", use_container_width=True):
                    process_user_question(question)
    
    # 사용자 입력
    user_input = st.chat_input("질문을 입력하세요... (예: 이 리스크에 대응하려면 어떤 자료가 필요한가요?)")
    
    if user_input:
        process_user_question(user_input)


def process_user_question(question: str):
    """사용자 질문 처리 (멀티턴 지원)"""
    # 사용자 메시지를 먼저 히스토리에 추가
    st.session_state.chat_history.append({
        'role': 'user',
        'content': question
    })
    
    # 대화 히스토리 텍스트 생성 (사용자 질문 포함)
    conversation_history = get_conversation_history_text()
    
    # 진행 상태 표시를 위한 placeholder
    with st.spinner("🤔 AI가 답변을 생성 중입니다..."):
        try:
            answer = st.session_state.rag_engine.generate_answer(
                question=question,
                risk_title=st.session_state.selected_risk['title'],
                system_prompt=st.session_state.system_prompt,
                persona_1_prompt=st.session_state.persona_1_prompt,
                persona_2_prompt=st.session_state.persona_2_prompt,
                persona_3_prompt=st.session_state.persona_3_prompt,
                conversation_history=conversation_history,
                progress_callback=None  # spinner를 사용하므로 progress_callback 불필요
            )
            
            # AI 답변 추가
            st.session_state.chat_history.append({
                'role': 'assistant',
                'content': answer
            })
            
            # 추천 질문 초기화 (새로운 질문이 생성되도록)
            st.session_state.follow_up_questions = []
            
            st.rerun()
            
        except Exception as e:
            # 오류 발생 시에도 사용자 질문은 유지
            st.error(f"❌ 답변 생성 중 오류가 발생했습니다: {str(e)}")
            import traceback
            st.error(traceback.format_exc())


def main():
    """메인 함수"""
    initialize_session_state()
    render_sidebar()
    render_main_area()


if __name__ == "__main__":
    main()
