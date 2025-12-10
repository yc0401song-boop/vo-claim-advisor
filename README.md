# 🏗️ 건설공사 클레임 어드바이저 (VO/Claim Advisor)

건설 관련 문서를 분석하여 클레임 리스크를 도출하고, 3가지 페르소나(원도급사, 발주처, 중재자) 관점에서 전략을 제시하는 AI 챗봇 서비스입니다.

## 📋 주요 기능

- **📄 문서 분석**: PDF, DOCX, XLSX 등 다양한 형식의 건설 문서 업로드 및 분석
- **🎯 리스크 도출**: AI가 자동으로 클레임 리스크 Top 5 추출
- **👥 다각도 전략**: 원도급사, 발주처, 중재자 3가지 관점에서 상세 전략 제시
- **📚 사례집 참조**: 건축분쟁조정 사례집을 사전 임베딩하여 유사 사례 자동 검색
- **🔍 웹 검색**: EXA Search를 통한 판례, 법적 근거 자동 검색
- **📝 자료 수집 가이드**: 클레임 대응에 필요한 문서, 사진, 기록 등의 구체적 수집 방안 안내

## 🛠️ 기술 스택

- **Frontend**: Streamlit 1.34.0+
- **LLM**: OpenAI GPT-4o (via LangChain)
- **Vector DB**: ChromaDB (로컬 저장)
- **Search**: EXA Search API
- **Document Processing**: PyPDF, python-docx, openpyxl

---

# 🚀 배포 가이드

## 📌 사전 준비 사항

### 1단계: 참조 문서 임베딩 (로컬에서 실행)

Streamlit Cloud에 배포하기 전에, 건축분쟁조정 사례집을 로컬에서 먼저 임베딩해야 합니다.

```bash
# 프로젝트 폴더로 이동
cd "/Users/hw/Desktop/영창/cursor/CAIO/251201"

# 가상환경 활성화 (있는 경우)
source venv/bin/activate

# 의존성 설치
pip install -r requirements.txt

# .env 파일에 OPENAI_API_KEY 설정 확인
cat .env

# 참조 문서 임베딩 실행
python embed_reference.py
```

**주의**: 임베딩 과정에서 OpenAI API가 사용됩니다 (비용 발생).

### 2단계: Git 저장소 설정

```bash
# Git 초기화 (아직 안 했다면)
git init

# 모든 파일 추가
git add .

# 커밋
git commit -m "Initial commit: VO/Claim Advisor"

# GitHub에 저장소 생성 후 연결
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git

# 푸시
git branch -M main
git push -u origin main
```

### 3단계: Streamlit Cloud 배포

1. **Streamlit Cloud 접속**
   - https://share.streamlit.io/ 접속
   - GitHub 계정으로 로그인

2. **새 앱 배포**
   - "New app" 버튼 클릭
   - Repository: 본인의 GitHub 저장소 선택
   - Branch: `main`
   - Main file path: `main.py`
   - "Deploy!" 클릭

3. **Secrets 설정 (중요!)**
   - 배포된 앱 화면 우측 하단의 "Manage app" 클릭
   - "Settings" → "Secrets" 탭 선택
   - 아래 내용 입력:

```toml
OPENAI_API_KEY = "sk-your-openai-api-key-here"
EXA_API_KEY = "your-exa-api-key-here"
```

4. **앱 재시작**
   - Secrets 저장 후 "Reboot app" 클릭

---

## 📂 프로젝트 구조

```
251201/
├── main.py                 # Streamlit 메인 애플리케이션
├── rag_engine.py           # RAG 엔진 (ChromaDB + LangChain + EXA)
├── utils.py                # 파일 처리 유틸리티
├── prompts.py              # 프롬프트 상수 정의
├── embed_reference.py      # 참조 문서 임베딩 스크립트
├── requirements.txt        # 의존성 패키지 목록
├── .env                    # 환경변수 (로컬용, Git에 포함 안됨)
├── .gitignore              # Git 제외 파일
├── .streamlit/
│   └── config.toml         # Streamlit 테마 설정
├── README.md               # 프로젝트 문서
└── chroma_db/              # ChromaDB 저장소 (자동 생성)
```

---

## 🔧 로컬 개발 환경 설정

### 1. 의존성 설치

```bash
cd "/Users/hw/Desktop/영창/cursor/CAIO/251201"
pip install -r requirements.txt
```

### 2. 환경변수 설정

`.env` 파일 생성:

```
OPENAI_API_KEY=sk-your-openai-api-key-here
EXA_API_KEY=your-exa-api-key-here
```

### 3. 참조 문서 임베딩 (최초 1회)

```bash
python embed_reference.py
```

### 4. 앱 실행

```bash
streamlit run main.py
```

브라우저에서 `http://localhost:8501`로 접속됩니다.

---

## 📖 사용 가이드

### 문서 업로드 및 분석

1. 좌측 사이드바에서 문서를 카테고리별로 업로드
   - 📁 계약서
   - 📁 공문서
   - 📁 회의록
   - 📁 이메일
   - 📁 작업일보
   - 📁 기타

2. "🔍 분석 시작" 버튼 클릭

3. 진행 상태 메시지 확인:
   - 👷 원도급사 관점에서 분석 중...
   - 🏢 발주처 관점에서 분석 중...
   - ⚖️ 중재자 관점에서 분석 중...
   - 📚 건축분쟁조정 사례집 검색 중...

4. Risk Top 5 확인 및 상세 분석 질문

### 프롬프트 커스터마이징

우측 상단의 ⚙️ 버튼을 클릭하여 각 페르소나의 답변 스타일을 조정할 수 있습니다.

---

## ⚠️ 주의사항

1. **API 비용**: GPT-4o 및 임베딩 API 사용으로 OpenAI 비용이 발생합니다.
2. **EXA API**: 웹 검색 기능을 위해 EXA API 키가 필요합니다.
3. **데이터 보안**: 민감한 계약서는 로컬 환경에서만 사용하세요.
4. **ChromaDB**: Streamlit Cloud에서는 앱 재시작 시 DB가 초기화될 수 있습니다.

---

## 📧 문의

프로젝트 관련 문의사항이 있으시면 이슈를 등록해주세요.

---

**VO/Claim Advisor** - Powered by OpenAI GPT-4o, LangChain & EXA Search
