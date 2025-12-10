"""
참조 문서(건축분쟁조정 사례집) 사전 임베딩 스크립트
이 스크립트를 실행하여 PDF를 ChromaDB에 미리 임베딩합니다.

사용법:
    python embed_reference.py

또는 특정 PDF 경로 지정:
    python embed_reference.py /path/to/your/pdf
"""
import os
import sys
from dotenv import load_dotenv
import chromadb
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
import tiktoken

# 환경변수 로드
load_dotenv()

# 기본 PDF 경로 (상위 폴더의 사례집)
DEFAULT_PDF_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "2024_건축분쟁조정_사례집.pdf"
)

# 참조 문서 컬렉션 이름
REFERENCE_COLLECTION = "reference_documents"


def count_tokens(text: str) -> int:
    """토큰 수 계산"""
    try:
        encoding = tiktoken.encoding_for_model("gpt-4")
        return len(encoding.encode(text))
    except:
        return len(text) // 4


def embed_reference_document(pdf_path: str = None):
    """
    참조 문서를 임베딩하여 ChromaDB에 저장
    
    Args:
        pdf_path: PDF 파일 경로 (없으면 기본 경로 사용)
    """
    # API 키 확인
    openai_api_key = os.getenv('OPENAI_API_KEY')
    if not openai_api_key:
        print("❌ 오류: OPENAI_API_KEY가 설정되지 않았습니다.")
        print("   .env 파일에 OPENAI_API_KEY를 설정해주세요.")
        return False
    
    # PDF 경로 설정
    if pdf_path is None:
        pdf_path = DEFAULT_PDF_PATH
    
    # 파일 존재 확인
    if not os.path.exists(pdf_path):
        print(f"❌ 오류: PDF 파일을 찾을 수 없습니다: {pdf_path}")
        return False
    
    print(f"📄 PDF 파일: {pdf_path}")
    print(f"📊 파일 크기: {os.path.getsize(pdf_path) / 1024 / 1024:.2f} MB")
    
    # PDF 로드
    print("\n📖 PDF 파일을 읽는 중...")
    try:
        loader = PyPDFLoader(pdf_path)
        pages = loader.load()
        print(f"   ✅ 총 {len(pages)} 페이지 로드 완료")
    except Exception as e:
        print(f"❌ PDF 로드 오류: {e}")
        return False
    
    # 텍스트 분할
    print("\n✂️ 텍스트를 청크로 분할 중...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=count_tokens,
    )
    
    all_chunks = []
    all_metadatas = []
    all_ids = []
    
    for page in pages:
        chunks = text_splitter.split_text(page.page_content)
        page_num = page.metadata.get('page', 0) + 1
        
        for i, chunk in enumerate(chunks):
            if len(chunk.strip()) < 50:
                continue
            
            all_chunks.append(chunk)
            all_metadatas.append({
                "source": "건축분쟁조정_사례집",
                "page": page_num,
                "chunk_index": i
            })
            all_ids.append(f"ref_page{page_num}_chunk{i}")
    
    print(f"   ✅ 총 {len(all_chunks)}개의 청크 생성 완료")
    
    # 임베딩 생성
    print("\n🔄 임베딩 생성 중... (시간이 소요될 수 있습니다)")
    embeddings = OpenAIEmbeddings(openai_api_key=openai_api_key)
    
    # 배치 처리 (API 제한 고려)
    batch_size = 100
    embeddings_list = []
    
    for i in range(0, len(all_chunks), batch_size):
        batch = all_chunks[i:i+batch_size]
        batch_embeddings = embeddings.embed_documents(batch)
        embeddings_list.extend(batch_embeddings)
        print(f"   진행: {min(i+batch_size, len(all_chunks))}/{len(all_chunks)} 청크 완료")
    
    print(f"   ✅ 임베딩 생성 완료")
    
    # ChromaDB에 저장
    print("\n💾 ChromaDB에 저장 중...")
    db_path = os.path.join(os.getcwd(), "chroma_db")
    chroma_client = chromadb.PersistentClient(path=db_path)
    
    # 기존 컬렉션 삭제 (있으면)
    try:
        chroma_client.delete_collection(name=REFERENCE_COLLECTION)
        print("   기존 컬렉션 삭제됨")
    except:
        pass
    
    # 새 컬렉션 생성
    collection = chroma_client.create_collection(
        name=REFERENCE_COLLECTION,
        metadata={"hnsw:space": "cosine"}
    )
    
    # 데이터 추가
    collection.add(
        embeddings=embeddings_list,
        documents=all_chunks,
        metadatas=all_metadatas,
        ids=all_ids
    )
    
    print(f"   ✅ {len(all_chunks)}개의 청크가 저장되었습니다.")
    print(f"\n✨ 완료! 참조 문서 임베딩이 성공적으로 저장되었습니다.")
    print(f"   저장 위치: {db_path}")
    print(f"   컬렉션 이름: {REFERENCE_COLLECTION}")
    
    return True


def verify_embedding():
    """임베딩 검증"""
    print("\n🔍 임베딩 검증 중...")
    
    db_path = os.path.join(os.getcwd(), "chroma_db")
    chroma_client = chromadb.PersistentClient(path=db_path)
    
    try:
        collection = chroma_client.get_collection(name=REFERENCE_COLLECTION)
        count = collection.count()
        print(f"   ✅ 컬렉션 확인됨: {count}개의 청크가 저장되어 있습니다.")
        
        # 샘플 검색 테스트
        print("\n🧪 샘플 검색 테스트...")
        openai_api_key = os.getenv('OPENAI_API_KEY')
        embeddings = OpenAIEmbeddings(openai_api_key=openai_api_key)
        
        test_query = "공사대금 분쟁"
        query_embedding = embeddings.embed_query(test_query)
        
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=2
        )
        
        if results['documents'] and results['documents'][0]:
            print(f"   쿼리: '{test_query}'")
            print(f"   결과 1: {results['documents'][0][0][:100]}...")
            print(f"   ✅ 검색 테스트 성공!")
        
        return True
        
    except Exception as e:
        print(f"   ❌ 검증 실패: {e}")
        return False


if __name__ == "__main__":
    print("=" * 60)
    print("🏗️ 건축분쟁조정 사례집 임베딩 도구")
    print("=" * 60)
    
    # 명령행 인자로 PDF 경로를 받을 수 있음
    pdf_path = sys.argv[1] if len(sys.argv) > 1 else None
    
    # 임베딩 실행
    success = embed_reference_document(pdf_path)
    
    if success:
        verify_embedding()
    
    print("\n" + "=" * 60)

