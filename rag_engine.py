"""
RAG 엔진: ChromaDB 및 LangChain 로직
- 사전 임베딩된 참조 문서 지원
- EXA Search API 통합 (항상 웹 검색 수행)
- 멀티턴 대화 지원
"""
import os
import requests
from typing import List, Tuple, Dict, Any, Optional
import chromadb
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
import tiktoken


class EXASearchClient:
    """EXA Search API 클라이언트"""
    
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.base_url = "https://api.exa.ai"
    
    def search(self, query: str, num_results: int = 5) -> List[Dict[str, Any]]:
        """
        EXA Search API를 사용하여 웹 검색
        """
        if not self.api_key:
            return []
        
        try:
            headers = {
                "x-api-key": self.api_key,
                "Content-Type": "application/json"
            }
            
            payload = {
                "query": f"건설 클레임 판례 {query}",
                "numResults": num_results,
                "useAutoprompt": True,
                "type": "neural"
            }
            
            response = requests.post(
                f"{self.base_url}/search",
                headers=headers,
                json=payload,
                timeout=30
            )
            
            if response.status_code == 200:
                results = response.json().get("results", [])
                return [
                    {
                        "title": r.get("title", "제목 없음"),
                        "url": r.get("url", ""),
                        "text": r.get("text", "")[:500] if r.get("text") else ""
                    }
                    for r in results
                ]
            else:
                print(f"EXA Search Error: {response.status_code}")
                return []
                
        except Exception as e:
            print(f"EXA Search Error: {e}")
            return []
    
    def search_with_contents(self, query: str, num_results: int = 5) -> List[Dict[str, Any]]:
        """
        EXA Search API를 사용하여 웹 검색 + 콘텐츠 가져오기
        판례 및 법적 근거 검색에 최적화
        """
        if not self.api_key:
            return []
        
        try:
            headers = {
                "x-api-key": self.api_key,
                "Content-Type": "application/json"
            }
            
            # 건설 클레임 판례 검색에 최적화된 쿼리
            search_queries = [
                f"건설공사 클레임 판례 {query}",
                f"건설 분쟁 대법원 판결 {query}",
                f"건축 소송 판례 {query}"
            ]
            
            all_results = []
            
            for search_query in search_queries[:2]:  # 처음 2개 쿼리만 실행
                payload = {
                    "query": search_query,
                    "numResults": num_results,
                    "useAutoprompt": True,
                    "type": "neural",
                    "contents": {
                        "text": True
                    }
                }
                
                response = requests.post(
                    f"{self.base_url}/search",
                    headers=headers,
                    json=payload,
                    timeout=30
                )
                
                if response.status_code == 200:
                    results = response.json().get("results", [])
                    for r in results:
                        # 중복 URL 제거
                        url = r.get("url", "")
                        if url and not any(existing['url'] == url for existing in all_results):
                            all_results.append({
                                "title": r.get("title", "제목 없음"),
                                "url": url,
                                "text": r.get("text", "")[:800] if r.get("text") else "",
                                "published_date": r.get("publishedDate", "")
                            })
            
            return all_results[:num_results]
            
        except Exception as e:
            print(f"EXA Search Error: {e}")
            return []


class RAGEngine:
    """RAG 엔진 클래스"""
    
    # 참조 문서 컬렉션 이름
    REFERENCE_COLLECTION = "reference_documents"
    # 업로드 문서 컬렉션 이름
    UPLOADED_COLLECTION = "construction_documents"
    
    def __init__(self, openai_api_key: str, exa_api_key: str = None):
        """
        RAG 엔진 초기화
        Args:
            openai_api_key: OpenAI API 키
            exa_api_key: EXA API 키 (선택)
        """
        self.openai_api_key = openai_api_key
        self.embeddings = OpenAIEmbeddings(openai_api_key=openai_api_key)
        self.llm = ChatOpenAI(
            model="gpt-4o",
            temperature=0.3,
            openai_api_key=openai_api_key
        )
        
        # EXA Search 클라이언트
        self.exa_client = EXASearchClient(exa_api_key) if exa_api_key else None
        self.exa_api_key = exa_api_key
        
        # ChromaDB 클라이언트 초기화 (최신 버전 호환)
        db_path = os.path.join(os.getcwd(), "chroma_db")
        self.chroma_client = chromadb.PersistentClient(path=db_path)
        
        self.uploaded_collection = None
        self.reference_collection = None
        
        # 참조 문서 컬렉션 로드 시도
        try:
            self.reference_collection = self.chroma_client.get_collection(
                name=self.REFERENCE_COLLECTION
            )
            print(f"참조 문서 컬렉션 로드됨: {self.reference_collection.count()}개 청크")
        except:
            print("참조 문서 컬렉션이 없습니다. embed_reference.py를 실행하세요.")
        
        # 텍스트 분할기
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=self._count_tokens,
        )
    
    def _count_tokens(self, text: str) -> int:
        """토큰 수 계산"""
        try:
            encoding = tiktoken.encoding_for_model("gpt-4")
            return len(encoding.encode(text))
        except:
            return len(text) // 4
    
    def reset_uploaded_database(self):
        """업로드 문서 데이터베이스 초기화 (기존 컬렉션 삭제 후 재생성)"""
        try:
            self.chroma_client.delete_collection(name=self.UPLOADED_COLLECTION)
        except:
            pass
        
        self.uploaded_collection = self.chroma_client.get_or_create_collection(
            name=self.UPLOADED_COLLECTION,
            metadata={"hnsw:space": "cosine"}
        )
    
    def add_documents(self, documents: List[Tuple[str, str, str]]):
        """
        업로드된 문서 추가 (카테고리, 파일명, 텍스트)
        """
        if self.uploaded_collection is None:
            self.reset_uploaded_database()
        
        all_chunks = []
        all_metadatas = []
        all_ids = []
        
        doc_id = 0
        for category, filename, text in documents:
            chunks = self.text_splitter.split_text(text)
            
            for i, chunk in enumerate(chunks):
                if len(chunk.strip()) < 50:
                    continue
                
                all_chunks.append(chunk)
                all_metadatas.append({
                    "category": category,
                    "filename": filename,
                    "chunk_index": i,
                    "source": "uploaded"
                })
                all_ids.append(f"uploaded_{doc_id}_chunk_{i}")
                doc_id += 1
        
        if all_chunks:
            embeddings_list = self.embeddings.embed_documents(all_chunks)
            
            self.uploaded_collection.add(
                embeddings=embeddings_list,
                documents=all_chunks,
                metadatas=all_metadatas,
                ids=all_ids
            )
    
    def retrieve_uploaded_documents(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """업로드된 문서에서 검색"""
        if self.uploaded_collection is None:
            return []
        
        try:
            query_embedding = self.embeddings.embed_query(query)
            results = self.uploaded_collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k
            )
            
            documents = []
            if results and 'documents' in results and results['documents']:
                docs_list = results['documents'][0]
                metadatas_list = results['metadatas'][0] if results.get('metadatas') else [{}] * len(docs_list)
                
                for i, doc_content in enumerate(docs_list):
                    documents.append({
                        'content': doc_content,
                        'metadata': metadatas_list[i],
                        'source': 'uploaded'
                    })
            
            return documents
        except Exception as e:
            print(f"업로드 문서 검색 오류: {e}")
            return []
    
    def retrieve_reference_documents(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """참조 문서(건축분쟁조정 사례집)에서 검색"""
        if self.reference_collection is None:
            return []
        
        try:
            query_embedding = self.embeddings.embed_query(query)
            results = self.reference_collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k
            )
            
            documents = []
            if results and 'documents' in results and results['documents']:
                docs_list = results['documents'][0]
                metadatas_list = results['metadatas'][0] if results.get('metadatas') else [{}] * len(docs_list)
                
                for i, doc_content in enumerate(docs_list):
                    documents.append({
                        'content': doc_content,
                        'metadata': metadatas_list[i],
                        'source': 'reference'
                    })
            
            return documents
        except Exception as e:
            print(f"참조 문서 검색 오류: {e}")
            return []
    
    def search_exa_always(self, query: str) -> Tuple[str, List[Dict[str, Any]]]:
        """
        EXA Search를 사용한 웹 검색 (항상 수행)
        Returns:
            formatted_text: 포맷팅된 검색 결과 텍스트
            raw_results: 원본 검색 결과 리스트 (URL 포함)
        """
        # EXA 클라이언트가 없으면 새로 생성 시도
        if not self.exa_client and self.exa_api_key:
            self.exa_client = EXASearchClient(self.exa_api_key)
        
        if not self.exa_client:
            no_api_message = """
⚠️ **EXA Search API가 설정되지 않았습니다.**

판례 및 법적 근거 검색을 위해 EXA API 키를 설정해주세요.
- Streamlit Cloud: Settings → Secrets에 EXA_API_KEY 추가
- 로컬: .env 파일에 EXA_API_KEY 추가
"""
            return no_api_message, []
        
        results = self.exa_client.search_with_contents(query, num_results=5)
        
        if not results:
            no_result_message = """
ℹ️ **웹 검색 결과**

관련 판례 및 법적 근거를 웹에서 검색했으나, 정확히 일치하는 결과를 찾지 못했습니다.
건축분쟁조정 사례집의 유사 사례를 참고해주세요.
"""
            return no_result_message, []
        
        # 포맷팅된 결과 생성 (URL 링크 포함)
        formatted = "\n### 🔍 웹 검색 결과 (판례 및 법적 근거)\n\n"
        
        for i, r in enumerate(results, 1):
            title = r.get('title', '제목 없음')
            url = r.get('url', '')
            text = r.get('text', '')[:600]
            
            formatted += f"**[{i}] {title}**\n"
            if url:
                formatted += f"- 🔗 **출처 링크**: [{url}]({url})\n"
            formatted += f"- 📄 **내용 요약**:\n{text}\n"
            formatted += "\n---\n"
        
        return formatted, results
    
    def generate_risk_analysis(self, documents_text: str, progress_callback=None) -> str:
        """Risk Top 5 분석 생성"""
        from prompts import RISK_ANALYSIS_PROMPT
        
        if progress_callback:
            progress_callback("📊 업로드된 문서를 분석하여 리스크를 도출 중입니다...")
        
        prompt = RISK_ANALYSIS_PROMPT.format(documents=documents_text[:15000])
        
        response = self.llm.invoke(prompt)
        return response.content
    
    def generate_answer(
        self,
        question: str,
        risk_title: str,
        system_prompt: str,
        persona_1_prompt: str,
        persona_2_prompt: str,
        persona_3_prompt: str,
        conversation_history: str = "",
        progress_callback=None
    ) -> str:
        """사용자 질문에 대한 답변 생성 (멀티턴 지원, 웹 검색 항상 수행)"""
        from prompts import CHATBOT_ANSWER_TEMPLATE, MULTITURN_ANSWER_TEMPLATE
        
        # 1단계: 업로드 문서 검색
        if progress_callback:
            progress_callback("📄 업로드된 문서에서 관련 내용을 검색 중입니다...")
        
        uploaded_docs = self.retrieve_uploaded_documents(f"{risk_title} {question}", top_k=5)
        context = ""
        for doc in uploaded_docs:
            metadata = doc['metadata']
            context += f"\n[{metadata.get('category', 'Unknown')} - {metadata.get('filename', 'Unknown')}]\n"
            context += f"{doc['content']}\n"
            context += "-" * 30 + "\n"
        
        # 2단계: 참조 문서(사례집) 검색
        if progress_callback:
            progress_callback("📚 건축분쟁조정 사례집에서 유사 사례를 검색 중입니다...")
        
        reference_docs = self.retrieve_reference_documents(f"{risk_title} {question}", top_k=5)
        reference_context = ""
        for doc in reference_docs:
            metadata = doc['metadata']
            reference_context += f"\n[건축분쟁조정 사례집 - 페이지 {metadata.get('page', 'N/A')}]\n"
            reference_context += f"{doc['content']}\n"
            reference_context += "-" * 30 + "\n"
        
        if not reference_context:
            reference_context = "참조 문서가 아직 임베딩되지 않았습니다."
        
        # 3단계: EXA 웹 검색 (항상 수행)
        if progress_callback:
            progress_callback("🔍 판례 및 관련 자료를 웹에서 검색 중입니다...")
        
        exa_formatted, exa_raw_results = self.search_exa_always(f"{risk_title} {question}")
        
        # 4단계: 각 페르소나 관점에서 답변 생성
        if progress_callback:
            progress_callback("👷 원도급사 관점에서 분석 중입니다...")
        
        if progress_callback:
            progress_callback("🏢 발주처 관점에서 분석 중입니다...")
        
        if progress_callback:
            progress_callback("⚖️ 중재자 관점에서 종합 판정 중입니다...")
        
        # 멀티턴 여부에 따라 템플릿 선택
        if conversation_history and len(conversation_history) > 100:
            template = MULTITURN_ANSWER_TEMPLATE
            full_prompt = template.format(
                risk_title=risk_title,
                conversation_history=conversation_history[-3000:],
                question=question,
                context=context if context else "관련 문서를 찾을 수 없습니다.",
                reference_context=reference_context,
                exa_search_results=exa_formatted
            )
        else:
            template = CHATBOT_ANSWER_TEMPLATE
            full_prompt = template.format(
                risk_title=risk_title,
                question=question,
                context=context if context else "관련 문서를 찾을 수 없습니다.",
                reference_context=reference_context,
                exa_search_results=exa_formatted,
                persona_1_instruction=persona_1_prompt,
                persona_2_instruction=persona_2_prompt,
                persona_3_instruction=persona_3_prompt
            )
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": full_prompt}
        ]
        
        if progress_callback:
            progress_callback("✍️ 최종 답변을 생성 중입니다...")
        
        response = self.llm.invoke(messages)
        
        # 답변 끝에 웹 검색 출처 추가 (URL 링크 포함)
        answer = response.content
        
        # 웹 검색 결과가 있으면 출처 섹션 추가
        if exa_raw_results:
            answer += "\n\n---\n\n### 📚 참고 자료 출처 (클릭하여 원문 확인)\n\n"
            for i, r in enumerate(exa_raw_results, 1):
                title = r.get('title', '제목 없음')
                url = r.get('url', '')
                if url:
                    answer += f"{i}. **{title}**\n"
                    answer += f"   - 🔗 [{url}]({url})\n\n"
        
        return answer
    
    def generate_follow_up_questions(self, risk_title: str, conversation_history: str) -> List[str]:
        """추가 질문 3개 생성"""
        prompt = f"""다음 클레임 리스크와 대화 내용을 바탕으로, 사용자가 추가로 궁금해할 만한 질문 3개를 제안해주세요.

**리스크**: {risk_title}

**대화 내용**:
{conversation_history[-1000:]}

각 질문은 한 줄로 작성하고, 번호를 붙여 다음 형식으로 작성해주세요:
1. [질문1]
2. [질문2]
3. [질문3]

질문은 구체적이고 실용적이어야 하며, 다음 관점을 다양하게 포함해야 합니다:
- 필요한 증빙 자료 관련
- 판례나 법적 근거 관련
- 전략적 대응 방안 관련"""

        response = self.llm.invoke(prompt)
        
        questions = []
        for line in response.content.split('\n'):
            line = line.strip()
            if line and (line[0].isdigit() or line.startswith('-') or line.startswith('•')):
                try:
                    question = line.split('.', 1)[-1].strip()
                except:
                    question = line
                question = question.lstrip('-').lstrip('•').strip()
                if question:
                    questions.append(question)
        
        return questions[:3]
