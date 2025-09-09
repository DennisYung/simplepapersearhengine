from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
import requests
from datetime import datetime, timedelta
import sys
import os

# 添加backend目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from ml_engine import MLEngine
from text_processor import TextProcessor
from user_manager import UserManager

# 初始化组件
ml_engine = MLEngine()
text_processor = TextProcessor()
user_manager = UserManager()

# 创建FastAPI应用
app = FastAPI(
    title="学术论文推荐系统API",
    description="基于机器学习的智能论文推荐服务",
    version="1.0.0"
)

# 配置CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 数据模型
class Paper(BaseModel):
    id: str
    title: str
    abstract: str
    authors: List[str]
    published_date: str
    tags: List[str]
    source: str = "arxiv"
    final_score: Optional[float] = None
    url: Optional[str] = None

class SubscriptionRequest(BaseModel):
    tags: List[str]
    max_results: int = 10

# 论文数据源
class PaperDataSource:
    @staticmethod
    def fetch_from_arxiv(tags: List[str], max_results: int = 10) -> List[Paper]:
        """从arXiv API获取真实论文数据"""
        try:
            import xml.etree.ElementTree as ET
            from datetime import datetime
            import urllib.parse
            
            # 构建查询字符串
            query_parts = []
            for tag in tags:
                if tag.startswith('cs.'):
                    query_parts.append(f"cat:{tag}")
                else:
                    query_parts.append(f"all:{tag}")
            
            query = " OR ".join(query_parts)
            encoded_query = urllib.parse.quote(query)
            url = f"http://export.arxiv.org/api/query?search_query={encoded_query}&max_results={max_results}&sortBy=submittedDate&sortOrder=descending"
            
            print(f"🔍 正在请求arXiv API: {url}")
            
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            
            print(f"✅ arXiv API响应成功，状态码: {response.status_code}")
            
            # 解析XML
            root = ET.fromstring(response.content)
            ns = {'atom': 'http://www.w3.org/2005/Atom'}
            
            papers = []
            entries = root.findall('atom:entry', ns)
            print(f"📚 找到 {len(entries)} 篇论文")
            
            for i, entry in enumerate(entries):
                try:
                    id_elem = entry.find('atom:id', ns)
                    title_elem = entry.find('atom:title', ns)
                    summary_elem = entry.find('atom:summary', ns)
                    
                    if id_elem is None or title_elem is None or summary_elem is None:
                        continue
                        
                    paper_id = id_elem.text.split('/')[-1] if id_elem.text else f"unknown_{len(papers)}"
                    title = title_elem.text.strip().replace('\n', ' ') if title_elem.text else "Untitled"
                    summary = summary_elem.text.strip().replace('\n', ' ') if summary_elem.text else "No abstract available"
                    
                    # 获取作者
                    authors = []
                    for author in entry.findall('atom:author/atom:name', ns):
                        if author.text:
                            authors.append(author.text.strip())
                    
                    if not authors:
                        authors = ["Unknown Author"]
                    
                    # 获取发布时间
                    published_elem = entry.find('atom:published', ns)
                    if published_elem is not None and published_elem.text:
                        try:
                            published = published_elem.text
                            published_date = datetime.strptime(published, '%Y-%m-%dT%H:%M:%SZ').strftime('%Y-%m-%d')
                        except ValueError:
                            published_date = datetime.now().strftime('%Y-%m-%d')
                    else:
                        published_date = datetime.now().strftime('%Y-%m-%d')
                    
                    # 获取分类标签
                    categories = []
                    for category in entry.findall('atom:category', ns):
                        if category.get('term'):
                            categories.append(category.get('term'))
                    
                    if not categories:
                        categories = tags
                    
                    paper = Paper(
                        id=paper_id,
                        title=title,
                        abstract=summary,
                        authors=authors,
                        published_date=published_date,
                        tags=categories,
                        source="arxiv",
                        url=f"https://arxiv.org/abs/{paper_id}"
                    )
                    
                    papers.append(paper)
                    print(f"✅ 成功解析论文 {i+1}: {title[:50]}...")
                    
                    if len(papers) >= max_results:
                        break
                        
                except Exception as e:
                    print(f"❌ 解析论文 {i+1} 失败: {e}")
                    continue
            
            if papers:
                print(f"🎉 成功获取 {len(papers)} 篇真实论文")
                return papers
            else:
                print("⚠️  未找到论文，使用模拟数据")
                return PaperDataSource._generate_mock_papers(tags, max_results)
            
        except Exception as e:
            print(f"❌ arXiv API请求失败: {e}")
            print("🔄 回退到模拟数据")
            return PaperDataSource._generate_mock_papers(tags, max_results)

    @staticmethod
    def _generate_mock_papers(tags: List[str], count: int) -> List[Paper]:
        """生成模拟论文数据用于开发测试"""
        papers = []
        for i in range(count):
            paper_id = f"arxiv.{datetime.now().strftime('%Y%m%d')}.{i:04d}"
            papers.append(Paper(
                id=paper_id,
                title=f"关于{tags[i % len(tags)]}领域的最新研究 {i+1}",
                abstract=f"这是关于{tags[i % len(tags)]}的论文摘要。本文提出了创新性的方法来解决该领域的关键问题，实验结果显示了显著的效果提升。",
                authors=[f"作者{i+1}", f"合作者{(i+1)%5+1}"],
                published_date=(datetime.now() - timedelta(days=i)).strftime("%Y-%m-%d"),
                tags=[tags[i % len(tags)]],
                source="arxiv",
                url=f"https://arxiv.org/abs/{paper_id}"
            ))
        return papers

# API路由
@app.get("/")
async def root():
    return {"message": "学术论文推荐系统API服务已启动"}

@app.get("/health")
async def health_check():
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}

@app.get("/papers/stats")
async def get_stats():
    return {
        "message": "系统统计信息",
        "total_papers_processed": len(ml_engine.papers_vectors),
        "total_users": len(user_manager.users),
        "system_status": "running"
    }

@app.post("/papers/recommend")
async def recommend_papers(request: SubscriptionRequest, user_id: Optional[str] = None):
    """推荐论文"""
    try:
        # 获取论文数据
        papers = PaperDataSource.fetch_from_arxiv(request.tags, request.max_results)
        
        # 预处理文本
        paper_dicts = [paper.dict() for paper in papers]
        processed_papers = text_processor.preprocess_batch(paper_dicts)
        
        # 进行推荐排序
        recommended_papers = ml_engine.recommend_papers(
            processed_papers, 
            user_tags=request.tags,
            use_lda=False
        )
        
        return recommended_papers
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"论文推荐失败: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)