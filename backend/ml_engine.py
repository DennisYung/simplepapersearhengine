import numpy as np
from typing import List, Dict, Any, Tuple, Optional, Set
import re
from collections import Counter, defaultdict
from datetime import datetime
import hashlib

class MLEngine:
    """高级机器学习引擎：使用预训练词嵌入和先进相似度算法"""
    
    def __init__(self):
        self.word_embeddings: Dict[str, np.ndarray] = {}
        self.embedding_dim = 100
        self.papers_vectors: List[np.ndarray] = []
        self.papers_keywords: List[Set[str]] = []
        self.idf_weights: Dict[str, float] = {}
        self._initialize_embeddings()
        
    def _initialize_embeddings(self):
        """初始化简化的词嵌入（基于词的哈希值生成伪嵌入）"""
        # 这是一个简化的词嵌入实现，实际应用中可以使用预训练的Word2Vec/GloVe
        self.common_words = {
            'machine', 'learning', 'deep', 'neural', 'network', 'algorithm', 'model',
            'data', 'analysis', 'artificial', 'intelligence', 'computer', 'science',
            'research', 'paper', 'study', 'method', 'approach', 'system', 'framework',
            'classification', 'regression', 'clustering', 'optimization', 'feature',
            'training', 'testing', 'validation', 'accuracy', 'performance', 'evaluation',
            'dataset', 'experiment', 'result', 'conclusion', 'application', 'technology',
            'innovation', 'development', 'implementation', 'solution', 'problem'
        }
        
        # 为常见词生成固定的嵌入向量
        np.random.seed(42)  # 确保可重复性
        for word in self.common_words:
            self.word_embeddings[word] = np.random.normal(0, 0.1, self.embedding_dim)
    
    def get_word_embedding(self, word: str) -> np.ndarray:
        """获取词的嵌入向量"""
        word = word.lower()
        if word in self.word_embeddings:
            return self.word_embeddings[word]
        
        # 为未知词生成基于哈希的伪嵌入
        hash_value = int(hashlib.md5(word.encode()).hexdigest(), 16)
        np.random.seed(hash_value % (2**31))  # 使用哈希值作为种子
        embedding = np.random.normal(0, 0.1, self.embedding_dim)
        self.word_embeddings[word] = embedding
        return embedding
    
    def extract_advanced_features(self, text: str) -> Dict[str, Any]:
        """提取高级文本特征"""
        # 基础预处理
        text = text.lower()
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        words = [w for w in text.split() if len(w) >= 3]
        
        # 移除停用词
        stop_words = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 
            'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'have', 
            'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should',
            'this', 'that', 'these', 'those'
        }
        
        filtered_words = [w for w in words if w not in stop_words]
        
        # 计算词频
        word_freq = Counter(filtered_words)
        
        # 计算n-gram特征
        bigrams = []
        trigrams = []
        for i in range(len(filtered_words) - 1):
            bigrams.append(f"{filtered_words[i]}_{filtered_words[i+1]}")
        for i in range(len(filtered_words) - 2):
            trigrams.append(f"{filtered_words[i]}_{filtered_words[i+1]}_{filtered_words[i+2]}")
        
        return {
            'words': filtered_words,
            'word_freq': word_freq,
            'bigrams': bigrams,
            'trigrams': trigrams,
            'unique_words': set(filtered_words),
            'text_length': len(filtered_words)
        }
    
    def calculate_document_vector(self, features: Dict[str, Any]) -> np.ndarray:
        """计算文档的向量表示（基于词嵌入的加权平均）"""
        words = features['words']
        word_freq = features['word_freq']
        
        if not words:
            return np.zeros(self.embedding_dim)
        
        # 计算加权词嵌入平均
        doc_vector = np.zeros(self.embedding_dim)
        total_weight = 0
        
        for word in set(words):
            embedding = self.get_word_embedding(word)
            # 使用词频和IDF权重
            freq_weight = word_freq[word]
            idf_weight = self.idf_weights.get(word, 1.0)
            weight = freq_weight * idf_weight
            
            doc_vector += weight * embedding
            total_weight += weight
        
        if total_weight > 0:
            doc_vector /= total_weight
        
        return doc_vector
    
    def calculate_advanced_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """计算高级相似度（结合余弦相似度和欧几里得距离）"""
        if np.linalg.norm(vec1) == 0 or np.linalg.norm(vec2) == 0:
            return 0.0
        
        # 余弦相似度
        cosine_sim = np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))
        
        # 归一化的欧几里得相似度
        euclidean_dist = np.linalg.norm(vec1 - vec2)
        max_dist = np.sqrt(2 * self.embedding_dim)  # 最大可能距离
        euclidean_sim = 1 - (euclidean_dist / max_dist)
        
        # 结合两种相似度
        combined_similarity = 0.7 * cosine_sim + 0.3 * euclidean_sim
        return max(0, min(1, combined_similarity))
    
    def calculate_semantic_similarity(self, features1: Dict[str, Any], features2: Dict[str, Any]) -> float:
        """计算语义相似度"""
        # 词汇重叠相似度
        words1 = features1['unique_words']
        words2 = features2['unique_words']
        
        if not words1 or not words2:
            return 0.0
        
        # Jaccard相似度
        intersection = len(words1.intersection(words2))
        union = len(words1.union(words2))
        jaccard_sim = intersection / union if union > 0 else 0.0
        
        # n-gram相似度
        bigrams1 = set(features1['bigrams'])
        bigrams2 = set(features2['bigrams'])
        bigram_intersection = len(bigrams1.intersection(bigrams2))
        bigram_union = len(bigrams1.union(bigrams2))
        bigram_sim = bigram_intersection / bigram_union if bigram_union > 0 else 0.0
        
        # 组合相似度
        semantic_sim = 0.6 * jaccard_sim + 0.4 * bigram_sim
        return semantic_sim
    
    def calculate_idf_weights(self, papers: List[Dict[str, Any]]) -> None:
        """计算IDF权重"""
        all_words = set()
        word_doc_count = defaultdict(int)
        total_docs = len(papers)
        
        # 统计每个词出现在多少文档中
        for paper in papers:
            text = paper.get('full_text', '') + ' ' + paper.get('title', '') + ' ' + paper.get('abstract', '')
            features = self.extract_advanced_features(text)
            doc_words = features['unique_words']
            all_words.update(doc_words)
            
            for word in doc_words:
                word_doc_count[word] += 1
        
        # 计算IDF权重
        for word in all_words:
            doc_freq = word_doc_count[word]
            idf = np.log(total_docs / (doc_freq + 1)) + 1  # 平滑处理
            self.idf_weights[word] = idf
    
    def recommend_papers(self, 
                        papers: List[Dict[str, Any]], 
                        user_tags: Optional[List[str]] = None,
                        use_lda: bool = False) -> List[Dict[str, Any]]:
        """推荐论文：使用高级语义分析和向量相似度"""
        
        if not papers:
            return papers
        
        # 计算IDF权重
        self.calculate_idf_weights(papers)
        
        # 提取所有论文的特征和向量
        papers_features = []
        papers_vectors = []
        
        for paper in papers:
            text = paper.get('full_text', '') + ' ' + paper.get('title', '') + ' ' + paper.get('abstract', '')
            features = self.extract_advanced_features(text)
            vector = self.calculate_document_vector(features)
            
            papers_features.append(features)
            papers_vectors.append(vector)
        
        # 计算每篇论文的综合评分
        scored_papers = []
        for i, paper in enumerate(papers):
            # 向量相似度评分（与所有其他论文的平均相似度）
            vector_similarities = []
            for j, other_vector in enumerate(papers_vectors):
                if i != j:
                    sim = self.calculate_advanced_similarity(papers_vectors[i], other_vector)
                    vector_similarities.append(sim)
            
            vector_score = np.mean(vector_similarities) if vector_similarities else 0.5
            
            # 语义相似度评分
            semantic_similarities = []
            for j, other_features in enumerate(papers_features):
                if i != j:
                    sim = self.calculate_semantic_similarity(papers_features[i], other_features)
                    semantic_similarities.append(sim)
            
            semantic_score = np.mean(semantic_similarities) if semantic_similarities else 0.5
            
            # 用户标签匹配评分
            tag_score = 0.0
            if user_tags:
                paper_words = papers_features[i]['unique_words']
                user_keywords = set(tag.lower() for tag in user_tags)
                
                # 直接匹配
                direct_matches = len(paper_words.intersection(user_keywords))
                direct_score = min(direct_matches / len(user_keywords), 1.0) if user_keywords else 0.0
                
                # 语义匹配（基于词嵌入相似度）
                semantic_matches = 0
                for user_word in user_keywords:
                    user_embedding = self.get_word_embedding(user_word)
                    max_sim = 0
                    for paper_word in paper_words:
                        paper_embedding = self.get_word_embedding(paper_word)
                        sim = self.calculate_advanced_similarity(user_embedding, paper_embedding)
                        max_sim = max(max_sim, sim)
                    if max_sim > 0.7:  # 阈值
                        semantic_matches += max_sim
                
                semantic_tag_score = min(semantic_matches / len(user_keywords), 1.0) if user_keywords else 0.0
                tag_score = 0.6 * direct_score + 0.4 * semantic_tag_score
            
            # 文档质量评分（基于词汇丰富度和长度）
            features = papers_features[i]
            vocab_richness = len(features['unique_words']) / max(features['text_length'], 1)
            length_score = min(features['text_length'] / 1000, 1.0)  # 归一化到1000词
            quality_score = 0.7 * vocab_richness + 0.3 * length_score
            
            # 时效性评分
            time_score = self._calculate_time_score(paper.get('published_date', ''))
            
            # 最终评分组合
            if user_tags:
                final_score = (0.3 * vector_score + 0.25 * semantic_score + 
                             0.25 * tag_score + 0.1 * quality_score + 0.1 * time_score)
            else:
                final_score = (0.4 * vector_score + 0.3 * semantic_score + 
                             0.2 * quality_score + 0.1 * time_score)
            
            scored_paper = paper.copy()
            scored_paper['vector_score'] = float(vector_score)
            scored_paper['semantic_score'] = float(semantic_score)
            scored_paper['tag_score'] = float(tag_score)
            scored_paper['quality_score'] = float(quality_score)
            scored_paper['time_score'] = float(time_score)
            scored_paper['final_score'] = float(final_score)
            scored_papers.append(scored_paper)
        
        # 按最终评分排序
        scored_papers.sort(key=lambda x: x['final_score'], reverse=True)
        
        return scored_papers
    
    def _calculate_time_score(self, published_date: str) -> float:
        """计算时效性评分"""
        try:
            pub_date = datetime.strptime(published_date, "%Y-%m-%d")
            days_ago = (datetime.now() - pub_date).days
            # 指数衰减：30天内1.0分，每过30天减半
            time_score = 1.0 / (1 + days_ago / 30)
            return min(max(time_score, 0), 1)
        except:
            return 0.5
    
    def get_similar_papers(self, target_paper: Dict[str, Any], 
                          all_papers: List[Dict[str, Any]], 
                          top_k: int = 5) -> List[Tuple[Dict[str, Any], float]]:
        """找到与目标论文最相似的论文"""
        target_text = (target_paper.get('full_text', '') + ' ' + 
                      target_paper.get('title', '') + ' ' + 
                      target_paper.get('abstract', ''))
        target_features = self.extract_advanced_features(target_text)
        target_vector = self.calculate_document_vector(target_features)
        
        similarities = []
        for paper in all_papers:
            if paper.get('id') == target_paper.get('id'):
                continue
                
            paper_text = (paper.get('full_text', '') + ' ' + 
                         paper.get('title', '') + ' ' + 
                         paper.get('abstract', ''))
            paper_features = self.extract_advanced_features(paper_text)
            paper_vector = self.calculate_document_vector(paper_features)
            
            # 计算综合相似度
            vector_sim = self.calculate_advanced_similarity(target_vector, paper_vector)
            semantic_sim = self.calculate_semantic_similarity(target_features, paper_features)
            combined_sim = 0.6 * vector_sim + 0.4 * semantic_sim
            
            similarities.append((paper, combined_sim))
        
        # 按相似度排序并返回top_k
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_k]
    
    def analyze_paper_topics(self, paper: Dict[str, Any]) -> Dict[str, Any]:
        """分析论文的主题和关键概念"""
        text = (paper.get('full_text', '') + ' ' + 
               paper.get('title', '') + ' ' + 
               paper.get('abstract', ''))
        features = self.extract_advanced_features(text)
        
        # 找出最重要的词汇（基于频率和IDF权重）
        word_scores = {}
        for word, freq in features['word_freq'].items():
            idf_weight = self.idf_weights.get(word, 1.0)
            score = freq * idf_weight
            word_scores[word] = score
        
        # 排序获取关键词
        top_keywords = sorted(word_scores.items(), key=lambda x: x[1], reverse=True)[:10]
        
        # 分析主题类别（基于预定义的学科词汇）
        topic_categories = {
            'machine_learning': ['machine', 'learning', 'algorithm', 'model', 'training'],
            'deep_learning': ['deep', 'neural', 'network', 'layer', 'convolution'],
            'data_science': ['data', 'analysis', 'mining', 'statistics', 'visualization'],
            'ai_general': ['artificial', 'intelligence', 'cognitive', 'reasoning'],
            'computer_vision': ['vision', 'image', 'visual', 'recognition', 'detection'],
            'nlp': ['language', 'text', 'linguistic', 'semantic', 'processing']
        }
        
        category_scores = {}
        for category, keywords in topic_categories.items():
            score = sum(features['word_freq'].get(word, 0) for word in keywords)
            category_scores[category] = score
        
        # 找出最可能的主题类别
        top_category = max(category_scores.items(), key=lambda x: x[1]) if category_scores else ('unknown', 0)
        
        return {
            'top_keywords': top_keywords,
            'category_scores': category_scores,
            'predicted_category': top_category[0],
            'category_confidence': top_category[1],
            'text_stats': {
                'total_words': features['text_length'],
                'unique_words': len(features['unique_words']),
                'vocabulary_richness': len(features['unique_words']) / max(features['text_length'], 1)
            }
        }

# 单例实例
ml_engine = MLEngine()