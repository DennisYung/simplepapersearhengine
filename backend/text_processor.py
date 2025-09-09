import re
from typing import List, Dict, Any
import string

class TextProcessor:
    """简化的文本预处理类"""
    
    def __init__(self):
        # 使用简单的停用词列表，避免NLTK依赖
        self.stop_words = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 
            'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'have', 
            'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should',
            'this', 'that', 'these', 'those', 'i', 'you', 'he', 'she', 'it', 'we', 
            'they', 'me', 'him', 'her', 'us', 'them', 'my', 'your', 'his', 'its',
            'our', 'their', 'from', 'up', 'about', 'into', 'over', 'after'
        }
    
    def clean_text(self, text: str) -> str:
        """文本清洗：去除特殊字符、标点、数字等"""
        if not text:
            return ""
        
        # 转换为小写
        text = text.lower()
        
        # 移除URL
        text = re.sub(r'http\S+', '', text)
        
        # 移除HTML标签
        text = re.sub(r'<.*?>', '', text)
        
        # 移除特殊字符和数字
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # 移除多余空白
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def tokenize_text(self, text: str) -> List[str]:
        """简化的文本分词"""
        # 简单分词（按空格分割）
        tokens = text.lower().split()
        
        # 去除停用词和标点
        tokens = [
            token.strip(string.punctuation)
            for token in tokens 
            if token.lower() not in self.stop_words and len(token.strip(string.punctuation)) > 2
        ]
        
        # 过滤空字符串
        tokens = [token for token in tokens if token]
        
        return tokens
    
    def preprocess_paper(self, paper_data: Dict[str, Any]) -> Dict[str, Any]:
        """预处理单篇论文数据"""
        processed = paper_data.copy()
        
        # 清洗标题和摘要
        processed['cleaned_title'] = self.clean_text(paper_data.get('title', ''))
        processed['cleaned_abstract'] = self.clean_text(paper_data.get('abstract', ''))
        
        # 分词
        processed['title_tokens'] = self.tokenize_text(processed['cleaned_title'])
        processed['abstract_tokens'] = self.tokenize_text(processed['cleaned_abstract'])
        
        # 合并所有文本内容用于特征提取
        processed['full_text'] = ' '.join(processed['title_tokens'] + processed['abstract_tokens'])
        
        return processed
    
    def preprocess_batch(self, papers: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """批量预处理论文数据"""
        return [self.preprocess_paper(paper) for paper in papers]
    
    def extract_word_frequency(self, text: str) -> Dict[str, int]:
        """提取词频特征"""
        tokens = self.tokenize_text(text)
        word_freq = {}
        for token in tokens:
            word_freq[token] = word_freq.get(token, 0) + 1
        return word_freq
    
    def get_vocabulary(self, texts: List[str]) -> List[str]:
        """获取词汇表"""
        vocabulary = set()
        for text in texts:
            tokens = self.tokenize_text(text)
            vocabulary.update(tokens)
        return sorted(list(vocabulary))

# 单例实例
text_processor = TextProcessor()