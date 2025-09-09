from typing import Dict, List, Set, Optional, Union, Any
from datetime import datetime 
import time
import json
import os
from pydantic import BaseModel
import uuid

class UserSubscription(BaseModel):
    """用户订阅模型"""
    user_id: str
    tags: List[str]
    created_at: str
    updated_at: str
    preference_history: List[Dict[str, Union[str, float]]]  # 历史偏好记录

class UserManager:
    """用户订阅管理类"""
    
    def __init__(self, data_file: str = "user_data.json"):
        self.data_file = data_file
        self.users: Dict[str, UserSubscription] = {}
        self.load_data()
    
    def load_data(self):
        """加载用户数据"""
        try:
            if os.path.exists(self.data_file):
                with open(self.data_file, 'r', encoding='utf-8') as f:
                    content = f.read().strip()
                    if not content:
                        return  # 空文件，跳过加载
                    data = json.loads(content)
                    for user_id, user_data in data.items():
                        self.users[user_id] = UserSubscription(**user_data)
        except json.JSONDecodeError as e:
            print(f"JSON解析错误: {e}")
            # 创建备份并重新初始化文件
            backup_file = f"{self.data_file}.backup_{int(time.time())}"
            os.rename(self.data_file, backup_file)
            print(f"已创建备份文件: {backup_file}")
        except Exception as e:
            print(f"加载用户数据失败: {e}")
            self.users = {}
    
    def save_data(self):
        """保存用户数据"""
        try:
            data = {user_id: user.dict() for user_id, user in self.users.items()}
            with open(self.data_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"保存用户数据失败: {e}")
    
    def create_user(self, user_id: Optional[str] = None) -> str:
        """创建新用户"""
        if not user_id:
            user_id = str(uuid.uuid4())
        
        current_time = datetime.now().isoformat()
        user_subscription = UserSubscription(
            user_id=user_id,
            tags=[],
            created_at=current_time,
            updated_at=current_time,
            preference_history=[]
        )
        
        self.users[user_id] = user_subscription
        self.save_data()
        return user_id
    
    def get_user(self, user_id: str) -> Optional[UserSubscription]:
        """获取用户信息"""
        return self.users.get(user_id)
    
    def update_subscription(self, user_id: str, tags: List[str]) -> bool:
        """更新用户订阅标签"""
        if user_id not in self.users:
            return False
        
        self.users[user_id].tags = list(set(tags))  # 去重并转换为列表
        self.users[user_id].updated_at = datetime.now().isoformat()
        self.save_data()
        return True
    
    def add_subscription(self, user_id: str, tag: str) -> bool:
        """添加单个订阅标签"""
        if user_id not in self.users:
            return False
        
        if tag not in self.users[user_id].tags:
            self.users[user_id].tags.append(tag)
        self.users[user_id].updated_at = datetime.now().isoformat()
        self.save_data()
        return True
    
    def remove_subscription(self, user_id: str, tag: str) -> bool:
        """移除订阅标签"""
        if user_id not in self.users:
            return False
        
        if tag in self.users[user_id].tags:
            self.users[user_id].tags.remove(tag)
            self.users[user_id].updated_at = datetime.now().isoformat()
            self.save_data()
            return True
        return False
    
    def record_preference(self, user_id: str, paper_id: str, score: float):
        """记录用户偏好"""
        if user_id not in self.users:
            return
        
        preference_record = {
            "paper_id": paper_id,
            "score": score,
            "timestamp": datetime.now().isoformat()
        }
        
        self.users[user_id].preference_history.append(preference_record)
        
        # 保持历史记录长度
        if len(self.users[user_id].preference_history) > 100:
            self.users[user_id].preference_history = self.users[user_id].preference_history[-100:]
        
        self.save_data()
    
    def get_user_preferences(self, user_id: str) -> Dict[str, float]:
        """获取用户偏好分析"""
        if user_id not in self.users:
            return {}
        
        # 简单实现：基于历史评分计算标签偏好
        tag_scores = {}
        for record in self.users[user_id].preference_history:
            # 这里需要论文数据来获取标签信息
            # 简化处理：假设每个记录对应一个标签
            pass
        
        return tag_scores
    
    def get_recommendation_context(self, user_id: str) -> Dict[str, Any]:
        """获取推荐上下文信息"""
        user = self.get_user(user_id)
        if not user:
            return {"tags": [], "has_history": False}
        
        return {
            "tags": list(user.tags),
            "has_history": len(user.preference_history) > 0,
            "preference_count": len(user.preference_history)
        }

# 单例实例
user_manager = UserManager()