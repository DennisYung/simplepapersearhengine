# 📚 学术论文推荐系统

一个基于机器学习的智能学术论文推荐系统，支持多标签搜索和相似度计算。

## 🌟 功能特性

- **智能推荐算法**: 使用先进的词向量嵌入和多维相似度计算
- **多标签搜索**: 支持按研究领域标签进行精准搜索
- **实时API**: 基于FastAPI的高性能后端服务
- **现代化界面**: 响应式Web前端，支持移动设备
- **跨域支持**: 完整的CORS配置，支持前后端分离部署

## 🚀 快速开始

### 环境要求

- Python 3.8+
- 现代浏览器（Chrome、Firefox、Safari、Edge）

### 安装步骤

1. **克隆项目**
```bash
git clone <repository-url>
cd project3
```

2. **安装依赖**
```bash
pip install -r backend/requirements.txt
```

3. **启动后端服务**
```bash
cd backend
python -m uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

4. **启动前端服务**
```bash
cd frontend
python -m http.server 3000
```

5. **访问应用**
- 前端界面: http://127.0.0.1:3000
- API文档: http://127.0.0.1:8000/docs

## 📁 项目结构

```
project3/
├── backend/                 # 后端服务
│   ├── main.py             # FastAPI主应用
│   ├── ml_engine.py        # 机器学习引擎
│   ├── text_processor.py   # 文本处理模块
│   ├── user_manager.py     # 用户管理模块
│   └── requirements.txt    # Python依赖
├── frontend/               # 前端界面
│   ├── index.html         # 主页面
│   └── test.html          # 测试页面
├── tests/                 # 测试文件
│   ├── quick_test.py      # 快速功能测试
└── README.md              # 项目文档
```

## 🔧 API接口

### 获取论文推荐

**POST** `/papers/recommend`

```json
{
  "tags": ["cs.AI", "cs.LG"],
  "max_results": 10
}
```

**响应示例:**
```json
[
  {
    "title": "Deep Learning for Natural Language Processing",
    "authors": ["John Doe", "Jane Smith"],
    "abstract": "This paper presents...",
    "tags": ["cs.AI", "cs.CL"],
    "published_date": "2024-01-15",
    "url": "https://arxiv.org/abs/2401.12345",
    "final_score": 0.85
  }
]
```

### 其他接口

- `GET /papers/stats` - 获取系统统计信息
- `GET /health` - 健康检查

## 🧠 技术架构

### 后端技术栈

- **FastAPI**: 现代Python Web框架
- **Uvicorn**: ASGI服务器
- **Pydantic**: 数据验证和序列化
- **NumPy**: 数值计算
- **自研ML算法**: 基于词向量嵌入的推荐算法

### 前端技术栈

- **原生HTML/CSS/JavaScript**: 轻量级前端实现
- **响应式设计**: 支持各种屏幕尺寸
- **Fetch API**: 现代HTTP客户端

### 机器学习算法

1. **文本预处理**: 清洗、标准化、分词
2. **词向量嵌入**: 基于哈希的伪预训练向量
3. **相似度计算**: 余弦相似度 + 欧几里得距离
4. **多维评分**: 标签匹配 + 内容相似度

## 🧪 测试

### 运行快速测试
```bash
python quick_test.py
```

### 运行完整测试
```bash
python test_system.py
```

### 测试覆盖
- ✅ 模块导入测试
- ✅ 文本处理功能
- ✅ 机器学习算法
- ✅ API接口测试

## 🔧 配置说明

### 后端配置

- **主机地址**: 127.0.0.1
- **端口**: 8000
- **CORS**: 允许所有来源
- **自动重载**: 开发模式启用

### 前端配置

- **端口**: 3000
- **API地址**: http://127.0.0.1:8000
- **默认标签**: cs.AI, cs.LG

## 🚀 部署指南

### 开发环境
按照"快速开始"部分的步骤即可。

### 生产环境
1. 使用Gunicorn或类似WSGI服务器部署后端
2. 使用Nginx提供前端静态文件服务
3. 配置反向代理和SSL证书

## 🤝 贡献指南

1. Fork项目
2. 创建功能分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 创建Pull Request

## 📝 更新日志

### v1.0.0 (2024-09-08)
- ✨ 初始版本发布
- ✅ 基础推荐功能
- ✅ Web界面
- ✅ API文档

## 📄 许可证

本项目采用 MIT 许可证 - 查看 [LICENSE](LICENSE) 文件了解详情。

## 📞 联系方式

- 项目链接: [GitHub Repository]
- 问题反馈: [Issues Page]

## 🙏 致谢

感谢所有为这个项目做出贡献的开发者和研究人员。

---

**⭐ 如果这个项目对您有帮助，请给我们一个星标！**