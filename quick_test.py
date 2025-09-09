#!/usr/bin/env python3
"""
快速测试脚本 - 测试核心功能
"""
import sys
import os

# 添加backend目录到路径
sys.path.insert(0, 'backend')

def test_imports():
    """测试导入"""
    print("测试模块导入...")
    try:
        from ml_engine import ml_engine
        print("✅ ml_engine 导入成功")
        
        from text_processor import text_processor
        print("✅ text_processor 导入成功")
        
        from user_manager import user_manager
        print("✅ user_manager 导入成功")
        
        return True
    except Exception as e:
        print(f"❌ 导入失败: {e}")
        return False

def test_ml_functionality():
    """测试机器学习功能"""
    print("\n测试机器学习功能...")
    try:
        from ml_engine import ml_engine
        
        # 测试文本相似度计算
        test_texts = [
            "Machine learning is a subset of artificial intelligence",
            "Deep learning uses neural networks with multiple layers",
            "Natural language processing helps computers understand text"
        ]
        
        # 测试论文推荐功能
        test_papers_for_similarity = [
            {"id": "1", "title": "ML Paper", "abstract": test_texts[0], "full_text": test_texts[0]},
            {"id": "2", "title": "DL Paper", "abstract": test_texts[1], "full_text": test_texts[1]}
        ]
        recommended = ml_engine.recommend_papers(test_papers_for_similarity, user_tags=["machine", "learning"])
        print(f"✅ 论文推荐功能测试成功，推荐了 {len(recommended)} 篇论文")
        
        # 测试论文推荐功能
        test_papers = [
            {
                "id": "1",
                "title": "Machine Learning Research",
                "abstract": "Machine learning is a subset of artificial intelligence",
                "full_text": "Machine learning is a subset of artificial intelligence that focuses on algorithms"
            }
        ]
        
        recommended = ml_engine.recommend_papers(test_papers, user_tags=["machine", "learning"])
        print(f"✅ 论文推荐成功，推荐了 {len(recommended)} 篇论文")
        
        # 测试论文主题分析
        analysis = ml_engine.analyze_paper_topics(test_papers[0])
        print(f"✅ 论文主题分析成功，找到 {len(analysis.get('top_keywords', []))} 个关键词")
        
        return True
    except Exception as e:
        print(f"❌ 机器学习功能测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_text_processing():
    """测试文本处理功能"""
    print("\n测试文本处理功能...")
    try:
        from text_processor import text_processor
        
        # 测试文本清洗
        test_text = "This is a TEST text with NUMBERS 123 and symbols @#$!"
        cleaned = text_processor.clean_text(test_text)
        print(f"✅ 文本清洗成功: '{cleaned}'")
        
        # 测试论文预处理
        paper_data = {
            "title": "Machine Learning Research",
            "abstract": "This paper presents novel approaches to machine learning algorithms."
        }
        processed = text_processor.preprocess_paper(paper_data)
        print("✅ 论文预处理成功")
        
        return True
    except Exception as e:
        print(f"❌ 文本处理测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """主测试函数"""
    print("🧪 快速功能测试")
    print("=" * 40)
    
    tests = [
        ("模块导入", test_imports),
        ("文本处理", test_text_processing),
        ("机器学习", test_ml_functionality),
    ]
    
    passed = 0
    for test_name, test_func in tests:
        print(f"\n📋 {test_name}")
        if test_func():
            passed += 1
        print("-" * 30)
    
    print(f"\n📊 测试结果: {passed}/{len(tests)} 通过")
    
    if passed == len(tests):
        print("🎉 所有核心功能正常！")
        print("可以尝试启动服务: python simple_start.py")
    else:
        print("⚠️  部分功能有问题，请检查错误信息")

if __name__ == "__main__":
    main()