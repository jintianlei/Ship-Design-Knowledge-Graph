def generate_enhanced_explanation_fixed(content, keywords, technical_entities, structure, conditions, constraints, metrics, entity=None, key_points=None):
    """生成规范的增强解释，融合多种NLP分析结果，提供更全面的解释和见解，支持智能重点解析"""
    # 移除规范编号前缀
    cleaned_content = re.sub(r'^\d+\.\d+\.\d+\.\d+\s+', '', content)
    
    # 提取主要内容和要点
    sentences = re.split(r'[。；.;!！?？]', cleaned_content)
    sentences = [s.strip() for s in sentences if s.strip()]
    
    # 9. 关键点处理
    # 如果没有智能提取的重点，使用备用方法提取
    if not key_points:
        key_point_candidates = []
        
        # 优先选择具有多个关键词的句子
        for sentence in sentences:
            keyword_count = sum(1 for keyword in keywords if keyword in sentence)
            if keyword_count >= 2:  # 包含至少2个关键词
                key_point_candidates.append((sentence, keyword_count))
        
        # 如果没有足够的多关键词句子，考虑单关键词句子
        if len(key_point_candidates) < 3:
            for sentence in sentences:
                if any(keyword in sentence for keyword in keywords):
                    if not any(sentence == candidate[0] for candidate in key_point_candidates):
                        key_point_candidates.append((sentence, 1))
        
        # 如果仍然不足，考虑包含技术实体的句子
        if len(key_point_candidates) < 3:
            for sentence in sentences:
                if any(entity in sentence for entity in technical_entities):
                    if not any(sentence == candidate[0] for candidate in key_point_candidates):
                        key_point_candidates.append((sentence, 0.5))
        
        # 按关键词出现频率排序
        key_point_candidates.sort(key=lambda x: x[1], reverse=True)
        
        # 选择前3个作为关键点
        enhanced_explanation = {}
        enhanced_explanation["key_points"] = [candidate[0] for candidate in key_point_candidates[:3]] 