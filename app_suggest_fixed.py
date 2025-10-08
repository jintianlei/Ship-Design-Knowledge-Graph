@app.route('/api/suggest', methods=['GET'])
def suggest_applications():
    """基于规范关系进行推理，提供规范应用建议"""
    try:
        entity = request.args.get('entity', '').strip()
        
        print(f"接收到应用建议请求 - 实体: {entity}")
        
        if not entity:
            print("请求失败：未提供实体名称")
            return jsonify({
                'success': False,
                'message': '请提供实体名称'
            })
            
        # 查询与实体相关的规范关系
        query = """
        MATCH (n {name: $name})-[r]-(m)
        WHERE r.content IS NOT NULL
        RETURN n.name as source, 
               type(r) as relation, 
               m.name as target,
               r.content as content,
               r.rel_word as rel_word
        """
        
        print(f"执行查询: {query}")
        results = graph.run(query, name=entity).data()
        print(f"查询结果数量: {len(results)}")
        
        # 生成应用建议
        print("开始生成应用建议...")
        suggestions = []
        
        # 关系类型定义，用于生成不同类型的建议
        relation_types = {
            "适用标准": {
                "color": "#3498db",
                "templates": [
                    "在设计{entity}时，应参考{target}标准",
                    "{entity}的设计应符合{target}的要求",
                    "根据规范，{entity}需要满足{target}的相关条款"
                ]
            },
            "包含": {
                "color": "#2ecc71",
                "templates": [
                    "{entity}包含{target}组件，设计时需要一并考虑",
                    "在规划{entity}时，需要包括{target}的设计",
                    "{entity}系统中应包含{target}部分"
                ]
            },
            "连接": {
                "color": "#e74c3c",
                "templates": [
                    "{entity}与{target}之间需要设计连接接口",
                    "确保{entity}能与{target}正确连接",
                    "{entity}和{target}的连接处需要特别注意密封性"
                ]
            },
            "位于": {
                "color": "#f39c12",
                "templates": [
                    "{entity}应位于{target}的合适位置",
                    "设计时注意{entity}在{target}中的空间布置",
                    "{entity}的位置应考虑与{target}的协调性"
                ]
            }
        }
        
        # 默认关系类型
        default_relation = {
            "color": "#9b59b6",
            "templates": [
                "设计{entity}时，需要考虑与{target}的关系",
                "{entity}与{target}之间存在关联，应综合考虑",
                "在{entity}的规范应用中，应注意{target}的相关要求"
            ]
        }
        
        import random
        
        processed_targets = set()
        
        for relation in results:
            relation_type = relation.get('relation', '')
            target = relation.get('target', '')
            source = relation.get('source', '')
            content = relation.get('content', '')
            rel_word = relation.get('rel_word', relation_type)
            
            # 避免重复的目标实体
            if target in processed_targets or not target:
                continue
                
            processed_targets.add(target)
            
            # 获取关系类型定义
            rel_config = relation_types.get(relation_type, default_relation)
            
            # 选择一个模板
            template = random.choice(rel_config["templates"])
            
            # 填充模板
            suggestion_text = template.format(entity=entity, target=target)
            
            # 如果有具体内容，添加到建议中
            if content:
                suggestion_text += f"。具体要求：{content}"
                
            suggestions.append({
                "type": rel_word or relation_type,
                "content": suggestion_text,
                "color": rel_config["color"],
                "target": target,
                "source": source
            })
            
            # 限制建议数量
            if len(suggestions) >= 5:
                break
                
        print(f"生成了 {len(suggestions)} 条应用建议")
        
        return jsonify({
            'success': True,
            'suggestions': suggestions
        })
    except Exception as e:
        print(f"Error in suggest_applications: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({
            'success': False,
            'message': f'生成建议失败: {str(e)}'
        }) 