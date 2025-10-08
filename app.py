from flask import Flask, request, jsonify, render_template
from py2neo import Graph  # 使用py2neo的Graph类
from flask_cors import CORS
import os
import json
import re
import jieba
import jieba.analyse
import numpy as np
from collections import Counter
import jieba.posseg as pseg
import networkx as nx
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import datetime
import math

app = Flask(__name__)
CORS(app)

# Neo4j连接配置
NEO4J_URL = "bolt://localhost:7687"
NEO4J_USER = "neo4j"
NEO4J_PASS = "Qwe123..."

# 创建Neo4j连接
graph = Graph(NEO4J_URL, auth=(NEO4J_USER, NEO4J_PASS))

# 添加路径定义
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
JSON_PATH = os.path.join(BASE_DIR, 'pythonProject1', 'lexicon.json')  # 注意路径

# 加载行业词典（如果存在）
try:
    domain_dict_path = os.path.join(BASE_DIR, 'pythonProject1', 'lexicon.json')
    if os.path.exists(domain_dict_path):
        domain_words = set()
        # 读取文件中每行作为一个独立的JSON对象
        with open(domain_dict_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            for line in lines:
                try:
                    data = json.loads(line.strip())
                    # 提取句子中的关键词
                    if '句子' in data:
                        # 使用jieba提取关键词
                        keywords = jieba.analyse.extract_tags(data['句子'], topK=5)
                        domain_words.update(keywords)
                        
                        # 添加规范和条目作为关键词
                        if '规范' in data:
                            domain_words.add(data['规范'])
                        if '条目' in data:
                            domain_words.add(data['条目'])
                except json.JSONDecodeError:
                    continue
                    
        # 将词典中的词语添加到jieba词典
        for word in domain_words:
            if len(word) >= 2:  # 只添加长度大于等于2的词
                jieba.add_word(word)
        print(f"已加载行业词典，共 {len(domain_words)} 个词")
except Exception as e:
    print(f"加载行业词典失败: {str(e)}")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/spec_analyzer')
def spec_analyzer():
    """规范分析工具页面"""
    return render_template('specification_analyzer.html')

@app.route('/api/search', methods=['GET'])
def search_entities():
    try:
        keyword = request.args.get('keyword', '')
        node_type = request.args.get('type', '')  # 新增：按类型筛选
        
        # 构建查询
        query = """
        MATCH (n)
        WHERE n.name CONTAINS $keyword
        """
        if node_type:
            query += f" AND '{node_type}' IN labels(n)"
        query += """
        RETURN n.name as name, 
               labels(n) as labels,
               n.content as content,
               n.description as description
        LIMIT 10
        """
        
        result = graph.run(query, keyword=keyword).data()
        return jsonify({
            'success': True,
            'results': result
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'message': f'查询失败: {str(e)}'
        })

@app.route('/api/relationships', methods=['GET'])
def get_relationships():
    try:
        # 获取所有关系类型
        query = """
        CALL db.relationshipTypes()
        YIELD relationshipType
        RETURN relationshipType
        """
        result = graph.run(query).data()
        return jsonify({
            'success': True,
            'relationships': [r['relationshipType'] for r in result]
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'message': f'查询失败: {str(e)}'
        })

@app.route('/api/related_nodes', methods=['GET'])
def get_related_nodes():
    try:
        rel_type = request.args.get('type', '')
        filter_type = request.args.get('filter', 'all')
        keyword = request.args.get('keyword', '')
        
        if not rel_type:
            return jsonify({
                'success': False,
                'message': '请指定关系类型'
            })

        # 构建基础查询
        query = """
        MATCH (n)-[r:%s]->(m)
        """ % rel_type

        # 添加关键词过滤
        if keyword:
            query += """
            WHERE n.name CONTAINS $keyword OR m.name CONTAINS $keyword
            """

        # 添加返回字段
        query += """
        RETURN n.name as source,
               labels(n) as sourceLabels,
               n.content as sourceContent,
               m.name as target,
               labels(m) as targetLabels,
               m.content as targetContent,
               r.weight as weight,
               type(r) as rel
        """

        # 添加排序
        if filter_type == 'weight':
            query += " ORDER BY r.weight DESC"
        elif filter_type == 'recent':
            query += " ORDER BY id(r) DESC"

        # 执行查询
        result = graph.run(query, keyword=keyword).data()
        
        return jsonify({
            'success': True,
            'results': result
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'message': f'查询失败: {str(e)}'
        })

@app.route('/api/entity_details', methods=['GET'])
def get_entity_details():
    try:
        entity_name = request.args.get('name')
        if not entity_name:
            return jsonify({
                'success': False,
                'message': '请指定实体名称'
            })

        # 获取实体详细信息
        query = """
        MATCH (n {name: $name})
        OPTIONAL MATCH (n)-[r]->(m)
        RETURN n.name as name,
               labels(n) as labels,
               n.content as content,
               n.description as description,
               collect(distinct {
                   rel: type(r),
                   target: m.name,
                   targetLabels: labels(m),
                   targetContent: m.content
               }) as relationships
        """
        
        result = graph.run(query, name=entity_name).data()
        if not result:
            return jsonify({
                'success': False,
                'message': '未找到实体'
            })
            
        # 处理空关系列表
        details = result[0]
        if details['relationships'] == [None]:
            details['relationships'] = []
            
        return jsonify({
            'success': True,
            'details': details
        })
    except Exception as e:
        print(f"Error in get_entity_details: {str(e)}")  # 添加错误日志
        return jsonify({
            'success': False,
            'message': f'查询失败: {str(e)}'
        })

@app.route('/api/spec_tree', methods=['GET'])
def get_spec_tree():
    try:
        entity_name = request.args.get('name')
        if not entity_name:
            return jsonify({
                'success': False,
                'message': '请指定实体名称'
            })

        # 获取规范树形结构
        query = """
        MATCH (n {name: $name})-[:适用标准]->(spec:规范)
        OPTIONAL MATCH (spec)-[:包含条款]->(clause:条款)
        RETURN spec.name as specName,
               spec.content as specContent,
               collect({
                   name: clause.name,
                   content: clause.content,
                   level: clause.level
               }) as clauses
        """
        
        result = graph.run(query, name=entity_name).data()
        return jsonify({
            'success': True,
            'specs': result
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'message': f'查询失败: {str(e)}'
        })

@app.route('/api/node_types', methods=['GET'])
def get_node_types():
    try:
        # 获取所有节点类型
        query = """
        CALL db.labels()
        YIELD label
        RETURN label
        """
        result = graph.run(query).data()
        return jsonify({
            'success': True,
            'types': [r['label'] for r in result]
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'message': f'查询失败: {str(e)}'
        })

@app.route('/api/path', methods=['POST'])
def find_path():
    try:
        data = request.get_json()
        source = data.get('source')
        target = data.get('target')
        max_length = data.get('maxLength', 3)  # 默认最大长度为3
        
        # 使用参数化查询，避免注入风险
        query = """
        MATCH path = (source {name: $source})-[r*1..$maxLength]-(target {name: $target})
        RETURN path,
               [node in nodes(path) | node.name] as nodeNames,
               [rel in relationships(path) | type(rel)] as relationshipTypes
        """
        
        result = graph.run(query, source=source, target=target, maxLength=max_length).data()
        
        if not result:
            return jsonify({
                'success': False,
                'message': '未找到路径'
            })
            
        # 处理结果
        path_data = result[0]
        nodes = path_data['nodeNames']
        relationships = path_data['relationshipTypes']
        
        # 构建路径描述
        path_description = []
        for i in range(len(nodes)-1):
            path_description.append(f"{nodes[i]} --[{relationships[i]}]--> {nodes[i+1]}")
            
        return jsonify({
            'success': True,
            'path': path_description,
            'nodes': nodes,
            'relationships': relationships
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'message': f'查询失败: {str(e)}'
        })

@app.route('/api/entities', methods=['GET'])
def get_all_entities():
    try:
        # 查询所有实体名称（新版Neo4j语法）
        query = """
        MATCH (n)
        WHERE n.name IS NOT NULL
        RETURN DISTINCT n.name as name
        ORDER BY n.name
        """
        result = graph.run(query).data()
        names = [r['name'] for r in result if r['name']]
        return jsonify({
            'success': True,
            'entities': names
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'message': f'查询失败: {str(e)}'
        })

@app.route('/spec', methods=['GET'])
def get_spec():
    """根据实体名查询规范内容（从Neo4j图谱中的关系属性查询）"""
    name = request.args.get('name', '').strip()
    if not name:
        return jsonify({'status': 'error', 'msg': '未提供实体名', 'specs': []})
    
    try:
        # 查询实体指向其他节点的关系 (outgoing)
        query = """
        MATCH (n)-[r]->(m)
        WHERE n.name = $name AND r.content IS NOT NULL
        RETURN n.name as source, 
               type(r) as relation, 
               m.name as target,
               r.content as content,
               r.rel_word as rel_word,
               r.source as source_file,
               'outgoing' as direction
        """
        
        outgoing_results = graph.run(query, name=name).data()
        
        # 查询其他节点指向实体的关系 (incoming)
        query = """
        MATCH (n)<-[r]-(m)
        WHERE n.name = $name AND r.content IS NOT NULL
        RETURN m.name as source, 
               type(r) as relation, 
               n.name as target,
               r.content as content,
               r.rel_word as rel_word,
               r.source as source_file,
               'incoming' as direction
        """
        
        incoming_results = graph.run(query, name=name).data()
        
        # 查询模糊匹配的关系 (fuzzy)
        query = """
        MATCH (n)-[r]-(m)
        WHERE (n.name CONTAINS $name OR m.name CONTAINS $name) 
          AND NOT n.name = $name 
          AND NOT m.name = $name 
          AND r.content IS NOT NULL
        RETURN n.name as source, 
               type(r) as relation, 
               m.name as target,
               r.content as content,
               r.rel_word as rel_word,
               r.source as source_file,
               'fuzzy' as direction
        """
        
        fuzzy_results = graph.run(query, name=name).data()
        
        # 合并结果
        results = outgoing_results + incoming_results + fuzzy_results
        
        # 如果没有结果，尝试更广泛的查询
        if not results:
            # 扩展查询，获取与实体间接相关的关系
            query2 = """
            MATCH (n)-[r1]-(mid)-[r2]-(m)
            WHERE (n.name = $name OR n.name CONTAINS $name) AND r2.content IS NOT NULL
            RETURN mid.name as source, 
                   type(r2) as relation, 
                   m.name as target,
                   r2.content as content,
                   r2.rel_word as rel_word,
                   r2.source as source_file,
                   'indirect' as direction
            LIMIT 20
            """
            results = graph.run(query2, name=name).data()
        
        # 转换为前端期望的格式
        specs = []
        for item in results:
            if item['content']:
                # 根据方向构建不同的显示格式
                relation_display = f"{item['source']} {item['rel_word'] or item['relation']} {item['target']}"
                
                specs.append({
                    '规范': relation_display,
                    '条目': item.get('relation', '关系'),
                    '句子': item['content'],
                    'add_info': item.get('rel_word', '') or item.get('source_file', '') or '规范关系',
                    'direction': item['direction']
                })
        
        # 去重
        unique_specs = []
        seen_contents = set()
        for spec in specs:
            content_key = spec['句子']
            if content_key not in seen_contents:
                seen_contents.add(content_key)
                unique_specs.append(spec)
        
        if not unique_specs:
            return jsonify({
                'status': 'not_found', 
                'msg': '未在图谱中找到相关规范信息，请确认实体名称正确或检查Neo4j中是否有此实体的关系数据', 
                'specs': []
            })
        
        return jsonify({'status': 'success', 'specs': unique_specs})
    except Exception as e:
        print(f"Error in get_spec: {str(e)}")  # 添加错误日志
        return jsonify({'status': 'error', 'msg': f'查询失败: {str(e)}', 'specs': []})

@app.route('/api/graph_data', methods=['GET'])
def get_graph_data():
    """获取实体关系图数据，用于前端可视化"""
    entity_name = request.args.get('name', '').strip()
    depth = int(request.args.get('depth', 1))
    limit = int(request.args.get('limit', 100))  # 添加结果数量限制参数
    
    if not entity_name:
        return jsonify({
            'success': False,
            'message': '请提供实体名称'
        })
    
    try:
        # 限制深度范围，避免查询过大
        if depth > 3:
            depth = 3
            
        # 限制结果数量，避免浏览器卡顿
        if limit > 200:
            limit = 200
            
        # 查询指定深度的关系网络
        # Neo4j不允许在MATCH模式中使用参数映射，需要使用具体的数值
        if depth == 1:
            query = """
            MATCH path = (n {name: $name})-[r*1..1]-(m)
            WHERE n <> m
            UNWIND relationships(path) as rel
            WITH DISTINCT startNode(rel) as source, endNode(rel) as target, type(rel) as type, rel
            RETURN 
                source.name as source_name,
                labels(source)[0] as source_type,
                target.name as target_name,
                labels(target)[0] as target_type,
                type as relationship_type,
                rel.content as content,
                rel.rel_word as rel_word
            LIMIT $limit
            """
        elif depth == 2:
            query = """
            MATCH path = (n {name: $name})-[r*1..2]-(m)
            WHERE n <> m
            UNWIND relationships(path) as rel
            WITH DISTINCT startNode(rel) as source, endNode(rel) as target, type(rel) as type, rel
            RETURN 
                source.name as source_name,
                labels(source)[0] as source_type,
                target.name as target_name,
                labels(target)[0] as target_type,
                type as relationship_type,
                rel.content as content,
                rel.rel_word as rel_word
            LIMIT $limit
            """
        else:  # depth == 3
            query = """
            MATCH path = (n {name: $name})-[r*1..3]-(m)
            WHERE n <> m
            UNWIND relationships(path) as rel
            WITH DISTINCT startNode(rel) as source, endNode(rel) as target, type(rel) as type, rel
            RETURN 
                source.name as source_name,
                labels(source)[0] as source_type,
                target.name as target_name,
                labels(target)[0] as target_type,
                type as relationship_type,
                rel.content as content,
                rel.rel_word as rel_word
            LIMIT $limit
            """
        
        results = graph.run(query, name=entity_name, limit=limit).data()
        
        # 构建节点和边的数据结构
        nodes = {}
        links = []
        
        for record in results:
            source_name = record['source_name']
            target_name = record['target_name']
            
            # 添加源节点
            if source_name not in nodes:
                nodes[source_name] = {
                    'id': source_name,
                    'name': source_name,
                    'category': record['source_type'] or '未知类型',
                    'value': 1  # 初始权重
                }
            else:
                nodes[source_name]['value'] += 1  # 增加权重
                
            # 添加目标节点
            if target_name not in nodes:
                nodes[target_name] = {
                    'id': target_name,
                    'name': target_name,
                    'category': record['target_type'] or '未知类型',
                    'value': 1  # 初始权重
                }
            else:
                nodes[target_name]['value'] += 1  # 增加权重
            
            # 添加边
            links.append({
                'source': source_name,
                'target': target_name,
                'name': record['rel_word'] or record['relationship_type'] or '关联',
                'value': record['content'] or '',
                'lineStyle': {'width': 2}
            })
        
        # 转换节点字典为列表
        nodes_list = list(nodes.values())
        
        # 为中心节点增加特殊标记
        for node in nodes_list:
            if node['id'] == entity_name:
                node['itemStyle'] = {'color': '#ff4500'}
                node['symbolSize'] = 40
                node['emphasis'] = {
                    'itemStyle': {'color': '#ff0000'}
                }
        
        return jsonify({
            'success': True,
            'data': {
                'nodes': nodes_list,
                'links': links
            }
        })
    except Exception as e:
        print(f"Error in get_graph_data: {str(e)}")
        return jsonify({
            'success': False,
            'message': f'获取图数据失败: {str(e)}'
        })

@app.route('/api/explain', methods=['GET'])
def explain_spec():
    """对规范内容进行解释，简化复杂规范，并进行深度NLP分析，使用增强功能提供更全面的解释"""
    try:
        content = request.args.get('content', '').strip()
        entity = request.args.get('entity', '').strip()
        
        print(f"接收到规范解释请求 - 内容长度: {len(content)}, 实体: {entity}")
        
        if not content:
            print("请求失败：未提供规范内容")
            return jsonify({
                'success': False,
                'message': '请提供规范内容'
            })
            
        # 增强版处理流程
        analysis_result = {}
        
        # 1. 提取关键词 - 使用增强版关键词提取
        print("开始提取关键词...")
        start_time = datetime.datetime.now()
        keywords = extract_keywords(content, entity)
        analysis_result['keywords'] = keywords
        print(f"提取到 {len(keywords)} 个关键词，耗时: {(datetime.datetime.now() - start_time).total_seconds()}秒")
        
        # 2. 提取技术实体和专业术语
        print("开始提取技术实体...")
        start_time = datetime.datetime.now()
        technical_entities = extract_technical_entities(content)
        analysis_result['technical_entities'] = technical_entities
        print(f"提取到 {len(technical_entities)} 个技术实体，耗时: {(datetime.datetime.now() - start_time).total_seconds()}秒")
        
        # 3. 分析规范结构
        print("开始规范结构分析...")
        start_time = datetime.datetime.now()
        structure_analysis = analyze_spec_structure(content)
        analysis_result['structure'] = structure_analysis
        print(f"规范结构分析完成，耗时: {(datetime.datetime.now() - start_time).total_seconds()}秒")
        
        # 4. 提取条件和约束 - 增强版提取
        print("开始提取条件和约束...")
        start_time = datetime.datetime.now()
        conditions, constraints, full_conditions_analysis = extract_conditions_and_constraints(content)
        analysis_result['conditions'] = conditions
        analysis_result['constraints'] = constraints
        analysis_result['condition_constraint_analysis'] = full_conditions_analysis
        print(f"提取了 {len(conditions)} 个条件和 {len(constraints)} 个约束，耗时: {(datetime.datetime.now() - start_time).total_seconds()}秒")
        
        # 5. 识别关键指标和参数 - 增强版指标识别
        print("开始识别关键指标...")
        start_time = datetime.datetime.now()
        metrics = identify_key_metrics(content)
        analysis_result['metrics'] = metrics
        print(f"识别到 {len(metrics)} 个关键指标，耗时: {(datetime.datetime.now() - start_time).total_seconds()}秒")
        
        # 6. 智能提取重点内容，并分析句子中的实体
        print("开始智能提取重点内容和实体解析...")
        start_time = datetime.datetime.now()
        # 传递Neo4j图谱对象，用于实体概念查询
        key_points = extract_key_points(content, keywords, technical_entities, structure_analysis, graph)
        analysis_result['key_points'] = key_points
        print(f"提取了 {len(key_points)} 个重点内容，并解析了其中的实体，耗时: {(datetime.datetime.now() - start_time).total_seconds()}秒")
        
        # 7. 生成增强解释
        print("开始生成深度解释...")
        start_time = datetime.datetime.now()
        explanation = generate_enhanced_explanation(
            content, 
            keywords,
            technical_entities,
            structure_analysis,
            conditions,
            [constraints, None, full_conditions_analysis],  # 传递完整的条件和约束分析结果
            metrics,
            entity,
            key_points  # 传递提取的重点
        )
        print(f"深度解释生成完成，耗时: {(datetime.datetime.now() - start_time).total_seconds()}秒")
        
        # 调试输出，检查key_points内容
        for i, point in enumerate(key_points):
            print(f"重点 {i+1}:")
            print(f"  - 类型: {point.get('type', 'unknown')}")
            print(f"  - 重要度: {point.get('importance', 0)}")
            if 'entity_analysis' in point:
                print(f"  - 实体解析: 包含 {len(point['entity_analysis'].get('entities', []))} 个实体")
                # 输出一些详细的实体信息
                for j, entity in enumerate(point['entity_analysis'].get('entities', [])[:2]):
                    print(f"    * 实体 {j+1}: {entity.get('name', '?')} - {entity.get('concept', '?')[:30]}...")
            else:
                print("  - 实体解析: 无")
        
        # 7. 完善返回结果
        # 提取常见问题模式与解决办法
        common_patterns = extract_common_patterns(content, keywords, technical_entities)
        if common_patterns:
            analysis_result['common_patterns'] = common_patterns
            
        # 构建返回结果
        response = {
            'success': True,
            'explanation': explanation,
            'keywords': keywords,
            'technical_entities': technical_entities,
            'structure': structure_analysis,
            'conditions': conditions,
            'constraints': constraints,
            'metrics': metrics,
            'analysis_version': '2.1'  # 更新版本号，表示包含实体解析
        }
        
        # 附加更多分析结果
        if 'common_patterns' in analysis_result:
            response['common_patterns'] = analysis_result['common_patterns']
        
        return jsonify(response)
    except Exception as e:
        print(f"Error in explain_spec: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({
            'success': False,
            'message': f'生成解释失败: {str(e)}'
        })

def extract_common_patterns(content, keywords, technical_entities):
    """提取规范中的常见问题模式并给出解决思路"""
    try:
        # 常见问题模式识别
        patterns = {
            "模糊描述": ["可能", "或许", "一般", "适当", "合理", "视情况", "根据需要"],
            "标准缺失": ["符合相关标准", "按照有关规定", "参考相关文件", "相应的要求"],
            "矛盾冲突": ["但是", "然而", "不过", "除非", "虽然"],
            "执行难点": ["严格", "严格执行", "确保", "必须保证", "务必", "严禁"]
        }
        
        results = {}
        for pattern_type, indicators in patterns.items():
            for indicator in indicators:
                if indicator in content:
                    if pattern_type not in results:
                        results[pattern_type] = {
                            "examples": [],
                            "solutions": get_solution_for_pattern(pattern_type)
                        }
                    
                    # 提取包含指标的句子作为例子
                    context = get_context_around_match(content, indicator, window=30)
                    if context not in results[pattern_type]["examples"]:
                        results[pattern_type]["examples"].append(context)
        
        return results
    except:
        return None

def get_solution_for_pattern(pattern_type):
    """获取特定问题模式的解决思路"""
    solutions = {
        "模糊描述": "明确定义标准，具体化描述，提供可量化指标",
        "标准缺失": "明确引用具体的标准号和版本，避免使用笼统的'相关标准'",
        "矛盾冲突": "检查前后文是否存在矛盾，明确条件与例外的适用场景",
        "执行难点": "评估执行难度，提供具体的执行方法和步骤，制定检查验收标准"
    }
    return solutions.get(pattern_type, "分析问题根源，寻求明确具体的解决方案")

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
        suggestions = generate_suggestions(entity, results)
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

def generate_suggestions(entity, relations):
    """基于规范关系生成应用建议"""
    if not relations:
        return []
        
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
    
    suggestions = []
    processed_targets = set()
    
    for relation in relations:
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
            
    return suggestions

def extract_keywords(content, entity=None):
    """从规范内容中提取关键词，使用增强的NLP方法，结合多种算法"""
    # 清理文本
    cleaned_content = re.sub(r'^\d+\.\d+\.\d+\.\d+\s+', '', content)
    
    # 尝试使用多种方法提取关键词，提高准确性和覆盖面
    try:
        # 加载行业词典，增强行业专业术语识别
        try:
            domain_dict_path = os.path.join(BASE_DIR, 'pythonProject1', 'lexicon.json')
            if os.path.exists(domain_dict_path):
                with open(domain_dict_path, 'r', encoding='utf-8') as f:
                    lines = f.readlines()
                    for line in lines:
                        try:
                            data = json.loads(line.strip())
                            if '规范' in data:
                                jieba.add_word(data['规范'])
                        except:
                            pass
        except:
            pass

        # 【方法1】使用TF-IDF提取关键词
        tfidf_keywords = set(jieba.analyse.extract_tags(cleaned_content, topK=10, withWeight=True))
        
        # 【方法2】使用TextRank提取关键词
        textrank_keywords = set(jieba.analyse.textrank(cleaned_content, topK=10, withWeight=True))
        
        # 【方法3】使用词性标注提取专业名词和术语
        pos_words = {}
        words_pos = pseg.cut(cleaned_content)
        for word, flag in words_pos:
            # 名词(n)、专有名词(nr)、技术术语(nz)等
            if len(word) >= 2 and flag.startswith('n'):
                pos_words[word] = pos_words.get(word, 0) + 1.5  # 给名词较高权重
            # 动词可能是操作指令
            elif len(word) >= 2 and flag.startswith('v'):
                pos_words[word] = pos_words.get(word, 0) + 1.0
                
        # 【方法4】识别规范特有词汇模式
        pattern_words = {}
        patterns = [r'[\u4e00-\u9fa5]{2,}[度率限值]', r'[\u4e00-\u9fa5]{1,}[性能力]', r'[\u4e00-\u9fa5]{2,}标准']
        for pattern in patterns:
            for match in re.finditer(pattern, cleaned_content):
                word = match.group(0)
                if len(word) >= 2:
                    pattern_words[word] = pattern_words.get(word, 0) + 2.0  # 规范术语给更高权重
        
        # 合并所有方法的结果，按权重计算最终得分
        keyword_scores = {}
        
        # 处理TF-IDF结果
        for word, weight in tfidf_keywords:
            keyword_scores[word] = keyword_scores.get(word, 0) + weight * 2.0
            
        # 处理TextRank结果
        for word, weight in textrank_keywords:
            keyword_scores[word] = keyword_scores.get(word, 0) + weight * 1.5
            
        # 合并词性结果
        for word, count in pos_words.items():
            keyword_scores[word] = keyword_scores.get(word, 0) + count * 1.0
            
        # 合并模式匹配结果
        for word, score in pattern_words.items():
            keyword_scores[word] = keyword_scores.get(word, 0) + score * 1.5
        
        # 按最终得分排序
        sorted_keywords = sorted(keyword_scores.items(), key=lambda x: x[1], reverse=True)
        
        # 提取权重最高的关键词
        combined_keywords = [word for word, _ in sorted_keywords]
        
        # 按词长排序，优先选择较长的词（通常是更专业的术语）
        # 长词优先但不是唯一标准，结合得分一起考虑
        combined_keywords = sorted(combined_keywords, key=lambda x: (keyword_scores[x] * 0.7 + len(x) * 0.3), reverse=True)
        
        # 如果提供了实体名，确保它在关键词中
        if entity and entity not in combined_keywords:
            combined_keywords.insert(0, entity)
            
        # 确保不返回重叠词，例如不同时返回"阀门"和"阀门体"
        final_keywords = []
        for kw in combined_keywords:
            # 检查是否已经有包含当前关键词的词
            if not any(kw in existing_kw and kw != existing_kw for existing_kw in final_keywords):
                final_keywords.append(kw)
                
            if len(final_keywords) >= 12:  # 增加返回数量
                break
                
        return final_keywords
        
    except Exception as e:
        print(f"关键词增强分析失败: {str(e)}")
        # 如果高级分析失败，回退到基本方法
        words = re.findall(r'[\u4e00-\u9fa5]{2,}', cleaned_content)
        word_freq = {}
        for word in words:
            if len(word) >= 2:  # 只考虑长度大于等于2的词
                word_freq[word] = word_freq.get(word, 0) + 1
                
        # 按频率排序
        sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
        keywords = [word for word, freq in sorted_words[:10]]
        
        if entity and entity not in keywords:
            keywords.insert(0, entity)
            
        return keywords

def extract_technical_entities(content):
    """提取文本中的技术实体和专业名词短语，结合规范领域特殊词汇识别"""
    # 预定义的技术实体模式，扩展更多行业术语
    tech_patterns = [
        # 系统和设备类
        r'[\u4e00-\u9fa5]{2,8}系统',
        r'[\u4e00-\u9fa5]{2,8}设备',
        r'[\u4e00-\u9fa5]{2,8}装置',
        r'[\u4e00-\u9fa5]{2,8}部件',
        r'[\u4e00-\u9fa5]{2,8}组件',
        r'[\u4e00-\u9fa5]{2,8}构件',
        r'[\u4e00-\u9fa5]{2,8}单元',
        r'[\u4e00-\u9fa5]{2,8}模块',
        
        # 标准和材料类
        r'[\u4e00-\u9fa5]{2,8}材料',
        r'[\u4e00-\u9fa5]{2,8}标准',
        r'[\u4e00-\u9fa5]{2,8}规范',
        r'[\u4e00-\u9fa5]{2,8}规程',
        r'[\u4e00-\u9fa5]{2,8}规定',
        r'GB[\d\-\.]+',  # 国标编号
        r'ISO[\d\-\.]+', # 国际标准
        
        # 指标和参数类
        r'[\u4e00-\u9fa5]{2,}性能',
        r'[\u4e00-\u9fa5]{2,}参数',
        r'[\u4e00-\u9fa5]{2,}指标',
        r'[\u4e00-\u9fa5]{2,}数据',
        r'[\u4e00-\u9fa5]{2,}系数',
        r'[\u4e00-\u9fa5]{2,}强度',
        r'[\u4e00-\u9fa5]{2,}硬度',
        r'[\u4e00-\u9fa5]{2,}精度',
        r'[\u4e00-\u9fa5]{2,}密度',
        r'[\u4e00-\u9fa5]{2,}频率',
        r'[\u4e00-\u9fa5]{2,}浓度',
        
        # 过程和方法类
        r'[\u4e00-\u9fa5]{2,8}流程',
        r'[\u4e00-\u9fa5]{2,8}工艺',
        r'[\u4e00-\u9fa5]{2,8}方法',
        r'[\u4e00-\u9fa5]{2,8}技术',
        r'[\u4e00-\u9fa5]{2,8}作业',
        r'[\u4e00-\u9fa5]{2,8}设计',
        
        # 单位量词
        r'\d+[\s]*(MPa|kPa|Pa|kN|N|mm|cm|m|kg|g|℃|°C|V|kV|A|mA|kW|W|Hz)'
    ]
    
    entities = []
    tech_entity_scores = {}
    
    # 1. 模式匹配技术术语
    for pattern in tech_patterns:
        matches = re.findall(pattern, content)
        for match in matches:
            if isinstance(match, tuple):  # 如果匹配返回了组
                match = match[0]
            if len(match) >= 2:
                # 记录匹配的实体及其出现次数
                tech_entity_scores[match] = tech_entity_scores.get(match, 0) + 2.0
    
    # 2. 使用jieba提取专业名词短语
    words_pos = list(pseg.cut(content))
    
    # 词性标注提取名词短语
    noun_phrases = []
    current_phrase = []
    current_flags = []
    
    for i, (word, flag) in enumerate(words_pos):
        # 可能的名词短语组合：名词+名词、名词+量词等
        if (flag.startswith('n') and len(word) >= 2) or flag == 'q':
            current_phrase.append(word)
            current_flags.append(flag)
        else:
            # 检测连续的名词或名词+量词组合
            if len(current_phrase) >= 1:
                # 检查是否全是名词
                is_noun_phrase = all(f.startswith('n') for f in current_flags)
                # 或者是名词+量词结构
                is_noun_with_quantifier = (len(current_flags) >= 2 and 
                                         current_flags[-1] == 'q' and 
                                         any(f.startswith('n') for f in current_flags[:-1]))
                
                if is_noun_phrase or is_noun_with_quantifier:
                    phrase = ''.join(current_phrase)
                    if 2 <= len(phrase) <= 15:  # 限制短语长度
                        noun_phrases.append(phrase)
                        tech_entity_scores[phrase] = tech_entity_scores.get(phrase, 0) + 1.0
            
            # 重置
            current_phrase = []
            current_flags = []
    
    # 处理最后一个短语
    if len(current_phrase) >= 1:
        # 同样的检查逻辑
        is_noun_phrase = all(f.startswith('n') for f in current_flags)
        is_noun_with_quantifier = (len(current_flags) >= 2 and 
                                 current_flags[-1] == 'q' and 
                                 any(f.startswith('n') for f in current_flags[:-1]))
        
        if is_noun_phrase or is_noun_with_quantifier:
            phrase = ''.join(current_phrase)
            if 2 <= len(phrase) <= 15:
                noun_phrases.append(phrase)
                tech_entity_scores[phrase] = tech_entity_scores.get(phrase, 0) + 1.0
    
    # 3. 识别参数指标值（数字+单位结构）
    param_patterns = [
        r'(\d+\.?\d*)\s*(MPa|kPa|Pa|kN|N|mm|cm|m|kg|g|℃|°C|V|kV|A|mA|kW|W|Hz|%)'
    ]
    for pattern in param_patterns:
        for match in re.finditer(pattern, content):
            param = match.group(0)
            # 尝试获取参数的上下文，查找可能的参数名称
            start_pos = max(0, match.start() - 15)
            context = content[start_pos:match.start()]
            # 寻找可能的参数名称词
            param_name_match = re.search(r'([\u4e00-\u9fa5]{2,8})(指标|参数|值|系数|温度|压力|强度|硬度)?$', context)
            if param_name_match:
                param_name = param_name_match.group(0)
                full_param = f"{param_name}{param}"
                tech_entity_scores[full_param] = tech_entity_scores.get(full_param, 0) + 3.0
            tech_entity_scores[param] = tech_entity_scores.get(param, 0) + 1.5
    
    # 4. 尝试从规范图谱中匹配已知技术实体
    try:
        # 提取内容中最长的名词作为候选实体
        candidate_entities = sorted([word for word, flag in words_pos if flag.startswith('n') and len(word) >= 2], 
                                  key=len, reverse=True)[:5]
        
        # 从Neo4j图谱中查询相关技术实体
        for candidate in candidate_entities:
            try:
                query = """
                MATCH (n)
                WHERE n.name CONTAINS $keyword
                RETURN n.name as name, labels(n)[0] as type
                LIMIT 5
                """
                results = graph.run(query, keyword=candidate).data()
                for result in results:
                    entity_name = result.get('name')
                    if entity_name and len(entity_name) >= 2:
                        tech_entity_scores[entity_name] = tech_entity_scores.get(entity_name, 0) + 2.5
            except:
                pass
    except Exception as e:
        print(f"图谱查询技术实体失败: {str(e)}")
    
    # 5. 完成评分和排序
    # 按评分排序
    sorted_entities = sorted(tech_entity_scores.items(), key=lambda x: x[1], reverse=True)
    
    # 去除重叠实体，保留最具代表性的
    final_entities = []
    for entity, score in sorted_entities:
        # 检查是否已经包含了更具体的该实体
        if not any(entity in e and entity != e for e in final_entities):
            final_entities.append(entity)
        
        if len(final_entities) >= 20:  # 增加返回实体数量
            break
    
    return final_entities

def analyze_spec_structure(content):
    """分析规范的结构，提取主体、条件、结果、目的、约束等部分，支持更复杂的结构分析"""
    # 清理文本，移除规范编号前缀
    cleaned_content = re.sub(r'^\d+\.\d+\.\d+\.\d+\s+', '', content)
    
    # 将规范分割成句子，支持多种中文句号标点
    sentences = re.split(r'[。；.;!！?？]', cleaned_content)
    sentences = [s.strip() for s in sentences if s.strip()]
    
    # 增强结构分析
    structure = {
        "main_subject": "",         # 主要规范对象
        "main_verb": "",            # 主要行为动词
        "requirements": [],         # 要求语句
        "constraints": [],          # 约束条款
        "conditions": [],           # 条件语句
        "exceptions": [],           # 例外条款
        "references": [],           # 引用的标准
        "purpose": "",              # 规范目的
        "scope": "",                # 适用范围
        "importance": "",           # 重要程度
        "temporal": [],             # 时间约束
        "spatial": [],              # 空间/位置约束
        "quantitative": []          # 量化指标
    }
    
    # 1. 主题识别 - 使用更复杂的主语识别方法
    # 首先尝试识别第一个句子中的主语
    if sentences:
        # 使用jieba进行词性标注
        words_pos = list(pseg.cut(sentences[0]))
        
        # 寻找可能的主语（名词）
        potential_subjects = []
        for word, flag in words_pos:
            # 名词和专有名词作为主语候选
            if flag.startswith('n') and len(word) >= 2:
                potential_subjects.append(word)
        
        # 如果找到候选主语，使用第一个
        if potential_subjects:
            structure["main_subject"] = potential_subjects[0]
        else:
            # 退化到简单的主语识别方法
            parts = sentences[0].split('，', 1)
            if len(parts) > 1 and len(parts[0]) <= 20:
                structure["main_subject"] = parts[0]
    
    # 2. 主要动词识别
    verb_patterns = ['应当', '应该', '必须', '需要', '可以', '不得', '禁止']
    for sentence in sentences:
        for pattern in verb_patterns:
            if pattern in sentence:
                structure["main_verb"] = pattern
                break
        if structure["main_verb"]:
            break
    
    # 3. 详细规则模式匹配
    pattern_categories = {
        "requirements": [
            '应', '必须', '需', '要求', '规定', '应当', '应该', '须', '需要',
            '确保', '保证', '满足', '达到', '遵循', '遵守'
        ],
        "constraints": [
            '不得', '禁止', '不应', '不能', '不可', '严禁', '避免', '防止', 
            '限制', '不超过', '不低于', '不高于', '不应少于', '不应多于'
        ],
        "conditions": [
            '如果', '当', '若', '假如', '倘若', '一旦', '在…情况下', '条件是',
            '前提是', '假设', '除非', '情况下', '如'
        ],
        "exceptions": [
            '除了', '除非', '但是', '然而', '特殊情况', '例外', '特别是',
            '另外', '此外', '不包括', '排除', '不适用于'
        ],
        "references": [
            '参考', '依据', '符合', '标准', '规范', '按照', '根据', '遵循',
            'GB', 'ISO', '执行', '实施'
        ],
        "temporal": [
            '期间', '期限', '时间', '时限', '日期', '天内', '小时内', '分钟内',
            '秒内', '之前', '之后', '期满', '到期', '截止'
        ],
        "spatial": [
            '位置', '地点', '场所', '区域', '范围', '空间', '处', '中', '内',
            '外', '上', '下', '左', '右', '前', '后', '距离'
        ]
    }
    
    # 对每个句子进行分类
    for sentence in sentences:
        # 对每种模式进行检测
        for category, patterns in pattern_categories.items():
            if category in ["requirements", "constraints", "conditions", "exceptions", "references", "temporal", "spatial"]:
                for pattern in patterns:
                    if pattern in sentence:
                        structure[category].append(sentence)
                        break
    
    # 4. 目的和范围识别
    purpose_patterns = ['目的', '为了', '旨在', '以便', '为保证', '为确保', '目标是']
    scope_patterns = ['适用于', '适用范围', '使用范围', '应用于', '针对', '面向', '覆盖']
    
    # 查找目的
    for sentence in sentences:
        for pattern in purpose_patterns:
            if pattern in sentence:
                structure["purpose"] = sentence
                break
        if structure["purpose"]:
                break
    
    # 查找范围
    for sentence in sentences:
        for pattern in scope_patterns:
            if pattern in sentence:
                structure["scope"] = sentence
                break
        if structure["scope"]:
                break
    
    # 5. 重要程度识别
    importance_levels = {
        '高': ['必须', '严格', '强制', '必需', '强制性', '严禁', '不得'],
        '中': ['应', '需要', '应当', '建议', '推荐'],
        '低': ['可', '可以', '宜', '可能', '或许', '或者']
    }
    
    importance_counts = {'高': 0, '中': 0, '低': 0}
    for sentence in sentences:
        for level, patterns in importance_levels.items():
            for pattern in patterns:
                if pattern in sentence:
                    importance_counts[level] += 1
    
    # 确定整体重要程度
    max_level = max(importance_counts.items(), key=lambda x: x[1])
    if max_level[1] > 0:
        structure["importance"] = max_level[0]
    else:
        structure["importance"] = "未确定"
    
    # 6. 识别定量指标
    quantity_patterns = [
        r'(\d+\.?\d*)\s*(MPa|kPa|Pa|kN|N|mm|cm|m|kg|g|℃|°C|V|kV|A|mA|kW|W|Hz|%)',
        r'(不低于|不高于|不超过|大于|小于|等于)\s*(\d+\.?\d*)'
    ]
    
    for sentence in sentences:
        for pattern in quantity_patterns:
            matches = re.findall(pattern, sentence)
            if matches:
                structure["quantitative"].append(sentence)
                break
    
    # 去重
    for key in structure:
        if isinstance(structure[key], list):
            structure[key] = list(dict.fromkeys(structure[key]))
    
    return structure

def extract_conditions_and_constraints(content):
    """提取规范中的条件和约束，包括前置条件、例外情况、强制约束、建议约束等"""
    # 清理文本
    cleaned_content = re.sub(r'^\d+\.\d+\.\d+\.\d+\s+', '', content)
    
    # 将规范分割成句子，支持更多标点符号
    sentences = re.split(r'[。；.;!！?？]', cleaned_content)
    sentences = [s.strip() for s in sentences if s.strip()]
    
    # 扩展条件和约束标记，按类型分类
    condition_types = {
        "前置条件": ['如果', '当', '若', '假如', '情况下', '条件是', '前提是', '首先', '在...之前'],
        "例外条件": ['除非', '除了', '但是', '然而', '特殊情况下', '例外'],
        "时间条件": ['在...期间', '期间', '期内', '时间', '时限', '期限', '之前', '之后', '同时'],
        "环境条件": ['在...环境下', '环境', '条件下', '场所', '情形下', '背景下']
    }
    
    constraint_types = {
        "强制约束": ['必须', '不得', '禁止', '严禁', '强制', '强制性', '不能', '不可'],
        "建议约束": ['应', '应当', '宜', '建议', '推荐', '一般应'],
        "数值约束": ['不超过', '不低于', '不高于', '大于', '小于', '等于', '范围', '限值', '阈值'],
        "性能约束": ['性能', '指标', '参数', '标准', '规格', '特性', '功能']
    }
    
    # 初始化结果
    results = {
        "conditions": [],
        "condition_types": {k: [] for k in condition_types},
        "constraints": [],
        "constraint_types": {k: [] for k in constraint_types},
        "combined_rules": []  # 包含条件+约束组合的复杂规则
    }
    
    # 处理每个句子
    for sentence in sentences:
        # 1. 检查是否是条件句
        is_condition = False
        for cond_type, markers in condition_types.items():
            for marker in markers:
                if marker in sentence:
                    results["conditions"].append(sentence)
                    results["condition_types"][cond_type].append(sentence)
                    is_condition = True
                    break
            if is_condition:
                break
        
        # 2. 检查是否是约束句
        is_constraint = False
        for const_type, markers in constraint_types.items():
            for marker in markers:
                if marker in sentence:
                    results["constraints"].append(sentence)
                    results["constraint_types"][const_type].append(sentence)
                    is_constraint = True
                    break
            if is_constraint:
                    break
    
        # 3. 识别复杂规则（同时包含条件和约束）
        if is_condition and is_constraint:
            results["combined_rules"].append(sentence)
    
    # 4. 识别语义连接词，寻找跨句子的条件-约束关系
    for i in range(len(sentences) - 1):
        current = sentences[i]
        next_sent = sentences[i+1]
        
        # 检查是否是"如果...那么..."结构
        is_current_condition = any(marker in current for marker in sum(condition_types.values(), []))
        is_next_constraint = any(marker in next_sent for marker in sum(constraint_types.values(), []))
        
        # 连接词检测
        connection_words = ['那么', '则', '就', '即', '因此', '故', '所以']
        has_connection = any(word in next_sent for word in connection_words)
        
        if is_current_condition and (is_next_constraint or has_connection):
            combined_rule = current + "；" + next_sent
            results["combined_rules"].append(combined_rule)
    
    # 5. 基于词性分析，优化条件和约束的抽取
    # 动词、情态动词、连词等词性对识别条件和约束很重要
    try:
        words_pos_list = []
        for sentence in sentences:
            words_pos = list(pseg.cut(sentence))
            words_pos_list.append(words_pos)
            
            # 基于词性的模式识别
            has_condition_pattern = False
            has_constraint_pattern = False
            
            # 条件模式：如果(cs)+动词(v)+名词(n)
            # 约束模式：情态动词(v)+动词(v)+名词(n)
            for i, (word, flag) in enumerate(words_pos):
                if flag == 'c' and i < len(words_pos) - 2:  # 连词后面还有至少两个词
                    next_word, next_flag = words_pos[i+1]
                    if next_flag.startswith('v'):  # 连词后面是动词
                        has_condition_pattern = True
                
                if flag == 'v' and word in ['应', '须', '需', '可', '能', '不能', '不得']:
                    if i < len(words_pos) - 1:
                        next_word, next_flag = words_pos[i+1]
                        if next_flag.startswith('v'):  # 情态动词后面是动词
                            has_constraint_pattern = True
            
            if has_condition_pattern and sentence not in results["conditions"]:
                results["conditions"].append(sentence)
                
            if has_constraint_pattern and sentence not in results["constraints"]:
                results["constraints"].append(sentence)
    except Exception as e:
        print(f"词性分析错误: {str(e)}")
    
    # 去重
    for key in results:
        if isinstance(results[key], list):
            results[key] = list(dict.fromkeys(results[key]))
        elif isinstance(results[key], dict):
            for subkey in results[key]:
                results[key][subkey] = list(dict.fromkeys(results[key][subkey]))
    
    # 返回增强的条件和约束
    return results["conditions"], results["constraints"], results

def identify_key_metrics(content):
    """识别规范中的关键指标和参数，包括数值参数、指标要求和阈值限定"""
    # 清理文本
    cleaned_content = re.sub(r'^\d+\.\d+\.\d+\.\d+\s+', '', content)
    
    # 扩展单位识别能力
    units = {
        '长度': ['mm', 'cm', 'm', 'km', '毫米', '厘米', '米', '千米'],
        '面积': ['mm²', 'cm²', 'm²', 'km²', '平方毫米', '平方厘米', '平方米', '平方千米'],
        '体积': ['ml', 'L', 'mL', 'l', '毫升', '升'],
        '质量': ['mg', 'g', 'kg', 't', '毫克', '克', '千克', '吨'],
        '压力': ['Pa', 'kPa', 'MPa', 'GPa', 'bar', 'mbar', '帕', '千帕', '兆帕'],
        '力': ['N', 'kN', 'MN', '牛顿', '千牛', '兆牛'],
        '温度': ['℃', '°C', 'K', '摄氏度', '开尔文'],
        '电压': ['mV', 'V', 'kV', '毫伏', '伏', '千伏'],
        '电流': ['mA', 'A', 'kA', '毫安', '安培', '千安'],
        '功率': ['mW', 'W', 'kW', 'MW', '毫瓦', '瓦', '千瓦', '兆瓦'],
        '频率': ['Hz', 'kHz', 'MHz', 'GHz', '赫兹', '千赫', '兆赫', '吉赫'],
        '时间': ['ms', 's', 'min', 'h', '毫秒', '秒', '分', '分钟', '小时', '天', '年'],
        '百分比': ['%', '百分比', '百分点'],
        '角度': ['°', '度', 'rad', '弧度'],
        '速率': ['m/s', 'km/h', '米/秒', '千米/小时'],
        '密度': ['kg/m³', 'g/cm³', '千克/立方米', '克/立方厘米']
    }
    
    # 构建更复杂的数值+单位模式
    unit_patterns = []
    all_units = []
    for unit_type, unit_list in units.items():
        all_units.extend(unit_list)
        
    # 按长度排序单位，避免部分匹配问题
    all_units.sort(key=len, reverse=True)
    
    # 构建单位识别模式
    unit_str = '|'.join([re.escape(u) for u in all_units])
    number_unit_pattern = rf'((?:\d+,\d+|\d+)(?:\.\d+)?)\s*({unit_str})'
    
    # 更复杂的指标模式：指标词 + 比较词 + 数值 + 单位
    comparison_words = ['不小于', '不大于', '不低于', '不高于', '小于', '大于', '等于', 
                       '至少', '最多', '最大', '最小', '低于', '高于', '超过', '达到',
                       '≥', '≤', '>', '<', '=']
    comp_str = '|'.join([re.escape(c) for c in comparison_words])
    
    # 构建指标名词+比较词+数值+单位的模式
    metric_names = ['温度', '压力', '速度', '频率', '效率', '功率', '电压', '电流', 
                   '强度', '密度', '精度', '浓度', '比例', '系数', '容量', '重量',
                   '硬度', '韧性', '含量', '厚度', '宽度', '长度', '高度', '深度',
                   '直径', '半径', '范围', '寿命', '周期', '间隔', '流量', '流速',
                   '时间', '耐久性', '可靠性', '性能', '指标', '参数', '阈值']
                   
    metric_str = '|'.join([re.escape(m) for m in metric_names])
    
    # 高级模式匹配
    complex_patterns = [
        # 模式1：指标词 + 比较词 + 数值 + 单位
        rf'({metric_str}).*?({comp_str}).*?(\d+\.?\d*).*?({unit_str})',
        
        # 模式2：数值 + 单位 + 比较词 + 指标词
        rf'(\d+\.?\d*).*?({unit_str}).*?({comp_str}).*?({metric_str})',
        
        # 模式3：比较词 + 数值 + 单位
        rf'({comp_str}).*?(\d+\.?\d*).*?({unit_str})',
        
        # 模式4：数值范围
        rf'(\d+\.?\d*).*?[-~至到].*?(\d+\.?\d*).*?({unit_str})'
    ]
    
    # 结果存储
    metrics = []
    metric_dict = {}  # 用于去重和组合相关指标
    
    # 1. 处理简单数值+单位模式
    for match in re.finditer(number_unit_pattern, cleaned_content):
        value = match.group(1).replace(',', '')  # 处理千分位
        unit = match.group(2)
        
        # 获取上下文，帮助识别指标名称
        context = get_context_around_match(cleaned_content, match.group(0), window=30)
        
        # 尝试从上下文中提取指标名称
        metric_name = None
        for name in metric_names:
            if name in context:
                metric_name = name
                break
        
        # 尝试识别阈值关系（大于、小于等）
        threshold_type = None
        for comp in comparison_words:
            if comp in context:
                threshold_type = comp
                break
        
        # 确定单位类型
        unit_type = None
        for type_name, type_units in units.items():
            if unit in type_units:
                unit_type = type_name
                break
                
        # 创建或更新指标记录
        metric_key = f"{metric_name or '未知指标'}-{unit}"
        if metric_key in metric_dict:
            # 已存在相关指标，添加新的值和关系
            metric_dict[metric_key]["values"].append({
            "value": value,
                "relationship": threshold_type,
                "context": context
            })
        else:
            # 创建新的指标记录
            metric_dict[metric_key] = {
                "name": metric_name or unit_type or "参数",
                "unit": unit,
                "unit_type": unit_type,
                "values": [{
                    "value": value,
                    "relationship": threshold_type,
                    "context": context
                }],
                "context": context
            }
    
    # 2. 处理复杂模式
    for pattern in complex_patterns:
        for match in re.finditer(pattern, cleaned_content):
            context = get_context_around_match(cleaned_content, match.group(0), window=40)
            
            # 根据不同模式提取不同组
            if pattern == complex_patterns[0]:  # 模式1
                metric_name = match.group(1)
                relationship = match.group(2)
                value = match.group(3)
                unit = match.group(4)
            elif pattern == complex_patterns[1]:  # 模式2
                value = match.group(1)
                unit = match.group(2)
                relationship = match.group(3)
                metric_name = match.group(4)
            elif pattern == complex_patterns[2]:  # 模式3
                relationship = match.group(1)
                value = match.group(2)
                unit = match.group(3)
                # 尝试从上下文中找出指标名称
                metric_name = None
                for name in metric_names:
                    if name in context:
                        metric_name = name
                        break
            elif pattern == complex_patterns[3]:  # 模式4（范围）
                min_value = match.group(1)
                max_value = match.group(2)
                unit = match.group(3)
                relationship = "范围"
                # 尝试从上下文中找出指标名称
                metric_name = None
                for name in metric_names:
                    if name in context:
                        metric_name = name
                        break
                        
                # 特殊处理范围值
                metric_key = f"{metric_name or '未知指标'}-{unit}-范围"
                if metric_key not in metric_dict:
                    metric_dict[metric_key] = {
                        "name": metric_name or "参数范围",
                        "unit": unit,
                        "values": [{
                            "min_value": min_value,
                            "max_value": max_value,
                            "relationship": "范围",
                            "context": context
                        }],
                "context": context,
                        "is_range": True
                    }
                continue
            
            # 确定单位类型
            unit_type = None
            for type_name, type_units in units.items():
                if unit in type_units:
                    unit_type = type_name
                    break
            
            # 创建或更新指标记录
            metric_key = f"{metric_name or '未知指标'}-{unit}"
            if metric_key in metric_dict:
                metric_dict[metric_key]["values"].append({
                    "value": value,
                    "relationship": relationship,
                    "context": context
                })
            else:
                metric_dict[metric_key] = {
                    "name": metric_name or unit_type or "参数",
                    "unit": unit,
                    "unit_type": unit_type,
                    "values": [{
                        "value": value,
                        "relationship": relationship,
                        "context": context
                    }],
                    "context": context
                }
    
    # 3. 处理特殊规范术语
    special_terms = [
        r'([\u4e00-\u9fa5]{2,8})(级别|等级|标准|规格)',
        r'([\u4e00-\u9fa5]{2,8})(指标|参数).*?(\d+\.?\d*)',
        r'符合([\u4e00-\u9fa5]{2,8})要求'
    ]
    
    for pattern in special_terms:
        for match in re.finditer(pattern, cleaned_content):
            context = get_context_around_match(cleaned_content, match.group(0), window=30)
            
            # 根据模式决定处理方式
            if pattern == special_terms[0]:  # 级别/等级/标准/规格
                item_name = match.group(1) + match.group(2)
                metric_dict[item_name] = {
                    "name": item_name,
                    "type": "规格标准",
                    "context": context,
                    "is_standard": True
                }
            elif pattern == special_terms[1]:  # 指标/参数
                item_name = match.group(1) + match.group(2)
                value = match.group(3)
                metric_dict[item_name] = {
                    "name": item_name,
                    "value": value,
                    "context": context,
                    "is_parameter": True
                }
            elif pattern == special_terms[2]:  # 符合...要求
                requirement = match.group(1) + "要求"
                metric_dict[requirement] = {
                    "name": requirement,
                    "type": "合规要求",
                    "context": context,
                    "is_requirement": True
                }
    
    # 4. 格式化输出结果
    for key, data in metric_dict.items():
        # 基本信息
        metric = {
            "name": data.get("name", "指标"),
            "unit": data.get("unit", ""),
            "context": data.get("context", "")
        }
        
        # 添加额外属性
        if "is_range" in data and data["is_range"]:
            metric["is_range"] = True
            if "values" in data and data["values"]:
                metric["min_value"] = data["values"][0].get("min_value", "")
                metric["max_value"] = data["values"][0].get("max_value", "")
        elif "values" in data and data["values"]:
            # 提取值和关系
            metric["values"] = [v.get("value", "") for v in data["values"]]
            relations = [v.get("relationship", "") for v in data["values"]]
            # 去掉空关系
            relations = [r for r in relations if r]
            if relations:
                metric["relationship"] = relations[0]  # 使用第一个关系表示
        
        # 复制其他特殊字段
        for special_field in ["is_standard", "is_parameter", "is_requirement"]:
            if special_field in data:
                metric[special_field] = data[special_field]
        
        metrics.append(metric)
    
    return metrics

def get_context_around_match(text, match, window=10):
    """获取匹配项周围的上下文"""
    start = text.find(match)
    if start == -1:
        return ""
    
    # 计算上下文窗口
    ctx_start = max(0, start - window)
    ctx_end = min(len(text), start + len(match) + window)
    
    return text[ctx_start:ctx_end]

def generate_enhanced_explanation(content, keywords, technical_entities, structure, conditions, constraints, metrics, entity=None, key_points=None):
    """生成规范的增强解释，融合多种NLP分析结果，提供更全面的解释和见解，支持智能重点解析"""
    # 移除规范编号前缀
    cleaned_content = re.sub(r'^\d+\.\d+\.\d+\.\d+\s+', '', content)
    
    # 尝试获取第三个参数，即完整条件和约束分析结果
    full_analysis = None
    if isinstance(constraints, list) and len(constraints) >= 3 and isinstance(constraints[2], dict):
        full_analysis = constraints[2]
        
    # 提取主要内容和要点
    sentences = re.split(r'[。；.;!！?？]', cleaned_content)
    sentences = [s.strip() for s in sentences if s.strip()]
    
    # 1. 提取主要主语和谓语
    # 首先使用结构分析中提取的信息
    main_subject = structure.get("main_subject", "")
    main_verb = structure.get("main_verb", "")
    
    if not main_subject:
        # 退化到简单分析
        parts = sentences[0].split('，') if sentences else [""]
        main_subject = parts[0]
        
    # 构建简化版规范描述
    if main_subject and main_verb:
        simplified = f"{main_subject}{main_verb}"
        if len(simplified) < 8 and sentences:  # 如果太短，使用第一个句子
            simplified = sentences[0]
    else:
        simplified = sentences[0] if sentences else cleaned_content[:50]
    
    # 2. 基于关键词突出重要概念
    highlighted_content = cleaned_content
    # 按关键词长度降序排序，避免短词替换影响长词
    sorted_keywords = sorted(keywords, key=len, reverse=True)
    for keyword in sorted_keywords:
        if keyword and keyword in highlighted_content:
            # 使用非贪婪匹配，避免替换部分词
            pattern = re.compile(re.escape(keyword))
            highlighted_content = pattern.sub(f"【{keyword}】", highlighted_content)
    
    # 3. 规范类型识别 - 使用更复杂的算法
    spec_types = {
        "安全要求": ["安全", "防护", "保护", "危险", "风险", "事故", "防范", "安保", "警示"],
        "技术要求": ["技术", "规格", "性能", "功能", "特性", "参数", "指标", "运行", "操作"],
        "测试规范": ["测试", "试验", "检测", "检验", "验证", "测量", "评估", "校准", "监测"],
        "环境要求": ["环境", "温度", "湿度", "气候", "污染", "排放", "生态", "绿色", "可持续"],
        "质量要求": ["质量", "品质", "可靠性", "耐久性", "使用寿命", "故障率", "合格率"],
        "管理要求": ["管理", "流程", "程序", "控制", "监督", "记录", "文件", "报告", "责任"],
        "施工要求": ["施工", "安装", "建设", "设计", "图纸", "工程", "建筑", "现场"],
        "使用要求": ["使用", "用户", "操作", "维护", "保养", "说明", "指导"]
    }
    
    # 计算每种类型的匹配度
    type_scores = {t: 0 for t in spec_types}
    for spec_type, indicators in spec_types.items():
        for indicator in indicators:
            if indicator in cleaned_content:
                type_scores[spec_type] += 1
                
    # 获取得分最高的规范类型
    spec_type = max(type_scores.items(), key=lambda x: x[1])[0]
    if type_scores[spec_type] == 0:  # 如果没有匹配，默认为技术要求
        spec_type = "技术要求"
    
    # 4. 严格程度评估 - 基于结构分析的结果
    strictness_level = "一般要求"
    strictness_score = 0
    
    # 使用结构分析中的重要性结果
    if structure.get("importance") == "高":
        strictness_level = "强制要求"
    else:
        # 强制词汇评分
        strict_words = {
            "必须": 3, "严禁": 3, "不得": 3, "强制": 3, "强制性": 3,
            "严格": 2, "严厉": 2, "责令": 2, "务必": 2,
            "应": 1, "需要": 1, "应当": 1
        }
        
        for word, score in strict_words.items():
            strictness_score += cleaned_content.count(word) * score
            
        if strictness_score >= 3:
            strictness_level = "强制要求"
        elif strictness_score >= 1:
            strictness_level = "约束性要求"
    
    # 5. 生成技术要点摘要
    key_technical_points = []
    technical_entity_context = {}
    
    # 为每个技术实体找出最相关的句子
    for tech_entity in technical_entities[:5]:  # 增加到5个技术实体
        relevant_sentences = []
        for sentence in sentences:
            if tech_entity in sentence:
                relevant_sentences.append(sentence)
                
        if relevant_sentences:
            # 选择最相关的句子
            technical_entity_context[tech_entity] = relevant_sentences[0]
            key_technical_points.append(relevant_sentences[0])
    
    # 6. 构建增强解释结果
    enhanced_explanation = {
        "simplified": simplified,
        "highlighted": highlighted_content,
        "keywords": keywords,
        "spec_type": spec_type,
        "strictness_level": strictness_level,
        "key_points": [],               # 关键点(留空，后面会填充)
        "intelligent_key_points": [],   # 智能提取的重点
        "technical_summary": key_technical_points[:4],  # 技术要点摘要
        "technical_entities": technical_entity_context,  # 技术实体对应的上下文
        "requirements": structure.get("requirements", [])[:4],  # 主要要求
        "constraints": structure.get("constraints", [])[:3],  # 主要约束
        "key_constraints": constraints[:3] if isinstance(constraints, list) else [],  # 保持兼容
        "conditions": conditions[:3] if isinstance(conditions, list) else [],  # 条件语句
        "application_scope": structure.get("scope") or get_application_scope(cleaned_content, entity),  # 应用范围
        "purpose": structure.get("purpose", ""),  # 规范目的
        "importance": structure.get("importance", ""),  # 重要程度
        "quantitative": structure.get("quantitative", [])[:3],  # 量化指标
        "references": structure.get("references", []),  # 引用标准
        "key_metrics": [],               # 关键指标
        "rule_relationships": []         # 规则间关系
    }
    
    # 使用智能提取的重点内容
    if key_points:
        enhanced_explanation["intelligent_key_points"] = key_points
        # 同时保留简单的key_points以保持兼容性
        simple_key_points = [point["content"] for point in key_points[:3]]
        enhanced_explanation["key_points"] = simple_key_points
    
    # 7. 处理完整的条件和约束分析结果
    if full_analysis:
        # 添加条件类型细分
        for condition_type, conditions_list in full_analysis.get("condition_types", {}).items():
            if conditions_list:
                enhanced_explanation[f"condition_{condition_type}"] = conditions_list[:2]
                
        # 添加约束类型细分
        for constraint_type, constraints_list in full_analysis.get("constraint_types", {}).items():
            if constraints_list:
                enhanced_explanation[f"constraint_{constraint_type}"] = constraints_list[:2]
                
        # 添加组合规则
        enhanced_explanation["combined_rules"] = full_analysis.get("combined_rules", [])[:3]
    
    # 8. 处理关键指标信息
    formatted_metrics = []
    
    # 按照类型整理指标
    metrics_by_type = {}
    for metric in metrics:
        if "name" in metric:
            metric_type = "常规指标"
            if "is_standard" in metric:
                metric_type = "标准规格"
            elif "is_range" in metric:
                metric_type = "范围指标"
            elif "is_requirement" in metric:
                metric_type = "符合性要求"
            
            if metric_type not in metrics_by_type:
                metrics_by_type[metric_type] = []
            metrics_by_type[metric_type].append(metric)
    
    # 为每种类型选择最重要的指标
    for metric_type, metric_list in metrics_by_type.items():
        # 最多选择每种类型的2个指标
        for metric in metric_list[:2]:
            formatted_metric = {
                "name": metric.get("name", "指标"),
                "type": metric_type,
                "context": metric.get("context", "")[:50] + "..." if len(metric.get("context", "")) > 50 else metric.get("context", "")
            }
            
            # 添加不同类型指标的特定信息
            if "is_range" in metric and metric.get("is_range"):
                formatted_metric["min_value"] = metric.get("min_value", "")
                formatted_metric["max_value"] = metric.get("max_value", "")
                formatted_metric["unit"] = metric.get("unit", "")
            elif "values" in metric and metric.get("values"):
                formatted_metric["value"] = metric.get("values")[0] if metric.get("values") else ""
                formatted_metric["relationship"] = metric.get("relationship", "")
                formatted_metric["unit"] = metric.get("unit", "")
            
            formatted_metrics.append(formatted_metric)
    
    enhanced_explanation["key_metrics"] = formatted_metrics
    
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
        enhanced_explanation["key_points"] = [candidate[0] for candidate in key_point_candidates[:3]]
    
    # 10. 生成规范类别分类结果
    content_categories = []
    category_indicators = {
        "规范类": ["规范", "标准", "法规", "条例", "GB", "ISO"],
        "产品类": ["产品", "设备", "装置", "部件", "组件", "材料"],
        "工艺类": ["工艺", "流程", "制造", "生产", "加工", "装配"],
        "人员类": ["人员", "操作员", "工人", "技师", "管理", "责任"]
    }
    
    for category, indicators in category_indicators.items():
        if any(indicator in cleaned_content for indicator in indicators):
            content_categories.append(category)
    
    if content_categories:
        enhanced_explanation["content_categories"] = content_categories
    else:
        enhanced_explanation["content_categories"] = ["技术类"]
    
    # 11. 提取时间和空间约束
    if structure.get("temporal"):
        enhanced_explanation["temporal_constraints"] = structure.get("temporal")[:2]
    
    if structure.get("spatial"):
        enhanced_explanation["spatial_constraints"] = structure.get("spatial")[:2]
    
    return enhanced_explanation

def get_application_scope(content, entity=None):
    """识别规范的应用范围"""
    # 尝试从文本中识别应用范围
    scope_patterns = [
        r'适用于([\u4e00-\u9fa5]+)',
        r'适用范围[：:]([\u4e00-\u9fa5]+)',
        r'应用于([\u4e00-\u9fa5]+)'
    ]
    
    for pattern in scope_patterns:
        matches = re.findall(pattern, content)
        if matches:
            return matches[0]
    
    # 如果没有明确的范围描述，尝试基于实体名和关键词推断
    if entity:
        words = list(jieba.cut(content))
        # 找出紧跟实体后面的动词或形容词
        try:
            entity_pos = words.index(entity)
            if entity_pos < len(words) - 2:
                return entity + words[entity_pos + 1]
        except ValueError:
            pass
    
    # 默认返回一个基础描述
    return "相关技术领域"

def extract_key_points(content, keywords, technical_entities, structure, graph=None):
    """智能提取规范的重点内容，基于多维度分析，并解析句子中的实体"""
    # 清理文本
    cleaned_content = re.sub(r'^\d+\.\d+\.\d+\.\d+\s+', '', content)
    
    # 分割成句子
    sentences = re.split(r'[。；.;!！?？]', cleaned_content)
    sentences = [s.strip() for s in sentences if s.strip()]
    
    # 句子评分系统
    sentence_scores = {}
    
    # 1. 基于关键词的评分
    for i, sentence in enumerate(sentences):
        # 初始化分数
        score = 0
        
        # 关键词匹配评分
        keyword_matches = 0
        for keyword in keywords:
            if keyword in sentence:
                score += 2  # 每个关键词+2分
                keyword_matches += 1
        
        # 多关键词加权（句子包含多个关键词更重要）
        if keyword_matches > 1:
            score += keyword_matches * 1.5
            
        # 技术实体匹配评分
        for entity in technical_entities:
            if entity in sentence:
                score += 1.5  # 每个技术实体+1.5分
        
        # 2. 基于句子位置的评分
        # 第一句通常包含主题，最后几句通常是总结
        if i == 0:
            score += 3  # 第一句+3分
        elif i == len(sentences) - 1:
            score += 2  # 最后一句+2分
            
        # 3. 基于句子结构的评分
        # 包含规范关键动词的句子更重要
        important_verbs = ["必须", "应当", "应该", "不得", "禁止", "需要", "确保", "符合"]
        for verb in important_verbs:
            if verb in sentence:
                score += 2.5  # 包含规范动词+2.5分
                
        # 4. 基于句子长度的评分
        # 过短或过长的句子可能不是好的要点
        length = len(sentence)
        if 10 <= length <= 50:  # 合适长度的句子
            score += 1
        elif length > 50:
            score -= 1  # 过长句子减分
            
        # 5. 基于结构分析的评分
        # 如果句子是已识别的要求、约束或条件，增加分数
        if sentence in structure.get("requirements", []):
            score += 3  # 要求+3分
        if sentence in structure.get("constraints", []):
            score += 3  # 约束+3分
        if sentence in structure.get("conditions", []):
            score += 2  # 条件+2分
        if sentence in structure.get("quantitative", []):
            score += 3  # 量化指标+3分
            
        # 记录分数
        sentence_scores[sentence] = score
        
    # 按分数排序句子
    ranked_sentences = sorted(sentence_scores.items(), key=lambda x: x[1], reverse=True)
    
    # 提取分数最高的句子作为重点，最多5个
    key_points = [sentence for sentence, score in ranked_sentences[:5]]
    
    # 如果提取的重点太少，尝试通过规则补充
    if len(key_points) < 3:
        # 确保包含主要主语和条件
        if structure.get("main_subject") and sentences:
            for sentence in sentences:
                if structure["main_subject"] in sentence and sentence not in key_points:
                    key_points.append(sentence)
                    break
        
        # 确保包含定量指标
        quantitative_found = False
        for sentence in sentences:
            if re.search(r'\d+', sentence) and sentence not in key_points:
                key_points.append(sentence)
                quantitative_found = True
                break
    
    # 为每个重点添加分类标签和实体解析
    labeled_key_points = []
    for point in key_points:
        label = "核心要求"  # 默认标签
        
        # 判断类型
        if any(word in point for word in ["不得", "禁止", "严禁"]):
            label = "禁止性规定"
        elif any(word in point for word in ["必须", "应当", "应"]):
            label = "强制性要求"
        elif any(word in point for word in ["可以", "可", "建议", "推荐"]):
            label = "建议性要求"
        elif re.search(r'\d+\.?\d*\s*(?:MPa|kPa|mm|cm|kg|℃|°C|V|A|%)', point):
            label = "指标要求"
        elif any(word in point for word in ["如果", "当", "若", "情况下"]):
            label = "条件规定"
        
        key_point = {
            "content": point,
            "type": label,
            "importance": sentence_scores.get(point, 0)
        }
        
        # 使用实体解析功能
        if graph:
            try:
                # 添加句子中实体的解析
                entity_analysis = explain_sentence_entities(point, technical_entities, keywords, graph)
                key_point["entity_analysis"] = entity_analysis
            except Exception as e:
                print(f"实体解析失败: {str(e)}")
                # 如果解析失败，提供基本解析
                key_point["entity_analysis"] = {
                    "original_sentence": point,
                    "explanation": "该句包含规范重要信息，但详细解析失败",
                    "entities": [],
                    "key_concepts": []
                }
        else:
            # 如果没有提供图谱对象，只做简单标记
            found_entities = []
            for entity in technical_entities:
                if entity in point:
                    found_entities.append(entity)
                    
            key_point["entity_analysis"] = {
                "original_sentence": point,
                "explanation": "规范重要信息",
                "entities": [{"name": entity, "concept": ""} for entity in found_entities[:3]],
                "key_concepts": []
            }
            
        labeled_key_points.append(key_point)
    
    return labeled_key_points

def explain_sentence_entities(sentence, technical_entities, keywords, graph):
    """对句子中的关键实体进行解释，并提供整体句子分析"""
    result = {
        "original_sentence": sentence,
        "entities": [],
        "explanation": "",
        "key_concepts": []
    }
    
    # 1. 识别句子中的关键实体
    found_entities = []
    for entity in technical_entities:
        if entity in sentence:
            found_entities.append(entity)
    
    # 也检查句子中的关键词
    for keyword in keywords:
        if keyword in sentence and keyword not in found_entities:
            found_entities.append(keyword)
    
    # 2. 为每个找到的实体查找解释
    for entity in found_entities:
        entity_info = {
            "name": entity,
            "concept": "",
            "related_entities": []
        }
        
        # 尝试从知识图谱中查找实体解释
        try:
            query = """
            MATCH (n {name: $name})
            RETURN n.name as name, 
                   labels(n) as labels,
                   n.content as content,
                   n.description as description
            LIMIT 1
            """
            
            result_from_graph = graph.run(query, name=entity).data()
            
            if result_from_graph:
                node = result_from_graph[0]
                entity_info["concept"] = node.get("description") or node.get("content") or f"技术概念：{entity}"
                entity_info["type"] = node.get("labels")[0] if node.get("labels") else "技术实体"
                
                # 查找相关实体
                query_related = """
                MATCH (n {name: $name})-[r]-(m)
                RETURN m.name as name, type(r) as relation
                LIMIT 5
                """
                related = graph.run(query_related, name=entity).data()
                if related:
                    entity_info["related_entities"] = [
                        {"name": item["name"], "relation": item["relation"]} 
                        for item in related if item["name"]
                    ]
            else:
                # 如果在图谱中没找到，生成基于上下文的解释
                entity_info["concept"] = generate_entity_concept_from_context(entity, sentence)
        except Exception as e:
            print(f"查询实体'{entity}'失败: {str(e)}")
            entity_info["concept"] = generate_entity_concept_from_context(entity, sentence)
            
        result["entities"].append(entity_info)
    
    # 3. 生成整体句子分析
    if found_entities:
        result["explanation"] = analyze_sentence_with_entities(sentence, result["entities"])
    else:
        result["explanation"] = "该句中未识别到关键实体或技术术语。"
    
    # 4. 提取关键概念
    result["key_concepts"] = extract_key_concepts(sentence, found_entities)
    
    return result

def generate_entity_concept_from_context(entity, context):
    """根据上下文生成实体的概念解释"""
    # 根据实体词的特征判断其概念类别
    concept = ""
    
    # 判断是否是设备/系统类
    if any(suffix in entity for suffix in ["系统", "设备", "装置", "器", "机"]):
        concept = f"{entity}是一种设备或系统组件"
        
    # 判断是否是材料类
    elif any(suffix in entity for suffix in ["材料", "钢", "合金", "金属", "非金属"]):
        concept = f"{entity}是一种工程材料"
        
    # 判断是否是工艺/方法类
    elif any(suffix in entity for suffix in ["工艺", "方法", "技术", "工法", "处理"]):
        concept = f"{entity}是一种工艺或处理方法"
        
    # 判断是否是参数/指标类
    elif any(suffix in entity for suffix in ["率", "度", "数", "值", "系数", "指标", "参数"]):
        concept = f"{entity}是一种技术参数或性能指标"
        
    # 判断是否是标准/规范类
    elif any(suffix in entity for suffix in ["标准", "规范", "规程", "规定", "规则"]):
        concept = f"{entity}是一项技术标准或规范"
    
    # 如果无法判断类别，给出通用解释
    else:
        concept = f"{entity}是本规范中的一个技术术语"
    
    return concept

def analyze_sentence_with_entities(sentence, entities):
    """基于识别的实体分析整个句子"""
    # 分析句子的基本结构和类型
    sentence_type = ""
    if any(word in sentence for word in ["应", "必须", "需要", "要求"]):
        sentence_type = "要求型句子，明确了必要条件或规定"
    elif any(word in sentence for word in ["不得", "禁止", "严禁", "不应"]):
        sentence_type = "禁止型句子，明确了禁止事项"
    elif any(word in sentence for word in ["建议", "宜", "可以", "推荐"]):
        sentence_type = "建议型句子，提供推荐做法"
    elif any(word in sentence for word in ["如果", "当", "若", "情况下"]):
        sentence_type = "条件型句子，说明了特定条件下的规定"
    else:
        sentence_type = "描述型句子，提供了技术信息或说明"
    
    # 结合实体生成解释
    entity_names = [e["name"] for e in entities]
    if len(entity_names) > 1:
        entities_text = "、".join(entity_names[:-1]) + "和" + entity_names[-1]
    elif len(entity_names) == 1:
        entities_text = entity_names[0]
    else:
        entities_text = "相关技术内容"
    
    # 分析句子意图
    if "当" in sentence or "如果" in sentence:
        main_analysis = f"该句描述了在特定条件下关于{entities_text}的规定。"
    elif "应" in sentence:
        main_analysis = f"该句规定了{entities_text}应满足的技术要求。"
    elif "不应" in sentence or "不得" in sentence:
        main_analysis = f"该句明确禁止了关于{entities_text}的某些做法或情况。"
    else:
        main_analysis = f"该句提供了关于{entities_text}的技术信息。"
    
    return f"{sentence_type}。{main_analysis}"

def extract_key_concepts(sentence, entities):
    """从句子中提取关键概念"""
    concepts = []
    
    # 分析句子中的技术动作
    actions = ["焊接", "安装", "设计", "选择", "检测", "测试", "使用", "应用",
               "控制", "监测", "防护", "处理", "计算", "建造", "连接", "增强"]
    
    for action in actions:
        if action in sentence:
            concepts.append({
                "type": "技术动作",
                "concept": action
            })
    
    # 分析句子中的技术参数
    # 查找数值+单位模式
    param_matches = re.finditer(r'(\d+\.?\d*)\s*(MPa|kPa|mm|cm|m|kg|g|℃|°C|%|V)', sentence)
    for match in param_matches:
        value = match.group(1)
        unit = match.group(2)
        concepts.append({
            "type": "技术参数",
            "concept": f"{value}{unit}"
        })
    
    # 分析句子中的技术状态
    states = ["正常", "异常", "稳定", "不稳定", "合格", "不合格", "达标", "不达标"]
    for state in states:
        if state in sentence:
            concepts.append({
                "type": "技术状态",
                "concept": state
            })
    
    # 如果没有提取到足够的概念，增加实体作为概念
    if len(concepts) < 2:
        for entity in entities:
            if len([c for c in concepts if c["concept"] == entity]) == 0:  # 避免重复
                concepts.append({
                    "type": "核心实体",
                    "concept": entity
                })
    
    return concepts[:3]  # 最多返回3个关键概念

if __name__ == '__main__':
    app.run(debug=True) 