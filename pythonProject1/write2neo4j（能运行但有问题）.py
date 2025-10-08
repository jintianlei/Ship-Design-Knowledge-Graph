import os
import json
import csv
from py2neo import Graph, Node, Relationship
from collections import defaultdict


def build_neo4j_graph():
    """Initialize and connect to Neo4j database"""
    neo4j_graph = Graph('neo4j://localhost:7687', auth=('neo4j', 'Qwe123...'))
    neo4j_graph.delete_all()  # Clear existing data
    return neo4j_graph


def load_synonyms(same_path):
    """Load synonym replacement dictionary"""
    replace_dict = {}
    try:
        with open(same_path, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    data = json.loads(line)
                    if "same_word" in data and isinstance(data["same_word"], list):
                        main_word = data["same_word"][0]
                        for synonym in data["same_word"][1:]:
                            replace_dict[synonym] = main_word
                except json.JSONDecodeError as e:
                    print(f"Synonym JSON error: {e}")
    except FileNotFoundError:
        print(f"Synonym file not found: {same_path}")
    return replace_dict


def load_relation_types(relation_path):
    """Load relationship type mappings"""
    relation_types = {}
    try:
        with open(relation_path, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            next(reader)  # Skip header
            for row in reader:
                if len(row) >= 3:
                    type_id, type_name, relation_word = row
                    relation_types[relation_word.strip()] = {
                        'type_id': type_id.strip(),
                        'type_name': type_name.strip()
                    }
    except FileNotFoundError:
        print(f"Relation file not found: {relation_path}")
    return relation_types


def extract_node_category(data):
    """Extract node category from data"""
    categories = data.get('关系', [])
    if len(categories) > 6:
        return categories[6]  # 7th position as category
    return 'Entity'  # Default


def print_node_type_stats(node_dict):
    """Print node type distribution"""
    type_counter = defaultdict(int)
    for node in node_dict.values():
        labels = list(node.labels) if hasattr(node, 'labels') else ['Entity']
        main_label = labels[0] if labels else 'Entity'
        type_counter[main_label] += 1

    print("\nNode Type Statistics:")
    print("-" * 30)
    for node_type, count in sorted(type_counter.items(), key=lambda x: x[1], reverse=True):
        print(f"{node_type}: {count}")
    print("-" * 30)


def process_lexicon_data(neo4j_graph, json_path, replace_dict, relation_types):
    """Process and import data into Neo4j"""
    if not os.path.exists(json_path):
        print(f"Data file not found: {json_path}")
        return

    node_dict = {}
    rel_counter = {}

    # Data import
    with open(json_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            try:
                data = json.loads(line.strip())
                rel_word = data.get('关系', [''])[0].strip()
                name1 = data.get('关系', ['', '', ''])[2].strip()
                name2 = data.get('关系', ['', '', '', ''])[3].strip()

                if not all([rel_word, name1, name2]):
                    continue

                name1 = replace_dict.get(name1, name1)
                name2 = replace_dict.get(name2, name2)

                rel_info = relation_types.get(rel_word, {
                    'type_id': '0',
                    'type_name': rel_word
                })

                category1 = extract_node_category(data)
                category2 = extract_node_category(data)

                node1 = node_dict.get(name1)
                if not node1:
                    node1 = Node(category1, name=name1)
                    neo4j_graph.create(node1)
                    node_dict[name1] = node1

                node2 = node_dict.get(name2)
                if not node2:
                    node2 = Node(category2, name=name2)
                    neo4j_graph.create(node2)
                    node_dict[name2] = node2

                relationship = Relationship(
                    node1,
                    rel_info['type_name'].upper(),
                    node2,
                    rel_type_id=rel_info['type_id'],
                    rel_word=rel_word
                )

                relationship.update({
                    'content': data.get('句子', ''),
                    'confidence': float(data.get('置信度', [0])[0]),
                    'source': 'lexicon.json',
                    'line_num': line_num
                })

                rel_key = f"{name1}-{rel_info['type_name']}-{name2}"
                rel_counter[rel_key] = rel_counter.get(rel_key, 0) + 1
                relationship['weight'] = rel_counter[rel_key]

                neo4j_graph.create(relationship)

                if line_num % 100 == 0:
                    print(f"Processed {line_num} records...")

            except Exception as e:
                print(f"Line {line_num} error: {str(e)}")
                continue

    print_node_type_stats(node_dict)
    print(f"\nImport completed: {len(node_dict)} nodes, {len(rel_counter)} relationships")

    # Pure Cypher solution for disconnected components
    print("\nDetecting disconnected components (pure Cypher)...")

    # Step 1: Find the most connected node as anchor
    anchor_result = neo4j_graph.run("""
    MATCH (n)
    WITH n, COUNT { (n)--() } AS degree
    ORDER BY degree DESC
    LIMIT 1
    RETURN id(n) AS anchorId
    """).data()

    if not anchor_result:
        print("No nodes found in graph")
        return

    anchor_id = anchor_result[0]['anchorId']
    print(f"Using anchor node ID: {anchor_id}")

    # Step 2: Mark all nodes in main component (using iterative approach)
    print("Marking main component nodes...")
    neo4j_graph.run("""
    MATCH (n) 
    SET n._in_main = false
    """)

    neo4j_graph.run("""
    MATCH (anchor) 
    WHERE id(anchor) = $anchorId
    SET anchor._in_main = true
    """, parameters={"anchorId": anchor_id})

    changed = 1
    iteration = 0
    while changed > 0 and iteration < 100:  # Prevent infinite loops
        result = neo4j_graph.run("""
        MATCH (src)-[r]-(dst)
        WHERE src._in_main = true AND dst._in_main = false
        WITH dst LIMIT 10000
        SET dst._in_main = true
        RETURN count(dst) AS marked
        """).data()
        changed = result[0]['marked'] if result else 0
        iteration += 1
        print(f"Iteration {iteration}: Marked {changed} new nodes")

    # Step 3: Delete disconnected nodes (batch processing)
    print("\nDeleting disconnected nodes...")
    total_deleted = 0
    batch_size = 1000
    while True:
        result = neo4j_graph.run("""
        MATCH (n)
        WHERE n._in_main = false
        WITH n LIMIT $batch
        DETACH DELETE n
        RETURN count(n) AS deleted
        """, parameters={"batch": batch_size}).data()

        deleted = result[0]['deleted'] if result else 0
        total_deleted += deleted

        if deleted == 0:
            break
        print(f"Deleted batch of {deleted} nodes (total: {total_deleted})")

    # Clean up
    neo4j_graph.run("""
    MATCH (n)
    WHERE n._in_main = true
    REMOVE n._in_main
    """)

    # Final stats - FIXED UNION query
    stats = neo4j_graph.run("""
    MATCH (n)
    RETURN count(n) AS count, 'nodes' AS type
    UNION ALL
    MATCH ()-[r]->()
    RETURN count(r) AS count, 'relationships' AS type
    """).data()

    print("\nFinal graph statistics:")
    for stat in stats:
        print(f"- {stat['type'].capitalize()}: {stat['count']}")
    print(f"- Total disconnected nodes removed: {total_deleted}")


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    json_path = os.path.join(base_dir, 'lexicon.json')
    same_path = os.path.join(base_dir, 'same_word.json')
    relation_path = os.path.join(base_dir, 'relation.csv')

    graph = build_neo4j_graph()
    synonyms = load_synonyms(same_path)
    relation_types = load_relation_types(relation_path)
    process_lexicon_data(graph, json_path, synonyms, relation_types)


if __name__ == "__main__":
    main()