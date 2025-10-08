// 搜索实体
async function searchEntity() {
    const keyword = document.getElementById('searchInput').value.trim();
    if (!keyword) {
        alert('请输入搜索关键词');
        return;
    }

    try {
        const response = await fetch(`/api/search?keyword=${encodeURIComponent(keyword)}`);
        const data = await response.json();
        
        if (data.success) {
            displaySearchResults(data.results);
        } else {
            alert(data.message || '搜索失败');
        }
    } catch (error) {
        console.error('搜索出错:', error);
        alert('搜索请求失败');
    }
}

// 显示搜索结果
function displaySearchResults(results) {
    const resultsDiv = document.getElementById('searchResults');
    const resultsList = document.getElementById('resultsList');
    
    resultsList.innerHTML = '';
    
    if (results.length === 0) {
        resultsList.innerHTML = '<div class="list-group-item">未找到相关实体</div>';
    } else {
        results.forEach(result => {
            const item = document.createElement('button');
            item.className = 'list-group-item list-group-item-action';
            item.textContent = `${result.name} (${result.labels.join(', ')})`;
            item.onclick = () => showEntityDetails(result.name);
            resultsList.appendChild(item);
        });
    }
    
    resultsDiv.style.display = 'block';
    document.getElementById('entityDetails').style.display = 'none';
    document.getElementById('specifications').style.display = 'none';
}

// 显示实体详情
async function showEntityDetails(entityName) {
    try {
        const [detailsResponse, specsResponse] = await Promise.all([
            fetch(`/api/entity_details?name=${encodeURIComponent(entityName)}`),
            fetch(`/api/specs?name=${encodeURIComponent(entityName)}`)
        ]);
        
        const detailsData = await detailsResponse.json();
        const specsData = await specsResponse.json();
        
        if (detailsData.success) {
            displayEntityDetails(detailsData.details);
        } else {
            alert(detailsData.message || '获取实体详情失败');
        }
        
        if (specsData.success) {
            displaySpecifications(specsData.specifications);
        } else {
            document.getElementById('specifications').style.display = 'none';
        }
    } catch (error) {
        console.error('获取详情出错:', error);
        alert('获取详情请求失败');
    }
}

// 显示实体详情
function displayEntityDetails(details) {
    const detailsDiv = document.getElementById('entityDetails');
    const nameElement = document.getElementById('entityName');
    const typeElement = document.getElementById('entityType');
    const relationshipsList = document.getElementById('relationshipsList');
    
    nameElement.textContent = details.name;
    typeElement.textContent = `类型: ${details.labels.join(', ')}`;
    
    relationshipsList.innerHTML = '';
    if (details.relationships && details.relationships.length > 0) {
        details.relationships.forEach(rel => {
            const item = document.createElement('li');
            item.className = 'relationship-item';
            item.innerHTML = `
                <span class="relationship-type">${rel.rel}</span>
                <span class="relationship-target">${rel.target}</span>
            `;
            relationshipsList.appendChild(item);
        });
    } else {
        relationshipsList.innerHTML = '<li class="list-group-item">无关联关系</li>';
    }
    
    detailsDiv.style.display = 'block';
}

// 显示规范详情
function displaySpecifications(specs) {
    const specsDiv = document.getElementById('specifications');
    const specsList = document.getElementById('specsList');
    
    specsList.innerHTML = '';
    
    if (specs.length === 0) {
        specsList.innerHTML = '<div class="list-group-item">未找到相关规范</div>';
    } else {
        specs.forEach(spec => {
            const item = document.createElement('div');
            item.className = 'spec-item';
            item.innerHTML = `
                <div class="spec-title">${spec.name} (${spec.type})</div>
                <div class="spec-content">${spec.content || '无详细内容'}</div>
            `;
            specsList.appendChild(item);
        });
    }
    
    specsDiv.style.display = 'block';
}

// 添加回车键搜索功能
document.getElementById('searchInput').addEventListener('keypress', function(e) {
    if (e.key === 'Enter') {
        searchEntity();
    }
}); 