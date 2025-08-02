// 全局变量
let currentSliceIndex = 0;
let totalSlices = 0;
let slices = [];
let groundTruthImages = [];
let metricsChart = null;

// DOM加载完成后执行
document.addEventListener('DOMContentLoaded', function() {
    // 初始化UI元素
    initializeUI();
    
    // 绑定事件监听器
    bindEventListeners();
    
    // 创建占位图表
    createPlaceholderChart();
    
    // 创建上传目录
    createUploadDirectory();
});

// 初始化UI元素
function initializeUI() {
    // 初始化切片信息
    updateSliceInfo();
    
    // 初始化占位图像
    const placeholderPath = "/static/images/placeholder.png";
    document.getElementById('currentSliceImage').src = placeholderPath;
    document.getElementById('groundTruthImage').src = placeholderPath;
    document.getElementById('segmentationResult').src = placeholderPath;
    document.getElementById('comparisonImage').src = placeholderPath;
    
    // 初始化缩略图容器
    document.getElementById('thumbnailsContainer').innerHTML = '<div class="text-center text-muted">请先上传数据</div>';
    
    // 禁用分割按钮和导航按钮
    document.getElementById('runSegmentation').disabled = true;
    document.getElementById('prevSlice').disabled = true;
    document.getElementById('nextSlice').disabled = true;
}

// 绑定事件监听器
function bindEventListeners() {
    // 文件上传表单提交
    document.getElementById('uploadForm').addEventListener('submit', function(e) {
        e.preventDefault();
        uploadFiles();
    });
    
    // 运行分割按钮
    document.getElementById('runSegmentation').addEventListener('click', runSegmentation);
    
    // 上一张/下一张切片按钮
    document.getElementById('prevSlice').addEventListener('click', function() {
        if (currentSliceIndex > 0) {
            currentSliceIndex--;
            updateSliceInfo();
            loadCurrentSlice();
        }
    });
    
    document.getElementById('nextSlice').addEventListener('click', function() {
        if (currentSliceIndex < totalSlices - 1) {
            currentSliceIndex++;
            updateSliceInfo();
            loadCurrentSlice();
        }
    });
    
    // 模型选择单选按钮
    document.querySelectorAll('input[name="modelSelect"]').forEach(radio => {
        radio.addEventListener('change', function() {
            // 可以在这里添加模型切换相关的逻辑
        });
    });
}

// 上传文件
function uploadFiles() {
    const ctFileInput = document.getElementById('ctFile');
    const maskFileInput = document.getElementById('maskFile');
    
    if (!ctFileInput.files[0] || !maskFileInput.files[0]) {
        showToast('错误', '请同时选择CT数据文件和标注文件', 'error');
        return;
    }
    
    // 显示加载状态
    const thumbnailsContainer = document.getElementById('thumbnailsContainer');
    thumbnailsContainer.innerHTML = '<div class="d-flex justify-content-center"><div class="spinner-border text-primary" role="status"><span class="visually-hidden">加载中...</span></div></div>';
    
    // 禁用按钮
    const submitBtn = document.querySelector('#uploadForm button[type="submit"]');
    const originalBtnText = submitBtn.textContent;
    submitBtn.disabled = true;
    submitBtn.innerHTML = '<span class="spinner-border spinner-border-sm" role="status" aria-hidden="true"></span> 上传中...';
    
    const formData = new FormData();
    formData.append('ct_file', ctFileInput.files[0]);
    formData.append('mask_file', maskFileInput.files[0]);
    
    fetch('/upload', {
        method: 'POST',
        body: formData
    })
    .then(response => response.json())
    .then(data => {
        if (data.success) {
            // 保存数据
            slices = data.thumbnails || [];
            groundTruthImages = data.ground_truth || [];
            totalSlices = slices.length;
            currentSliceIndex = 0;
            
            console.log('收到的数据:', data);
            
            // 更新UI
            updateSliceInfo();
            loadThumbnails();
            loadCurrentSlice();
            
            // 启用分割按钮和切片导航按钮
            document.getElementById('runSegmentation').disabled = false;
            document.getElementById('prevSlice').disabled = false;
            document.getElementById('nextSlice').disabled = false;
            
            showToast('上传成功', '文件已成功上传，可以浏览切片并运行分割模型');
        } else {
            showToast('上传失败', data.message || '服务器返回错误', 'error');
            thumbnailsContainer.innerHTML = '<div class="text-center text-muted">请先上传数据</div>';
        }
    })
    .catch(error => {
        console.error('Error:', error);
        showToast('上传错误', '上传过程中发生错误', 'error');
        thumbnailsContainer.innerHTML = '<div class="text-center text-muted">请先上传数据</div>';
    })
    .finally(() => {
        // 恢复按钮状态
        submitBtn.disabled = false;
        submitBtn.textContent = originalBtnText;
    });
}

// 加载缩略图
function loadThumbnails() {
    const thumbnailsContainer = document.getElementById('thumbnailsContainer');
    thumbnailsContainer.innerHTML = '';
    
    if (slices.length === 0) {
        thumbnailsContainer.innerHTML = '<div class="text-center text-muted">无可用切片</div>';
        return;
    }
    
    slices.forEach((slice, index) => {
        const thumbnail = document.createElement('div');
        thumbnail.className = 'thumbnail mb-2';
        if (index === currentSliceIndex) {
            thumbnail.classList.add('active');
        }
        
        const img = document.createElement('img');
        img.src = '/static/' + slice.path; // 添加/static/前缀
        img.className = 'img-fluid';
        img.alt = `切片 ${slice.index + 1}`;  // 使用slice.index
        
        const sliceNumber = document.createElement('span');
        sliceNumber.className = 'slice-number';
        sliceNumber.textContent = `#${index + 1}`;
        
        thumbnail.appendChild(img);
        thumbnail.appendChild(sliceNumber);
        thumbnail.addEventListener('click', function() {
            currentSliceIndex = index;
            updateSliceInfo();
            loadCurrentSlice();
        });
        
        thumbnailsContainer.appendChild(thumbnail);
    });
}

// 加载当前切片
function loadCurrentSlice() {
    if (slices.length > 0 && currentSliceIndex >= 0 && currentSliceIndex < slices.length) {
        // 加载原始CT切片
        document.getElementById('currentSliceImage').src = '/static/' + slices[currentSliceIndex].path;
        
        // 加载对应的真实分割结果
        if (groundTruthImages.length > 0 && currentSliceIndex < groundTruthImages.length) {
            document.getElementById('groundTruthImage').src = '/static/' + groundTruthImages[currentSliceIndex].path;
        } else {
            document.getElementById('groundTruthImage').src = "/static/images/placeholder.png";
        }
        
        // 重置分割结果和对比图
        document.getElementById('segmentationResult').src = "/static/images/placeholder.png";
        document.getElementById('comparisonImage').src = "/static/images/placeholder.png";
        
        // 更新缩略图选中状态
        document.querySelectorAll('.thumbnail').forEach((thumb, index) => {
            if (index === currentSliceIndex) {
                thumb.classList.add('active');
            } else {
                thumb.classList.remove('active');
            }
        });
    }
}

// 更新切片信息
function updateSliceInfo() {
    document.getElementById('sliceInfo').textContent = totalSlices > 0 ? `${currentSliceIndex + 1}/${totalSlices}` : '0/0';
}

// 运行分割
function runSegmentation() {
    if (slices.length === 0 || currentSliceIndex < 0 || currentSliceIndex >= slices.length) {
        showToast('无法分割', '请先上传数据文件并选择切片', 'error');
        return;
    }
    
    // 获取选中的模型和分割模式
    const modelType = document.querySelector('input[name="modelSelect"]:checked').value;
    const segmentMode = document.querySelector('input[name="segmentMode"]:checked').value;
    
    // 显示加载状态
    const runBtn = document.getElementById('runSegmentation');
    const originalBtnText = runBtn.textContent;
    runBtn.disabled = true;
    runBtn.innerHTML = '<span class="spinner-border spinner-border-sm" role="status" aria-hidden="true"></span> 分割中...';
    
    // 发送分割请求
    fetch('/segment', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json',
        },
        body: JSON.stringify({
            slice: slices[currentSliceIndex].index,  // 发送实际的切片索引，而不是数组索引
            model: modelType,
            mode: segmentMode  // 添加分割模式参数
        })
    })
    .then(response => response.json())
    .then(data => {
        if (data.success) {
            // 更新分割结果图像
            document.getElementById('segmentationResult').src = '/static/' + data.result_image;
            
            // 更新对比图像
            if (data.comparison_image) {
                document.getElementById('comparisonImage').src = '/static/' + data.comparison_image;
            }
            
            console.log('分割结果数据:', data);
            
            // 更新指标
            updateMetrics(data.metrics);
            
            showToast('分割完成', '模型分割已完成，可查看结果和评估指标');
        } else {
            showToast('分割失败', data.message || '服务器返回错误', 'error');
        }
    })
    .catch(error => {
        console.error('Error:', error);
        showToast('分割错误', '分割过程中发生错误', 'error');
    })
    .finally(() => {
        // 恢复按钮状态
        runBtn.disabled = false;
        runBtn.textContent = originalBtnText;
    });
}

// 更新分割指标
function updateMetrics(metrics) {
    // 更新表格数据
    document.getElementById('diceValue').textContent = metrics.dice.toFixed(4);
    document.getElementById('iouValue').textContent = metrics.iou.toFixed(4);
    document.getElementById('precisionValue').textContent = metrics.precision.toFixed(4);
    document.getElementById('recallValue').textContent = metrics.recall.toFixed(4);
    
    // 更新图表
    updateMetricsChart(metrics);
}

// 创建占位图表
function createPlaceholderChart() {
    const ctx = document.getElementById('metricsChart').getContext('2d');
    metricsChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: ['Dice系数', 'IoU', '精确度', '召回率'],
            datasets: [{
                label: '分割评估指标',
                data: [0, 0, 0, 0],
                backgroundColor: [
                    'rgba(54, 162, 235, 0.7)',
                    'rgba(255, 99, 132, 0.7)',
                    'rgba(75, 192, 192, 0.7)',
                    'rgba(255, 206, 86, 0.7)'
                ],
                borderColor: [
                    'rgba(54, 162, 235, 1)',
                    'rgba(255, 99, 132, 1)',
                    'rgba(75, 192, 192, 1)',
                    'rgba(255, 206, 86, 1)'
                ],
                borderWidth: 1
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                y: {
                    beginAtZero: true,
                    max: 1,
                    title: {
                        display: true,
                        text: '指标值'
                    }
                }
            },
            plugins: {
                title: {
                    display: true,
                    text: '分割模型评估指标'
                },
                legend: {
                    position: 'bottom'
                }
            }
        }
    });
}

// 更新指标图表
function updateMetricsChart(metrics) {
    if (metricsChart) {
        metricsChart.data.datasets[0].data = [
            metrics.dice,
            metrics.iou,
            metrics.precision,
            metrics.recall
        ];
        metricsChart.update();
    }
}

// 显示提示消息
function showToast(title, message, type = 'success') {
    // 创建toast元素
    const toastContainer = document.createElement('div');
    toastContainer.style.position = 'fixed';
    toastContainer.style.top = '20px';
    toastContainer.style.right = '20px';
    toastContainer.style.zIndex = '9999';
    
    const toast = document.createElement('div');
    toast.className = `toast show`;
    toast.setAttribute('role', 'alert');
    toast.setAttribute('aria-live', 'assertive');
    toast.setAttribute('aria-atomic', 'true');
    
    // 设置toast样式
    toast.style.minWidth = '300px';
    
    // 根据类型设置header背景色
    let headerClass = 'bg-success';
    if (type === 'error') {
        headerClass = 'bg-danger';
    } else if (type === 'warning') {
        headerClass = 'bg-warning';
    } else if (type === 'info') {
        headerClass = 'bg-info';
    }
    
    toast.innerHTML = `
        <div class="toast-header ${headerClass} text-white">
            <strong class="me-auto">${title}</strong>
            <button type="button" class="btn-close btn-close-white" data-bs-dismiss="toast" aria-label="Close"></button>
        </div>
        <div class="toast-body">
            ${message}
        </div>
    `;
    
    toastContainer.appendChild(toast);
    document.body.appendChild(toastContainer);
    
    // 添加关闭按钮功能
    const closeBtn = toast.querySelector('.btn-close');
    closeBtn.addEventListener('click', function() {
        document.body.removeChild(toastContainer);
    });
    
    // 3秒后自动关闭
    setTimeout(() => {
        if (document.body.contains(toastContainer)) {
            document.body.removeChild(toastContainer);
        }
    }, 3000);
}

// 初始化时创建上传目录
function createUploadDirectory() {
    fetch('/create_directories', {
        method: 'POST'
    })
    .then(response => response.json())
    .then(data => {
        if (data.success) {
            console.log('上传目录创建成功');
        } else {
            console.error('创建目录失败:', data.message);
        }
    })
    .catch(error => console.error('创建目录错误:', error));
}
