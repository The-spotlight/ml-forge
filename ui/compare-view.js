/**
 * 模型对比可视化 UI
 * 支持性能指标切换和多种图表类型
 */

const MetricsCompareView = (() => {
    const SUPPORTED_METRICS = ['accuracy', 'f1', 'roc-auc'];
    const CHART_TYPES = ['line', 'bar', 'scatter'];
    
    const COLORS = {
        primary: '#3b82f6',
        secondary: '#10b981',
        tertiary: '#f59e0b',
        quaternary: '#ef4444',
        background: '#ffffff',
        grid: '#e5e7eb',
        text: '#374151'
    };

    let currentMetric = 'accuracy';
    let currentChartType = 'bar';
    let modelsData = [];
    let container = null;
    let canvas = null;
    let ctx = null;

    const init = (containerId) => {
        container = document.getElementById(containerId);
        if (!container) {
            console.error(`Container #${containerId} not found`);
            return false;
        }
        
        _renderUI();
        _setupEventListeners();
        return true;
    };

    const _renderUI = () => {
        container.innerHTML = `
            <div class="compare-view">
                <div class="compare-controls">
                    <div class="control-group">
                        <label for="metric-select">性能指标</label>
                        <select id="metric-select" class="metric-selector">
                            ${SUPPORTED_METRICS.map(m => 
                                `<option value="${m}" ${m === currentMetric ? 'selected' : ''}>
                                    ${m.toUpperCase()}
                                </option>`
                            ).join('')}
                        </select>
                    </div>
                    <div class="control-group">
                        <label for="chart-type-select">图表类型</label>
                        <select id="chart-type-select" class="chart-type-selector">
                            ${CHART_TYPES.map(t => 
                                `<option value="${t}" ${t === currentChartType ? 'selected' : ''}>
                                    ${t === 'line' ? '折线图' : t === 'bar' ? '柱状图' : '散点图'}
                                </option>`
                            ).join('')}
                        </select>
                    </div>
                    <div class="control-group">
                        <label for="model-filter">模型筛选</label>
                        <select id="model-filter" class="model-filter-selector" multiple>
                        </select>
                    </div>
                </div>
                <div class="chart-container">
                    <canvas id="compare-canvas" width="800" height="500"></canvas>
                </div>
                <div class="legend-container" id="legend-container"></div>
            </div>
        `;
        
        canvas = document.getElementById('compare-canvas');
        ctx = canvas.getContext('2d');
    };

    const _setupEventListeners = () => {
        const metricSelect = document.getElementById('metric-select');
        const chartTypeSelect = document.getElementById('chart-type-select');
        
        metricSelect.addEventListener('change', (e) => {
            currentMetric = e.target.value;
            _renderChart();
        });
        
        chartTypeSelect.addEventListener('change', (e) => {
            currentChartType = e.target.value;
            _renderChart();
        });
    };

    const setData = (data) => {
        if (!Array.isArray(data)) {
            console.error('Data must be an array');
            return false;
        }
        
        modelsData = data.map(model => ({
            modelId: model.modelId || `model_${Date.now()}`,
            modelName: model.modelName || 'Unknown Model',
            modelType: model.modelType || 'unknown',
            metrics: _normalizeMetrics(model.metrics || {}),
            params: model.params || {},
            tuningSteps: model.tuningSteps || []
        }));
        
        _updateModelFilter();
        _renderChart();
        _renderLegend();
        return true;
    };

    const _normalizeMetrics = (metrics) => {
        const normalized = {};
        
        if (metrics.accuracy !== undefined) {
            normalized.accuracy = Number(metrics.accuracy);
        }
        if (metrics.f1 !== undefined) {
            normalized.f1 = Number(metrics.f1);
        }
        if (metrics['roc-auc'] !== undefined || metrics.roc_auc !== undefined) {
            normalized['roc-auc'] = Number(metrics['roc-auc'] || metrics.roc_auc);
        }
        
        return normalized;
    };

    const _updateModelFilter = () => {
        const filterSelect = document.getElementById('model-filter');
        if (!filterSelect) return;
        
        filterSelect.innerHTML = modelsData.map(model => 
            `<option value="${model.modelId}" selected>${model.modelName}</option>`
        ).join('');
    };

    const _renderChart = () => {
        if (!ctx || modelsData.length === 0) return;
        
        _clearCanvas();
        
        const filteredModels = _getFilteredModels();
        if (filteredModels.length === 0) return;
        
        const chartData = _prepareChartData(filteredModels);
        
        switch (currentChartType) {
            case 'line':
                _drawLineChart(chartData);
                break;
            case 'bar':
                _drawBarChart(chartData);
                break;
            case 'scatter':
                _drawScatterChart(chartData);
                break;
        }
    };

    const _getFilteredModels = () => {
        const filterSelect = document.getElementById('model-filter');
        if (!filterSelect) return modelsData;
        
        const selectedIds = Array.from(filterSelect.selectedOptions).map(opt => opt.value);
        return modelsData.filter(m => selectedIds.includes(m.modelId));
    };

    const _prepareChartData = (models) => {
        return models.map((model, index) => ({
            label: model.modelName,
            value: model.metrics[currentMetric] || 0,
            color: _getModelColor(index),
            model: model
        }));
    };

    const _getModelColor = (index) => {
        const colorKeys = Object.keys(COLORS).slice(0, 4);
        return COLORS[colorKeys[index % colorKeys.length]];
    };

    const _clearCanvas = () => {
        ctx.fillStyle = COLORS.background;
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        _drawGrid();
    };

    const _drawGrid = () => {
        const padding = { top: 40, right: 40, bottom: 60, left: 80 };
        const chartWidth = canvas.width - padding.left - padding.right;
        const chartHeight = canvas.height - padding.top - padding.bottom;
        
        ctx.strokeStyle = COLORS.grid;
        ctx.lineWidth = 1;
        
        for (let i = 0; i <= 10; i++) {
            const y = padding.top + (chartHeight / 10) * i;
            ctx.beginPath();
            ctx.moveTo(padding.left, y);
            ctx.lineTo(canvas.width - padding.right, y);
            ctx.stroke();
            
            ctx.fillStyle = COLORS.text;
            ctx.font = '12px sans-serif';
            ctx.textAlign = 'right';
            ctx.fillText((1 - i * 0.1).toFixed(1), padding.left - 10, y + 4);
        }
    };

    const _drawBarChart = (data) => {
        const padding = { top: 40, right: 40, bottom: 60, left: 80 };
        const chartWidth = canvas.width - padding.left - padding.right;
        const chartHeight = canvas.height - padding.top - padding.bottom;
        
        const barWidth = Math.min(60, (chartWidth / data.length) * 0.6);
        const gap = (chartWidth - barWidth * data.length) / (data.length + 1);
        
        ctx.fillStyle = COLORS.text;
        ctx.font = 'bold 14px sans-serif';
        ctx.textAlign = 'center';
        ctx.fillText(`${currentMetric.toUpperCase()} 对比`, canvas.width / 2, 25);
        
        data.forEach((item, index) => {
            const x = padding.left + gap + (barWidth + gap) * index;
            const barHeight = item.value * chartHeight;
            const y = padding.top + chartHeight - barHeight;
            
            ctx.fillStyle = item.color;
            ctx.fillRect(x, y, barWidth, barHeight);
            
            ctx.fillStyle = COLORS.text;
            ctx.font = '11px sans-serif';
            ctx.textAlign = 'center';
            ctx.fillText(item.value.toFixed(3), x + barWidth / 2, y - 5);
            
            ctx.save();
            ctx.translate(x + barWidth / 2, padding.top + chartHeight + 15);
            ctx.rotate(-Math.PI / 6);
            ctx.fillText(item.label.substring(0, 15), 0, 0);
            ctx.restore();
        });
    };

    const _drawLineChart = (data) => {
        const padding = { top: 40, right: 40, bottom: 60, left: 80 };
        const chartWidth = canvas.width - padding.left - padding.right;
        const chartHeight = canvas.height - padding.top - padding.bottom;
        
        ctx.fillStyle = COLORS.text;
        ctx.font = 'bold 14px sans-serif';
        ctx.textAlign = 'center';
        ctx.fillText(`${currentMetric.toUpperCase()} 趋势`, canvas.width / 2, 25);
        
        const pointGap = chartWidth / Math.max(data.length - 1, 1);
        
        ctx.beginPath();
        ctx.strokeStyle = COLORS.primary;
        ctx.lineWidth = 2;
        
        data.forEach((item, index) => {
            const x = padding.left + pointGap * index;
            const y = padding.top + chartHeight - (item.value * chartHeight);
            
            if (index === 0) {
                ctx.moveTo(x, y);
            } else {
                ctx.lineTo(x, y);
            }
            
            ctx.fillStyle = item.color;
            ctx.beginPath();
            ctx.arc(x, y, 6, 0, Math.PI * 2);
            ctx.fill();
            
            ctx.fillStyle = COLORS.text;
            ctx.font = '10px sans-serif';
            ctx.textAlign = 'center';
            ctx.fillText(item.value.toFixed(3), x, y - 12);
            
            ctx.fillText(item.label.substring(0, 10), x, padding.top + chartHeight + 20);
        });
        
        ctx.strokeStyle = COLORS.primary;
        ctx.lineWidth = 2;
        ctx.stroke();
    };

    const _drawScatterChart = (data) => {
        const padding = { top: 40, right: 40, bottom: 60, left: 80 };
        const chartWidth = canvas.width - padding.left - padding.right;
        const chartHeight = canvas.height - padding.top - padding.bottom;
        
        ctx.fillStyle = COLORS.text;
        ctx.font = 'bold 14px sans-serif';
        ctx.textAlign = 'center';
        ctx.fillText(`${currentMetric.toUpperCase()} 散点分布`, canvas.width / 2, 25);
        
        const pointGap = chartWidth / (data.length + 1);
        
        data.forEach((item, index) => {
            const x = padding.left + pointGap * (index + 1);
            const y = padding.top + chartHeight - (item.value * chartHeight);
            
            ctx.fillStyle = item.color;
            ctx.globalAlpha = 0.7;
            ctx.beginPath();
            ctx.arc(x, y, 12, 0, Math.PI * 2);
            ctx.fill();
            ctx.globalAlpha = 1;
            
            ctx.fillStyle = COLORS.text;
            ctx.font = '10px sans-serif';
            ctx.textAlign = 'center';
            ctx.fillText(item.value.toFixed(3), x, y - 18);
            
            ctx.fillText(item.label.substring(0, 10), x, padding.top + chartHeight + 20);
        });
    };

    const _renderLegend = () => {
        const legendContainer = document.getElementById('legend-container');
        if (!legendContainer) return;
        
        legendContainer.innerHTML = modelsData.map((model, index) => `
            <div class="legend-item">
                <span class="legend-color" style="background-color: ${_getModelColor(index)}"></span>
                <span class="legend-label">${model.modelName}</span>
                <span class="legend-type">(${model.modelType})</span>
            </div>
        `).join('');
    };

    const getMetric = () => currentMetric;
    
    const getChartType = () => currentChartType;
    
    const getModelsData = () => [...modelsData];

    const exportChart = (format = 'png') => {
        if (!canvas) return null;
        
        if (format === 'png') {
            return canvas.toDataURL('image/png');
        } else if (format === 'jpeg') {
            return canvas.toDataURL('image/jpeg', 0.9);
        }
        return null;
    };

    return {
        init,
        setData,
        getMetric,
        getChartType,
        getModelsData,
        exportChart,
        SUPPORTED_METRICS,
        CHART_TYPES
    };
})();

if (typeof module !== 'undefined' && module.exports) {
    module.exports = MetricsCompareView;
}
