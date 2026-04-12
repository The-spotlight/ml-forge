/**
 * 模型对比可视化组件 — ML Forge v2.3
 * 支持性能指标切换和多种图表类型
 */

const CompareView = (() => {
  const METRICS = ['accuracy', 'f1', 'roc-auc'];
  const CHART_TYPES = ['line', 'bar', 'scatter'];

  const DEFAULT_CONFIG = {
    chartType: 'bar',
    metric: 'accuracy',
    colors: {
      primary: '#4a90d9',
      secondary: '#e74c3c',
      tertiary: '#2ecc71',
      quaternary: '#f39c12',
      grid: '#e0e0e0',
      text: '#333333',
      background: '#ffffff'
    },
    dimensions: {
      width: 800,
      height: 400,
      margin: { top: 40, right: 40, bottom: 60, left: 60 }
    }
  };

  const createSVGElement = (tag, attrs = {}) => {
    const el = document.createElementNS('http://www.w3.org/2000/svg', tag);
    Object.entries(attrs).forEach(([key, value]) => {
      el.setAttribute(key, value);
    });
    return el;
  };

  const calculateScales = (data, width, height, margin) => {
    const chartWidth = width - margin.left - margin.right;
    const chartHeight = height - margin.top - margin.bottom;
    
    const values = data.flatMap(d => Object.values(d.metrics));
    const maxValue = Math.max(...values, 1);
    const minValue = Math.min(...values, 0);
    
    return {
      x: (index) => margin.left + (index * chartWidth / data.length) + chartWidth / (data.length * 2),
      y: (value) => margin.top + chartHeight - ((value - minValue) / (maxValue - minValue)) * chartHeight,
      chartWidth,
      chartHeight,
      maxValue,
      minValue
    };
  };

  const renderGrid = (svg, scales, width, height, margin, colors) => {
    const { chartWidth, chartHeight, maxValue, minValue } = scales;
    const gridGroup = createSVGElement('g', { class: 'grid' });
    
    const steps = 5;
    for (let i = 0; i <= steps; i++) {
      const y = margin.top + (chartHeight * i / steps);
      const value = maxValue - (maxValue - minValue) * i / steps;
      
      const line = createSVGElement('line', {
        x1: margin.left,
        y1: y,
        x2: width - margin.right,
        y2: y,
        stroke: colors.grid,
        'stroke-width': '1',
        'stroke-dasharray': '3,3'
      });
      gridGroup.appendChild(line);
      
      const text = createSVGElement('text', {
        x: margin.left - 10,
        y: y + 4,
        'text-anchor': 'end',
        fill: colors.text,
        'font-size': '12'
      });
      text.textContent = value.toFixed(2);
      gridGroup.appendChild(text);
    }
    
    svg.appendChild(gridGroup);
  };

  const renderAxes = (svg, data, width, height, margin, colors) => {
    const axisGroup = createSVGElement('g', { class: 'axes' });
    
    const xAxis = createSVGElement('line', {
      x1: margin.left,
      y1: height - margin.bottom,
      x2: width - margin.right,
      y2: height - margin.bottom,
      stroke: colors.text,
      'stroke-width': '2'
    });
    axisGroup.appendChild(xAxis);
    
    const yAxis = createSVGElement('line', {
      x1: margin.left,
      y1: margin.top,
      x2: margin.left,
      y2: height - margin.bottom,
      stroke: colors.text,
      'stroke-width': '2'
    });
    axisGroup.appendChild(yAxis);
    
    const chartWidth = width - margin.left - margin.right;
    data.forEach((item, index) => {
      const x = margin.left + (index * chartWidth / data.length) + chartWidth / (data.length * 2);
      const text = createSVGElement('text', {
        x: x,
        y: height - margin.bottom + 20,
        'text-anchor': 'middle',
        fill: colors.text,
        'font-size': '12'
      });
      text.textContent = item.modelId;
      axisGroup.appendChild(text);
    });
    
    svg.appendChild(axisGroup);
  };

  const renderLineChart = (svg, data, scales, metric, colors) => {
    const chartGroup = createSVGElement('g', { class: 'chart-line' });
    const points = data.map((item, index) => ({
      x: scales.x(index),
      y: scales.y(item.metrics[metric] || 0),
      value: item.metrics[metric] || 0
    }));
    
    if (points.length > 1) {
      const pathData = points.map((p, i) => `${i === 0 ? 'M' : 'L'} ${p.x} ${p.y}`).join(' ');
      const path = createSVGElement('path', {
        d: pathData,
        fill: 'none',
        stroke: colors.primary,
        'stroke-width': '3'
      });
      chartGroup.appendChild(path);
    }
    
    points.forEach((point, index) => {
      const circle = createSVGElement('circle', {
        cx: point.x,
        cy: point.y,
        r: '6',
        fill: colors.primary,
        stroke: colors.background,
        'stroke-width': '2',
        class: 'data-point',
        'data-model': data[index].modelId,
        'data-value': point.value.toFixed(4),
        'data-metric': metric
      });
      chartGroup.appendChild(circle);
    });
    
    svg.appendChild(chartGroup);
  };

  const renderBarChart = (svg, data, scales, metric, colors, width, margin) => {
    const chartGroup = createSVGElement('g', { class: 'chart-bar' });
    const chartWidth = width - margin.left - margin.right;
    const barWidth = (chartWidth / data.length) * 0.6;
    const colorKeys = ['primary', 'secondary', 'tertiary', 'quaternary'];
    
    data.forEach((item, index) => {
      const value = item.metrics[metric] || 0;
      const x = scales.x(index) - barWidth / 2;
      const y = scales.y(value);
      const height = scales.y(scales.minValue) - y;
      const color = colors[colorKeys[index % colorKeys.length]];
      
      const rect = createSVGElement('rect', {
        x: x,
        y: y,
        width: barWidth,
        height: height,
        fill: color,
        class: 'data-bar',
        'data-model': item.modelId,
        'data-value': value.toFixed(4),
        'data-metric': metric
      });
      chartGroup.appendChild(rect);
      
      const text = createSVGElement('text', {
        x: scales.x(index),
        y: y - 5,
        'text-anchor': 'middle',
        fill: colors.text,
        'font-size': '11'
      });
      text.textContent = value.toFixed(3);
      chartGroup.appendChild(text);
    });
    
    svg.appendChild(chartGroup);
  };

  const renderScatterChart = (svg, data, scales, metric, colors) => {
    const chartGroup = createSVGElement('g', { class: 'chart-scatter' });
    const colorKeys = ['primary', 'secondary', 'tertiary', 'quaternary'];
    
    data.forEach((item, index) => {
      const value = item.metrics[metric] || 0;
      const x = scales.x(index);
      const y = scales.y(value);
      const color = colors[colorKeys[index % colorKeys.length]];
      
      const circle = createSVGElement('circle', {
        cx: x,
        cy: y,
        r: '10',
        fill: color,
        opacity: '0.7',
        stroke: colors.background,
        'stroke-width': '2',
        class: 'data-point',
        'data-model': item.modelId,
        'data-value': value.toFixed(4),
        'data-metric': metric
      });
      chartGroup.appendChild(circle);
      
      const text = createSVGElement('text', {
        x: x,
        y: y + 4,
        'text-anchor': 'middle',
        fill: colors.background,
        'font-size': '10',
        'font-weight': 'bold'
      });
      text.textContent = value.toFixed(2);
      chartGroup.appendChild(text);
    });
    
    svg.appendChild(chartGroup);
  };

  const renderTitle = (svg, title, width, margin, colors) => {
    const text = createSVGElement('text', {
      x: width / 2,
      y: margin.top / 2,
      'text-anchor': 'middle',
      fill: colors.text,
      'font-size': '16',
      'font-weight': 'bold'
    });
    text.textContent = title;
    svg.appendChild(text);
  };

  const createChart = (container, data, options = {}) => {
    const config = { 
      ...DEFAULT_CONFIG, 
      ...options,
      colors: { ...DEFAULT_CONFIG.colors, ...options.colors },
      dimensions: options.dimensions ? { ...DEFAULT_CONFIG.dimensions, ...options.dimensions, margin: { ...DEFAULT_CONFIG.dimensions.margin, ...options.dimensions.margin } } : DEFAULT_CONFIG.dimensions
    };
    const { dimensions: { width, height, margin }, colors, chartType, metric } = config;
    
    container.innerHTML = '';
    
    const svg = createSVGElement('svg', {
      width: width,
      height: height,
      viewBox: `0 0 ${width} ${height}`,
      class: `compare-chart compare-chart--${chartType}`
    });
    
    const scales = calculateScales(data, width, height, margin);
    
    renderGrid(svg, scales, width, height, margin, colors);
    renderAxes(svg, data, width, height, margin, colors);
    
    const title = `模型对比 — ${metric.toUpperCase()}`;
    renderTitle(svg, title, width, margin, colors);
    
    switch (chartType) {
      case 'line':
        renderLineChart(svg, data, scales, metric, colors);
        break;
      case 'bar':
        renderBarChart(svg, data, scales, metric, colors, width, margin);
        break;
      case 'scatter':
        renderScatterChart(svg, data, scales, metric, colors);
        break;
      default:
        renderBarChart(svg, data, scales, metric, colors, width, margin);
    }
    
    container.appendChild(svg);
    return svg;
  };

  const createControls = (container, onChange, currentConfig = {}) => {
    const controlsDiv = document.createElement('div');
    controlsDiv.className = 'compare-controls';
    
    const metricSelect = document.createElement('select');
    metricSelect.className = 'compare-controls__select';
    metricSelect.innerHTML = METRICS.map(m => 
      `<option value="${m}" ${currentConfig.metric === m ? 'selected' : ''}>${m.toUpperCase()}</option>`
    ).join('');
    
    const chartTypeSelect = document.createElement('select');
    chartTypeSelect.className = 'compare-controls__select';
    chartTypeSelect.innerHTML = CHART_TYPES.map(t => 
      `<option value="${t}" ${currentConfig.chartType === t ? 'selected' : ''}>${t === 'line' ? '折线图' : t === 'bar' ? '柱状图' : '散点图'}</option>`
    ).join('');
    
    const metricLabel = document.createElement('label');
    metricLabel.className = 'compare-controls__label';
    metricLabel.textContent = '指标:';
    metricLabel.appendChild(metricSelect);
    
    const chartTypeLabel = document.createElement('label');
    chartTypeLabel.className = 'compare-controls__label';
    chartTypeLabel.textContent = '图表:';
    chartTypeLabel.appendChild(chartTypeSelect);
    
    controlsDiv.appendChild(metricLabel);
    controlsDiv.appendChild(chartTypeLabel);
    
    const handleChange = () => {
      onChange({
        metric: metricSelect.value,
        chartType: chartTypeSelect.value
      });
    };
    
    metricSelect.addEventListener('change', handleChange);
    chartTypeSelect.addEventListener('change', handleChange);
    
    container.appendChild(controlsDiv);
    return controlsDiv;
  };

  const createLegend = (container, data, colors) => {
    const legendDiv = document.createElement('div');
    legendDiv.className = 'compare-legend';
    
    const colorKeys = ['primary', 'secondary', 'tertiary', 'quaternary'];
    
    data.forEach((item, index) => {
      const itemDiv = document.createElement('div');
      itemDiv.className = 'compare-legend__item';
      
      const colorBox = document.createElement('span');
      colorBox.className = 'compare-legend__color';
      colorBox.style.backgroundColor = colors[colorKeys[index % colorKeys.length]];
      
      const label = document.createElement('span');
      label.className = 'compare-legend__label';
      label.textContent = item.modelId;
      
      itemDiv.appendChild(colorBox);
      itemDiv.appendChild(label);
      legendDiv.appendChild(itemDiv);
    });
    
    container.appendChild(legendDiv);
    return legendDiv;
  };

  const init = (containerId, data, options = {}) => {
    const container = document.getElementById(containerId);
    if (!container) {
      throw new Error(`Container with id "${containerId}" not found`);
    }
    
    container.className = 'compare-view';
    
    let currentConfig = {
      metric: options.metric || DEFAULT_CONFIG.metric,
      chartType: options.chartType || DEFAULT_CONFIG.chartType
    };
    
    const chartContainer = document.createElement('div');
    chartContainer.className = 'compare-view__chart';
    
    const controlsContainer = document.createElement('div');
    controlsContainer.className = 'compare-view__controls';
    
    const legendContainer = document.createElement('div');
    legendContainer.className = 'compare-view__legend';
    
    container.appendChild(controlsContainer);
    container.appendChild(chartContainer);
    container.appendChild(legendContainer);
    
    const updateChart = () => {
      createChart(chartContainer, data, { ...options, ...currentConfig });
    };
    
    createControls(controlsContainer, (newConfig) => {
      currentConfig = { ...currentConfig, ...newConfig };
      updateChart();
    }, currentConfig);
    
    createLegend(legendContainer, data, { ...DEFAULT_CONFIG.colors, ...options.colors });
    
    updateChart();
    
    return {
      updateData: (newData) => {
        data = newData;
        updateChart();
      },
      setMetric: (metric) => {
        if (METRICS.includes(metric)) {
          currentConfig.metric = metric;
          updateChart();
        }
      },
      setChartType: (chartType) => {
        if (CHART_TYPES.includes(chartType)) {
          currentConfig.chartType = chartType;
          updateChart();
        }
      },
      getConfig: () => ({ ...currentConfig })
    };
  };

  return {
    init,
    createChart,
    createControls,
    createLegend,
    METRICS,
    CHART_TYPES,
    DEFAULT_CONFIG
  };
})();

if (typeof module !== 'undefined' && module.exports) {
  module.exports = { CompareView };
}
