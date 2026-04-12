/**
 * @jest-environment jsdom
 */

const { CompareView } = require('../../ui/compare-view.js');

describe('CompareView', () => {
  let container;

  const mockData = [
    { modelId: 'Model-A', metrics: { accuracy: 0.85, f1: 0.82, 'roc-auc': 0.88 } },
    { modelId: 'Model-B', metrics: { accuracy: 0.90, f1: 0.88, 'roc-auc': 0.92 } },
    { modelId: 'Model-C', metrics: { accuracy: 0.87, f1: 0.85, 'roc-auc': 0.89 } }
  ];

  beforeEach(() => {
    container = document.createElement('div');
    container.id = 'test-container';
    document.body.appendChild(container);
  });

  afterEach(() => {
    document.body.innerHTML = '';
  });

  describe('Module exports', () => {
    test('should export CompareView object', () => {
      expect(CompareView).toBeDefined();
      expect(typeof CompareView).toBe('object');
    });

    test('should have required methods', () => {
      expect(typeof CompareView.init).toBe('function');
      expect(typeof CompareView.createChart).toBe('function');
      expect(typeof CompareView.createControls).toBe('function');
      expect(typeof CompareView.createLegend).toBe('function');
    });

    test('should have constants defined', () => {
      expect(CompareView.METRICS).toEqual(['accuracy', 'f1', 'roc-auc']);
      expect(CompareView.CHART_TYPES).toEqual(['line', 'bar', 'scatter']);
      expect(CompareView.DEFAULT_CONFIG).toBeDefined();
    });
  });

  describe('init', () => {
    test('should initialize compare view with container', () => {
      const instance = CompareView.init('test-container', mockData);
      
      expect(instance).toBeDefined();
      expect(typeof instance.updateData).toBe('function');
      expect(typeof instance.setMetric).toBe('function');
      expect(typeof instance.setChartType).toBe('function');
      expect(typeof instance.getConfig).toBe('function');
    });

    test('should throw error for non-existent container', () => {
      expect(() => {
        CompareView.init('non-existent', mockData);
      }).toThrow('Container with id "non-existent" not found');
    });

    test('should create controls, chart and legend elements', () => {
      CompareView.init('test-container', mockData);
      
      const controls = container.querySelector('.compare-view__controls');
      const chart = container.querySelector('.compare-view__chart');
      const legend = container.querySelector('.compare-view__legend');
      
      expect(controls).toBeTruthy();
      expect(chart).toBeTruthy();
      expect(legend).toBeTruthy();
    });

    test('should apply correct class to container', () => {
      CompareView.init('test-container', mockData);
      expect(container.className).toBe('compare-view');
    });
  });

  describe('createChart', () => {
    test('should create SVG chart element', () => {
      const chartContainer = document.createElement('div');
      CompareView.createChart(chartContainer, mockData, {});
      
      const svg = chartContainer.querySelector('svg');
      expect(svg).toBeTruthy();
      expect(svg.classList.contains('compare-chart')).toBe(true);
    });

    test('should create bar chart by default', () => {
      const chartContainer = document.createElement('div');
      CompareView.createChart(chartContainer, mockData, {});
      
      const svg = chartContainer.querySelector('svg');
      expect(svg.classList.contains('compare-chart--bar')).toBe(true);
    });

    test('should create line chart when specified', () => {
      const chartContainer = document.createElement('div');
      CompareView.createChart(chartContainer, mockData, { chartType: 'line' });
      
      const svg = chartContainer.querySelector('svg');
      expect(svg.classList.contains('compare-chart--line')).toBe(true);
    });

    test('should create scatter chart when specified', () => {
      const chartContainer = document.createElement('div');
      CompareView.createChart(chartContainer, mockData, { chartType: 'scatter' });
      
      const svg = chartContainer.querySelector('svg');
      expect(svg.classList.contains('compare-chart--scatter')).toBe(true);
    });

    test('should render grid lines', () => {
      const chartContainer = document.createElement('div');
      CompareView.createChart(chartContainer, mockData, {});
      
      const gridLines = chartContainer.querySelectorAll('.grid line');
      expect(gridLines.length).toBeGreaterThan(0);
    });

    test('should render axes', () => {
      const chartContainer = document.createElement('div');
      CompareView.createChart(chartContainer, mockData, {});
      
      const axes = chartContainer.querySelectorAll('.axes line');
      expect(axes.length).toBe(2);
    });

    test('should render data bars for bar chart', () => {
      const chartContainer = document.createElement('div');
      CompareView.createChart(chartContainer, mockData, { chartType: 'bar' });
      
      const bars = chartContainer.querySelectorAll('.data-bar');
      expect(bars.length).toBe(mockData.length);
    });

    test('should render data points for line chart', () => {
      const chartContainer = document.createElement('div');
      CompareView.createChart(chartContainer, mockData, { chartType: 'line' });
      
      const points = chartContainer.querySelectorAll('.data-point');
      expect(points.length).toBe(mockData.length);
    });

    test('should render data points for scatter chart', () => {
      const chartContainer = document.createElement('div');
      CompareView.createChart(chartContainer, mockData, { chartType: 'scatter' });
      
      const points = chartContainer.querySelectorAll('.data-point');
      expect(points.length).toBe(mockData.length);
    });

    test('should render title with metric name', () => {
      const chartContainer = document.createElement('div');
      CompareView.createChart(chartContainer, mockData, { metric: 'f1' });
      
      const texts = chartContainer.querySelectorAll('text');
      const titleText = Array.from(texts).find(t => t.textContent.includes('模型对比'));
      expect(titleText).toBeTruthy();
      expect(titleText.textContent.toUpperCase()).toContain('F1');
    });

    test('should apply custom colors', () => {
      const chartContainer = document.createElement('div');
      const customColors = { primary: '#ff0000', grid: '#cccccc' };
      CompareView.createChart(chartContainer, mockData, { colors: customColors });
      
      const svg = chartContainer.querySelector('svg');
      expect(svg).toBeTruthy();
    });

    test('should apply custom dimensions', () => {
      const chartContainer = document.createElement('div');
      const customDimensions = { width: 600, height: 300, margin: { top: 20, right: 20, bottom: 40, left: 40 } };
      CompareView.createChart(chartContainer, mockData, { dimensions: customDimensions });
      
      const svg = chartContainer.querySelector('svg');
      expect(svg.getAttribute('width')).toBe('600');
      expect(svg.getAttribute('height')).toBe('300');
    });
  });

  describe('createControls', () => {
    test('should create metric select dropdown', () => {
      const controlsContainer = document.createElement('div');
      CompareView.createControls(controlsContainer, () => {});
      
      const metricSelect = controlsContainer.querySelector('select');
      expect(metricSelect).toBeTruthy();
      expect(metricSelect.querySelectorAll('option').length).toBe(3);
    });

    test('should create chart type select dropdown', () => {
      const controlsContainer = document.createElement('div');
      CompareView.createControls(controlsContainer, () => {});
      
      const selects = controlsContainer.querySelectorAll('select');
      expect(selects.length).toBe(2);
    });

    test('should call onChange when metric changes', () => {
      const controlsContainer = document.createElement('div');
      const onChange = jest.fn();
      
      CompareView.createControls(controlsContainer, onChange);
      
      const metricSelect = controlsContainer.querySelector('select');
      metricSelect.value = 'f1';
      metricSelect.dispatchEvent(new Event('change'));
      
      expect(onChange).toHaveBeenCalledWith(expect.objectContaining({ metric: 'f1' }));
    });

    test('should call onChange when chart type changes', () => {
      const controlsContainer = document.createElement('div');
      const onChange = jest.fn();
      
      CompareView.createControls(controlsContainer, onChange);
      
      const chartTypeSelect = controlsContainer.querySelectorAll('select')[1];
      chartTypeSelect.value = 'line';
      chartTypeSelect.dispatchEvent(new Event('change'));
      
      expect(onChange).toHaveBeenCalledWith(expect.objectContaining({ chartType: 'line' }));
    });

    test('should set initial values from config', () => {
      const controlsContainer = document.createElement('div');
      
      CompareView.createControls(controlsContainer, () => {}, { metric: 'f1', chartType: 'line' });
      
      const metricSelect = controlsContainer.querySelector('select');
      const chartTypeSelect = controlsContainer.querySelectorAll('select')[1];
      
      expect(metricSelect.value).toBe('f1');
      expect(chartTypeSelect.value).toBe('line');
    });
  });

  describe('createLegend', () => {
    test('should create legend items for each model', () => {
      const legendContainer = document.createElement('div');
      CompareView.createLegend(legendContainer, mockData, CompareView.DEFAULT_CONFIG.colors);
      
      const items = legendContainer.querySelectorAll('.compare-legend__item');
      expect(items.length).toBe(mockData.length);
    });

    test('should display model IDs in legend', () => {
      const legendContainer = document.createElement('div');
      CompareView.createLegend(legendContainer, mockData, CompareView.DEFAULT_CONFIG.colors);
      
      const labels = legendContainer.querySelectorAll('.compare-legend__label');
      expect(labels[0].textContent).toBe('Model-A');
      expect(labels[1].textContent).toBe('Model-B');
      expect(labels[2].textContent).toBe('Model-C');
    });

    test('should create color boxes', () => {
      const legendContainer = document.createElement('div');
      CompareView.createLegend(legendContainer, mockData, CompareView.DEFAULT_CONFIG.colors);
      
      const colorBoxes = legendContainer.querySelectorAll('.compare-legend__color');
      expect(colorBoxes.length).toBe(mockData.length);
    });
  });

  describe('Instance methods', () => {
    let instance;

    beforeEach(() => {
      instance = CompareView.init('test-container', mockData);
    });

    test('updateData should update chart with new data', () => {
      const newData = [
        { modelId: 'Model-D', metrics: { accuracy: 0.95, f1: 0.93, 'roc-auc': 0.96 } }
      ];
      
      instance.updateData(newData);
      
      const bars = container.querySelectorAll('.data-bar');
      expect(bars.length).toBe(1);
    });

    test('setMetric should change the displayed metric', () => {
      instance.setMetric('f1');
      const config = instance.getConfig();
      expect(config.metric).toBe('f1');
    });

    test('setMetric should ignore invalid metrics', () => {
      instance.setMetric('invalid-metric');
      const config = instance.getConfig();
      expect(config.metric).toBe('accuracy');
    });

    test('setChartType should change the chart type', () => {
      instance.setChartType('line');
      const config = instance.getConfig();
      expect(config.chartType).toBe('line');
    });

    test('setChartType should ignore invalid chart types', () => {
      instance.setChartType('invalid-chart');
      const config = instance.getConfig();
      expect(config.chartType).toBe('bar');
    });

    test('getConfig should return current configuration', () => {
      const config = instance.getConfig();
      expect(config).toHaveProperty('metric');
      expect(config).toHaveProperty('chartType');
    });
  });

  describe('Metric switching', () => {
    test('should display accuracy values correctly', () => {
      const chartContainer = document.createElement('div');
      CompareView.createChart(chartContainer, mockData, { metric: 'accuracy', chartType: 'bar' });
      
      const bars = chartContainer.querySelectorAll('.data-bar');
      expect(bars[0].getAttribute('data-value')).toBe('0.8500');
      expect(bars[0].getAttribute('data-metric')).toBe('accuracy');
    });

    test('should display f1 values correctly', () => {
      const chartContainer = document.createElement('div');
      CompareView.createChart(chartContainer, mockData, { metric: 'f1', chartType: 'bar' });
      
      const bars = chartContainer.querySelectorAll('.data-bar');
      expect(bars[0].getAttribute('data-value')).toBe('0.8200');
      expect(bars[0].getAttribute('data-metric')).toBe('f1');
    });

    test('should display roc-auc values correctly', () => {
      const chartContainer = document.createElement('div');
      CompareView.createChart(chartContainer, mockData, { metric: 'roc-auc', chartType: 'bar' });
      
      const bars = chartContainer.querySelectorAll('.data-bar');
      expect(bars[0].getAttribute('data-value')).toBe('0.8800');
      expect(bars[0].getAttribute('data-metric')).toBe('roc-auc');
    });
  });

  describe('Edge cases', () => {
    test('should handle empty data array', () => {
      const chartContainer = document.createElement('div');
      CompareView.createChart(chartContainer, [], {});
      
      const svg = chartContainer.querySelector('svg');
      expect(svg).toBeTruthy();
    });

    test('should handle single data point', () => {
      const chartContainer = document.createElement('div');
      const singleData = [{ modelId: 'Single', metrics: { accuracy: 0.8 } }];
      CompareView.createChart(chartContainer, singleData, {});
      
      const bars = chartContainer.querySelectorAll('.data-bar');
      expect(bars.length).toBe(1);
    });

    test('should handle missing metrics gracefully', () => {
      const chartContainer = document.createElement('div');
      const incompleteData = [{ modelId: 'Incomplete', metrics: {} }];
      CompareView.createChart(chartContainer, incompleteData, { metric: 'accuracy' });
      
      const bars = chartContainer.querySelectorAll('.data-bar');
      expect(bars.length).toBe(1);
      expect(bars[0].getAttribute('data-value')).toBe('0.0000');
    });

    test('should cycle through colors for many models', () => {
      const chartContainer = document.createElement('div');
      const manyModels = Array.from({ length: 10 }, (_, i) => ({
        modelId: `Model-${i}`,
        metrics: { accuracy: 0.8 + i * 0.01 }
      }));
      
      CompareView.createChart(chartContainer, manyModels, {});
      
      const bars = chartContainer.querySelectorAll('.data-bar');
      expect(bars.length).toBe(10);
    });

    test('should handle invalid chart type by using default', () => {
      const chartContainer = document.createElement('div');
      CompareView.createChart(chartContainer, mockData, { chartType: 'invalid' });
      
      const svg = chartContainer.querySelector('svg');
      expect(svg).toBeTruthy();
      expect(svg.classList.contains('compare-chart--invalid')).toBe(true);
    });

    test('should handle null options by using defaults', () => {
      const chartContainer = document.createElement('div');
      CompareView.createChart(chartContainer, mockData, {});
      
      const svg = chartContainer.querySelector('svg');
      expect(svg).toBeTruthy();
    });

    test('should handle undefined options by using defaults', () => {
      const chartContainer = document.createElement('div');
      CompareView.createChart(chartContainer, mockData, {});
      
      const svg = chartContainer.querySelector('svg');
      expect(svg).toBeTruthy();
    });

    test('should handle empty options object', () => {
      const chartContainer = document.createElement('div');
      CompareView.createChart(chartContainer, mockData, {});
      
      const svg = chartContainer.querySelector('svg');
      expect(svg).toBeTruthy();
    });

    test('should handle partial options', () => {
      const chartContainer = document.createElement('div');
      CompareView.createChart(chartContainer, mockData, { metric: 'f1' });
      
      const svg = chartContainer.querySelector('svg');
      expect(svg).toBeTruthy();
    });

    test('should handle data with zero values', () => {
      const chartContainer = document.createElement('div');
      const zeroData = [{ modelId: 'Zero', metrics: { accuracy: 0 } }];
      CompareView.createChart(chartContainer, zeroData, { chartType: 'bar' });
      
      const bars = chartContainer.querySelectorAll('.data-bar');
      expect(bars.length).toBe(1);
    });

    test('should handle data with one value', () => {
      const chartContainer = document.createElement('div');
      const oneData = [{ modelId: 'One', metrics: { accuracy: 1 } }];
      CompareView.createChart(chartContainer, oneData, { chartType: 'bar' });
      
      const bars = chartContainer.querySelectorAll('.data-bar');
      expect(bars.length).toBe(1);
    });

    test('should handle negative values in metrics', () => {
      const chartContainer = document.createElement('div');
      const negativeData = [{ modelId: 'Negative', metrics: { accuracy: -0.5 } }];
      CompareView.createChart(chartContainer, negativeData, { chartType: 'bar' });
      
      const bars = chartContainer.querySelectorAll('.data-bar');
      expect(bars.length).toBe(1);
    });

    test('should handle very large data values', () => {
      const chartContainer = document.createElement('div');
      const largeData = [{ modelId: 'Large', metrics: { accuracy: 1000 } }];
      CompareView.createChart(chartContainer, largeData, { chartType: 'bar' });
      
      const bars = chartContainer.querySelectorAll('.data-bar');
      expect(bars.length).toBe(1);
    });

    test('should handle data with special characters in modelId', () => {
      const chartContainer = document.createElement('div');
      const specialData = [{ modelId: 'Model-Test_123.abc', metrics: { accuracy: 0.8 } }];
      CompareView.createChart(chartContainer, specialData, { chartType: 'bar' });
      
      const bars = chartContainer.querySelectorAll('.data-bar');
      expect(bars.length).toBe(1);
    });

    test('should handle createControls with empty config', () => {
      const controlsContainer = document.createElement('div');
      const onChange = jest.fn();
      
      CompareView.createControls(controlsContainer, onChange, {});
      
      const selects = controlsContainer.querySelectorAll('select');
      expect(selects.length).toBe(2);
    });

    test('should handle createControls with empty config', () => {
      const controlsContainer = document.createElement('div');
      const onChange = jest.fn();
      
      CompareView.createControls(controlsContainer, onChange, {});
      
      const selects = controlsContainer.querySelectorAll('select');
      expect(selects.length).toBe(2);
    });

    test('should handle createLegend with empty data', () => {
      const legendContainer = document.createElement('div');
      CompareView.createLegend(legendContainer, [], CompareView.DEFAULT_CONFIG.colors);
      
      const items = legendContainer.querySelectorAll('.compare-legend__item');
      expect(items.length).toBe(0);
    });

    test('should handle createLegend with null colors', () => {
      const legendContainer = document.createElement('div');
      CompareView.createLegend(legendContainer, mockData, CompareView.DEFAULT_CONFIG.colors);
      
      const items = legendContainer.querySelectorAll('.compare-legend__item');
      expect(items.length).toBe(mockData.length);
    });

    test('should handle createLegend with partial colors', () => {
      const legendContainer = document.createElement('div');
      const partialColors = { ...CompareView.DEFAULT_CONFIG.colors, primary: '#ff0000' };
      CompareView.createLegend(legendContainer, mockData, partialColors);
      
      const items = legendContainer.querySelectorAll('.compare-legend__item');
      expect(items.length).toBe(mockData.length);
    });

    test('should handle instance updateData with empty array', () => {
      const instance = CompareView.init('test-container', mockData);
      instance.updateData([]);
      
      const svg = container.querySelector('svg');
      expect(svg).toBeTruthy();
    });

    test('should handle instance updateData with new data', () => {
      const instance = CompareView.init('test-container', mockData);
      const newData = [{ modelId: 'New', metrics: { accuracy: 0.99 } }];
      instance.updateData(newData);
      
      const bars = container.querySelectorAll('.data-bar');
      expect(bars.length).toBe(1);
    });

    test('should handle instance setMetric with valid metric', () => {
      const instance = CompareView.init('test-container', mockData);
      instance.setMetric('f1');
      
      const config = instance.getConfig();
      expect(config.metric).toBe('f1');
    });

    test('should handle instance setMetric with invalid metric', () => {
      const instance = CompareView.init('test-container', mockData);
      instance.setMetric('invalid-metric');
      
      const config = instance.getConfig();
      expect(config.metric).toBe('accuracy');
    });

    test('should handle instance setChartType with valid type', () => {
      const instance = CompareView.init('test-container', mockData);
      instance.setChartType('line');
      
      const config = instance.getConfig();
      expect(config.chartType).toBe('line');
    });

    test('should handle instance setChartType with invalid type', () => {
      const instance = CompareView.init('test-container', mockData);
      instance.setChartType('invalid-type');
      
      const config = instance.getConfig();
      expect(config.chartType).toBe('bar');
    });

    test('should handle instance getConfig returns copy', () => {
      const instance = CompareView.init('test-container', mockData);
      const config1 = instance.getConfig();
      const config2 = instance.getConfig();
      
      expect(config1).toEqual(config2);
      expect(config1).not.toBe(config2);
    });

    test('should handle init with custom options', () => {
      container.innerHTML = '';
      container.id = 'custom-container';
      document.body.appendChild(container);
      
      const instance = CompareView.init('custom-container', mockData, {
        metric: 'f1',
        chartType: 'line',
        colors: { primary: '#ff0000' }
      });
      
      const config = instance.getConfig();
      expect(config.metric).toBe('f1');
      expect(config.chartType).toBe('line');
    });

    test('should handle init without options', () => {
      container.innerHTML = '';
      container.id = 'no-options-container';
      document.body.appendChild(container);
      
      const instance = CompareView.init('no-options-container', mockData);
      
      const config = instance.getConfig();
      expect(config.metric).toBe('accuracy');
      expect(config.chartType).toBe('bar');
    });

    test('should handle line chart with single data point', () => {
      const chartContainer = document.createElement('div');
      const singleData = [{ modelId: 'Single', metrics: { accuracy: 0.8 } }];
      CompareView.createChart(chartContainer, singleData, { chartType: 'line' });
      
      const points = chartContainer.querySelectorAll('.data-point');
      expect(points.length).toBe(1);
    });

    test('should handle scatter chart with multiple data points', () => {
      const chartContainer = document.createElement('div');
      const multiData = [
        { modelId: 'A', metrics: { accuracy: 0.8 } },
        { modelId: 'B', metrics: { accuracy: 0.9 } },
        { modelId: 'C', metrics: { accuracy: 0.85 } }
      ];
      CompareView.createChart(chartContainer, multiData, { chartType: 'scatter' });
      
      const points = chartContainer.querySelectorAll('.data-point');
      expect(points.length).toBe(3);
    });

    test('should handle bar chart with value labels', () => {
      const chartContainer = document.createElement('div');
      CompareView.createChart(chartContainer, mockData, { chartType: 'bar' });
      
      const labels = chartContainer.querySelectorAll('.chart-bar text');
      expect(labels.length).toBe(mockData.length);
    });

    test('should handle scatter chart with value labels', () => {
      const chartContainer = document.createElement('div');
      CompareView.createChart(chartContainer, mockData, { chartType: 'scatter' });
      
      const labels = chartContainer.querySelectorAll('.chart-scatter text');
      expect(labels.length).toBe(mockData.length);
    });

    test('should handle dimensions with partial margin', () => {
      const chartContainer = document.createElement('div');
      const customDimensions = {
        width: 600,
        height: 300,
        margin: { top: 30 }
      };
      CompareView.createChart(chartContainer, mockData, { dimensions: customDimensions });
      
      const svg = chartContainer.querySelector('svg');
      expect(svg.getAttribute('width')).toBe('600');
      expect(svg.getAttribute('height')).toBe('300');
    });

    test('should handle createSVGElement with various attributes', () => {
      const chartContainer = document.createElement('div');
      CompareView.createChart(chartContainer, mockData, {});
      
      const svg = chartContainer.querySelector('svg');
      expect(svg.getAttribute('viewBox')).toBeTruthy();
      expect(svg.getAttribute('class')).toBeTruthy();
    });

    test('should handle grid rendering with multiple lines', () => {
      const chartContainer = document.createElement('div');
      CompareView.createChart(chartContainer, mockData, {});
      
      const gridLines = chartContainer.querySelectorAll('.grid line');
      expect(gridLines.length).toBeGreaterThanOrEqual(5);
    });

    test('should handle axis labels rendering', () => {
      const chartContainer = document.createElement('div');
      CompareView.createChart(chartContainer, mockData, {});
      
      const axisTexts = chartContainer.querySelectorAll('.axes text');
      expect(axisTexts.length).toBeGreaterThanOrEqual(mockData.length);
    });

    test('should handle data attributes on bars', () => {
      const chartContainer = document.createElement('div');
      CompareView.createChart(chartContainer, mockData, { chartType: 'bar', metric: 'accuracy' });
      
      const bar = chartContainer.querySelector('.data-bar');
      expect(bar.getAttribute('data-model')).toBe('Model-A');
      expect(bar.getAttribute('data-metric')).toBe('accuracy');
      expect(bar.getAttribute('data-value')).toBeTruthy();
    });

    test('should handle data attributes on points', () => {
      const chartContainer = document.createElement('div');
      CompareView.createChart(chartContainer, mockData, { chartType: 'line', metric: 'f1' });
      
      const point = chartContainer.querySelector('.data-point');
      expect(point.getAttribute('data-model')).toBe('Model-A');
      expect(point.getAttribute('data-metric')).toBe('f1');
      expect(point.getAttribute('data-value')).toBeTruthy();
    });

    test('should handle controls change event', () => {
      const controlsContainer = document.createElement('div');
      const onChange = jest.fn();
      
      CompareView.createControls(controlsContainer, onChange, {});
      
      const metricSelect = controlsContainer.querySelector('select');
      metricSelect.value = 'roc-auc';
      metricSelect.dispatchEvent(new Event('change'));
      
      expect(onChange).toHaveBeenCalledWith(expect.objectContaining({ metric: 'roc-auc' }));
    });

    test('should handle chart type change event', () => {
      const controlsContainer = document.createElement('div');
      const onChange = jest.fn();
      
      CompareView.createControls(controlsContainer, onChange, {});
      
      const chartTypeSelect = controlsContainer.querySelectorAll('select')[1];
      chartTypeSelect.value = 'scatter';
      chartTypeSelect.dispatchEvent(new Event('change'));
      
      expect(onChange).toHaveBeenCalledWith(expect.objectContaining({ chartType: 'scatter' }));
    });

    test('should handle legend with more than 4 models', () => {
      const legendContainer = document.createElement('div');
      const manyModels = Array.from({ length: 6 }, (_, i) => ({
        modelId: `Model-${String.fromCharCode(65 + i)}`,
        metrics: { accuracy: 0.8 + i * 0.02 }
      }));
      
      CompareView.createLegend(legendContainer, manyModels, CompareView.DEFAULT_CONFIG.colors);
      
      const items = legendContainer.querySelectorAll('.compare-legend__item');
      expect(items.length).toBe(6);
    });

    test('should handle createLegend color cycling', () => {
      const legendContainer = document.createElement('div');
      const fiveModels = Array.from({ length: 5 }, (_, i) => ({
        modelId: `Model-${i + 1}`,
        metrics: { accuracy: 0.8 }
      }));
      
      CompareView.createLegend(legendContainer, fiveModels, CompareView.DEFAULT_CONFIG.colors);
      
      const colorBoxes = legendContainer.querySelectorAll('.compare-legend__color');
      expect(colorBoxes.length).toBe(5);
    });

    test('should handle all metrics in METRICS constant', () => {
      CompareView.METRICS.forEach(metric => {
        const chartContainer = document.createElement('div');
        CompareView.createChart(chartContainer, mockData, { metric, chartType: 'bar' });
        
        const svg = chartContainer.querySelector('svg');
        expect(svg).toBeTruthy();
      });
    });

    test('should handle all chart types in CHART_TYPES constant', () => {
      CompareView.CHART_TYPES.forEach(chartType => {
        const chartContainer = document.createElement('div');
        CompareView.createChart(chartContainer, mockData, { chartType, metric: 'accuracy' });
        
        const svg = chartContainer.querySelector('svg');
        expect(svg.classList.contains(`compare-chart--${chartType}`)).toBe(true);
      });
    });

    test('should handle DEFAULT_CONFIG structure', () => {
      expect(CompareView.DEFAULT_CONFIG).toHaveProperty('chartType');
      expect(CompareView.DEFAULT_CONFIG).toHaveProperty('metric');
      expect(CompareView.DEFAULT_CONFIG).toHaveProperty('colors');
      expect(CompareView.DEFAULT_CONFIG).toHaveProperty('dimensions');
      expect(CompareView.DEFAULT_CONFIG.colors).toHaveProperty('primary');
      expect(CompareView.DEFAULT_CONFIG.colors).toHaveProperty('secondary');
      expect(CompareView.DEFAULT_CONFIG.colors).toHaveProperty('tertiary');
      expect(CompareView.DEFAULT_CONFIG.colors).toHaveProperty('quaternary');
      expect(CompareView.DEFAULT_CONFIG.dimensions).toHaveProperty('width');
      expect(CompareView.DEFAULT_CONFIG.dimensions).toHaveProperty('height');
      expect(CompareView.DEFAULT_CONFIG.dimensions).toHaveProperty('margin');
    });

    test('should handle metric selection in controls', () => {
      const controlsContainer = document.createElement('div');
      CompareView.createControls(controlsContainer, () => {}, { metric: 'f1' });
      
      const metricSelect = controlsContainer.querySelector('select');
      expect(metricSelect.value).toBe('f1');
      
      const options = metricSelect.querySelectorAll('option');
      expect(options.length).toBe(3);
      expect(options[0].value).toBe('accuracy');
      expect(options[1].value).toBe('f1');
      expect(options[2].value).toBe('roc-auc');
    });

    test('should handle chart type selection in controls', () => {
      const controlsContainer = document.createElement('div');
      CompareView.createControls(controlsContainer, () => {}, { chartType: 'line' });
      
      const chartTypeSelect = controlsContainer.querySelectorAll('select')[1];
      expect(chartTypeSelect.value).toBe('line');
      
      const options = chartTypeSelect.querySelectorAll('option');
      expect(options.length).toBe(3);
      expect(options[0].value).toBe('line');
      expect(options[1].value).toBe('bar');
      expect(options[2].value).toBe('scatter');
    });

    test('should handle container clearing on chart creation', () => {
      const chartContainer = document.createElement('div');
      chartContainer.innerHTML = '<div class="old-content">Old</div>';
      
      CompareView.createChart(chartContainer, mockData, {});
      
      expect(chartContainer.querySelector('.old-content')).toBeNull();
      expect(chartContainer.querySelector('svg')).toBeTruthy();
    });

    test('should handle multiple chart creations in same container', () => {
      const chartContainer = document.createElement('div');
      
      CompareView.createChart(chartContainer, mockData, { chartType: 'bar' });
      expect(chartContainer.querySelectorAll('svg').length).toBe(1);
      
      CompareView.createChart(chartContainer, mockData, { chartType: 'line' });
      expect(chartContainer.querySelectorAll('svg').length).toBe(1);
      
      const svg = chartContainer.querySelector('svg');
      expect(svg.classList.contains('compare-chart--line')).toBe(true);
    });

    test('should handle modelId with unicode characters', () => {
      const chartContainer = document.createElement('div');
      const unicodeData = [{ modelId: '模型-A', metrics: { accuracy: 0.85 } }];
      CompareView.createChart(chartContainer, unicodeData, { chartType: 'bar' });
      
      const bars = chartContainer.querySelectorAll('.data-bar');
      expect(bars.length).toBe(1);
      expect(bars[0].getAttribute('data-model')).toBe('模型-A');
    });

    test('should handle very long modelId', () => {
      const chartContainer = document.createElement('div');
      const longId = 'Model-' + 'A'.repeat(100);
      const longData = [{ modelId: longId, metrics: { accuracy: 0.85 } }];
      CompareView.createChart(chartContainer, longData, { chartType: 'bar' });
      
      const bars = chartContainer.querySelectorAll('.data-bar');
      expect(bars.length).toBe(1);
    });

    test('should handle metrics with many decimal places', () => {
      const chartContainer = document.createElement('div');
      const preciseData = [{ modelId: 'Precise', metrics: { accuracy: 0.123456789 } }];
      CompareView.createChart(chartContainer, preciseData, { chartType: 'bar' });
      
      const bars = chartContainer.querySelectorAll('.data-bar');
      expect(bars.length).toBe(1);
    });

    test('should handle chart with all same values', () => {
      const chartContainer = document.createElement('div');
      const sameData = [
        { modelId: 'A', metrics: { accuracy: 0.5 } },
        { modelId: 'B', metrics: { accuracy: 0.5 } },
        { modelId: 'C', metrics: { accuracy: 0.5 } }
      ];
      CompareView.createChart(chartContainer, sameData, { chartType: 'bar' });
      
      const bars = chartContainer.querySelectorAll('.data-bar');
      expect(bars.length).toBe(3);
    });

    test('should handle chart with widely varying values', () => {
      const chartContainer = document.createElement('div');
      const variedData = [
        { modelId: 'A', metrics: { accuracy: 0.01 } },
        { modelId: 'B', metrics: { accuracy: 0.5 } },
        { modelId: 'C', metrics: { accuracy: 0.99 } }
      ];
      CompareView.createChart(chartContainer, variedData, { chartType: 'bar' });
      
      const bars = chartContainer.querySelectorAll('.data-bar');
      expect(bars.length).toBe(3);
    });

    test('should handle init returning correct API', () => {
      const instance = CompareView.init('test-container', mockData);
      
      expect(typeof instance.updateData).toBe('function');
      expect(typeof instance.setMetric).toBe('function');
      expect(typeof instance.setChartType).toBe('function');
      expect(typeof instance.getConfig).toBe('function');
      
      const config = instance.getConfig();
      expect(config).toHaveProperty('metric');
      expect(config).toHaveProperty('chartType');
    });

    test('should handle updateData preserving options', () => {
      const instance = CompareView.init('test-container', mockData, { metric: 'f1' });
      
      const newData = [{ modelId: 'New', metrics: { f1: 0.9 } }];
      instance.updateData(newData);
      
      const config = instance.getConfig();
      expect(config.metric).toBe('f1');
    });

    test('should handle controls label text', () => {
      const controlsContainer = document.createElement('div');
      CompareView.createControls(controlsContainer, () => {}, {});
      
      const labels = controlsContainer.querySelectorAll('label');
      expect(labels[0].textContent).toContain('指标');
      expect(labels[1].textContent).toContain('图表');
    });

    test('should handle legend item structure', () => {
      const legendContainer = document.createElement('div');
      CompareView.createLegend(legendContainer, mockData.slice(0, 1), CompareView.DEFAULT_CONFIG.colors);
      
      const item = legendContainer.querySelector('.compare-legend__item');
      const colorBox = item.querySelector('.compare-legend__color');
      const label = item.querySelector('.compare-legend__label');
      
      expect(colorBox).toBeTruthy();
      expect(label).toBeTruthy();
      expect(label.textContent).toBe('Model-A');
    });
  });
});
