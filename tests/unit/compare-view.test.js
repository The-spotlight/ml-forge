import { CompareView, ChartType, MetricType } from '../../ui/compare-view.js';

describe('CompareView', () => {
  let container;

  beforeEach(() => {
    const noop = () => {};
    HTMLCanvasElement.prototype.getContext = () => ({
      clearRect: noop,
      fillStyle: '',
      fillRect: noop,
      strokeRect: noop,
      strokeStyle: '',
      lineWidth: 1,
      beginPath: noop,
      moveTo: noop,
      lineTo: noop,
      stroke: noop,
      font: '',
      textAlign: '',
      fillText: noop,
      save: noop,
      translate: noop,
      rotate: noop,
      restore: noop,
      arc: noop,
      fill: noop
    });

    container = document.createElement('div');
    container.id = 'app';
    document.body.appendChild(container);
  });

  afterEach(() => {
    if (document.body.contains(container)) {
      document.body.removeChild(container);
    }
  });

  describe('Initialization', () => {
    test('should initialize with default values', () => {
      const view = new CompareView('app');
      expect(view.currentMetric).toBe(MetricType.ACCURACY);
      expect(view.currentChartType).toBe(ChartType.BAR);
      expect(view.models.length).toBeGreaterThan(0);
    });

    test('should render layout correctly', () => {
      new CompareView('app');
      expect(document.querySelector('.compare-container')).toBeTruthy();
      expect(document.getElementById('metric-select')).toBeTruthy();
      expect(document.getElementById('chart-type-select')).toBeTruthy();
      expect(document.getElementById('compare-chart')).toBeTruthy();
      expect(document.getElementById('metrics-table')).toBeTruthy();
    });

    test('should create mock context when canvas context unavailable', () => {
      const view = new CompareView('app');
      expect(view.ctx).toBeDefined();
      expect(view.createMockContext).toBeDefined();
      const mockCtx = view.createMockContext();
      expect(mockCtx.clearRect).toBeDefined();
    });
  });

  describe('Model Data', () => {
    test('should load sample data with all metrics', () => {
      const view = new CompareView('app');
      expect(view.models.length).toBe(4);
      view.models.forEach(model => {
        expect(model.name).toBeDefined();
        expect(model.accuracy).toBeDefined();
        expect(model.f1).toBeDefined();
        expect(model.roc_auc).toBeDefined();
      });
    });

    test('should select models by default', () => {
      const view = new CompareView('app');
      expect(view.selectedModels).toEqual(['model_a', 'model_b']);
    });

    test('should update selected models programmatically', () => {
      const view = new CompareView('app');
      view.selectModels(['model_a', 'model_c']);
      expect(view.selectedModels).toEqual(['model_a', 'model_c']);
    });

    test('should add new model dynamically', () => {
      const view = new CompareView('app');
      const newModel = {
        id: 'model_e',
        name: 'Test Model',
        type: 'test',
        accuracy: 0.95,
        f1: 0.94,
        roc_auc: 0.96,
        trainingTime: '10s'
      };
      view.addModel(newModel);
      expect(view.models.length).toBe(5);
      expect(view.models[4].name).toBe('Test Model');
    });
  });

  describe('Model List UI', () => {
    test('should render model list correctly', () => {
      new CompareView('app');
      const modelItems = document.querySelectorAll('.model-item');
      expect(modelItems.length).toBe(4);
    });

    test('should show selected state', () => {
      new CompareView('app');
      const selectedItems = document.querySelectorAll('.model-item.selected');
      expect(selectedItems.length).toBe(2);
    });
  });

  describe('Metric Switching', () => {
    test('should switch to accuracy metric', () => {
      const view = new CompareView('app');
      view.setMetric(MetricType.ACCURACY);
      expect(view.currentMetric).toBe(MetricType.ACCURACY);
    });

    test('should switch to f1 metric', () => {
      const view = new CompareView('app');
      view.setMetric(MetricType.F1);
      expect(view.currentMetric).toBe(MetricType.F1);
    });

    test('should switch to roc_auc metric', () => {
      const view = new CompareView('app');
      view.setMetric(MetricType.ROC_AUC);
      expect(view.currentMetric).toBe(MetricType.ROC_AUC);
    });

    test('should change metric via dropdown', () => {
      new CompareView('app');
      const select = document.getElementById('metric-select');
      select.value = 'f1';
      select.dispatchEvent(new Event('change'));
      expect(select.value).toBe('f1');
    });
  });

  describe('Chart Type Switching', () => {
    test('should switch to bar chart', () => {
      const view = new CompareView('app');
      view.setChartType(ChartType.BAR);
      expect(view.currentChartType).toBe(ChartType.BAR);
    });

    test('should switch to line chart', () => {
      const view = new CompareView('app');
      view.setChartType(ChartType.LINE);
      expect(view.currentChartType).toBe(ChartType.LINE);
    });

    test('should switch to scatter chart', () => {
      const view = new CompareView('app');
      view.setChartType(ChartType.SCATTER);
      expect(view.currentChartType).toBe(ChartType.SCATTER);
    });

    test('should change chart type via dropdown', () => {
      new CompareView('app');
      const select = document.getElementById('chart-type-select');
      select.value = 'line';
      select.dispatchEvent(new Event('change'));
      expect(select.value).toBe('line');
    });
  });

  describe('Chart Rendering', () => {
    test('should render chart without errors', () => {
      const view = new CompareView('app');
      expect(() => view.renderChart()).not.toThrow();
    });

    test('should handle empty model selection', () => {
      const view = new CompareView('app');
      view.selectModels([]);
      expect(view.selectedModels).toEqual([]);
      expect(() => view.renderChart()).not.toThrow();
    });

    test('should call drawing functions', () => {
      const view = new CompareView('app');
      expect(() => view.drawChartBackground()).not.toThrow();
      expect(() => view.drawAxes()).not.toThrow();
      expect(() => view.drawBarChart(view.models)).not.toThrow();
      expect(() => view.drawLineChart(view.models)).not.toThrow();
      expect(() => view.drawScatterChart(view.models)).not.toThrow();
      expect(() => view.drawLegend(view.models)).not.toThrow();
      expect(() => view.drawChartTitle()).not.toThrow();
    });
  });

  describe('Metrics Table', () => {
    test('should render metrics table with selected models', () => {
      new CompareView('app');
      const rows = document.querySelectorAll('#metrics-body tr');
      expect(rows.length).toBe(2);
    });

    test('should update table when models change', () => {
      const view = new CompareView('app');
      view.selectModels(['model_a', 'model_b', 'model_c']);
      const rows = document.querySelectorAll('#metrics-body tr');
      expect(rows.length).toBe(3);
    });

    test('should display all metric columns', () => {
      new CompareView('app');
      const headers = document.querySelectorAll('#metrics-table th');
      expect(headers.length).toBe(5);
      expect(headers[1].textContent).toContain('Accuracy');
      expect(headers[2].textContent).toContain('F1');
      expect(headers[3].textContent).toContain('ROC');
    });

    test('should display metric values as percentages', () => {
      new CompareView('app');
      const firstRowCells = document.querySelectorAll('#metrics-body tr:first-child td');
      expect(firstRowCells[1].textContent).toContain('%');
      expect(firstRowCells[2].textContent).toContain('%');
      expect(firstRowCells[3].textContent).toContain('%');
    });
  });

  describe('Integration Test: Compare View Workflow', () => {
    test('select A/B regression models, verify metrics and chart switching', () => {
      const view = new CompareView('app');
      
      view.selectModels(['model_a', 'model_b']);
      
      const rows = document.querySelectorAll('#metrics-body tr');
      expect(rows.length).toBe(2);
      
      const firstRowCells = rows[0].querySelectorAll('td');
      expect(firstRowCells[0].textContent).toBe('Logistic Regression');
      expect(parseFloat(firstRowCells[1].textContent)).toBeGreaterThan(0);
      
      view.setMetric(MetricType.ACCURACY);
      expect(view.currentMetric).toBe('accuracy');
      
      view.setMetric(MetricType.F1);
      expect(view.currentMetric).toBe('f1');
      
      view.setMetric(MetricType.ROC_AUC);
      expect(view.currentMetric).toBe('roc_auc');
      
      view.setChartType(ChartType.BAR);
      expect(view.currentChartType).toBe('bar');
      
      view.setChartType(ChartType.LINE);
      expect(view.currentChartType).toBe('line');
      
      view.setChartType(ChartType.SCATTER);
      expect(view.currentChartType).toBe('scatter');
      
      expect(() => view.renderChart()).not.toThrow();
    });
  });
});
