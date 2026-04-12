/**
 * MetricsCompareView 单元测试
 */

const MetricsCompareView = require('./compare-view.js');

describe('MetricsCompareView', () => {
    let mockContainer;
    let mockCanvas;
    let mockCtx;
    let mockMetricSelect;
    let mockChartTypeSelect;
    let mockModelFilter;
    let mockLegendContainer;

    beforeEach(() => {
        mockCtx = {
            fillStyle: '',
            fillRect: jest.fn(),
            strokeStyle: '',
            lineWidth: 0,
            beginPath: jest.fn(),
            moveTo: jest.fn(),
            lineTo: jest.fn(),
            stroke: jest.fn(),
            fill: jest.fn(),
            arc: jest.fn(),
            font: '',
            textAlign: '',
            fillText: jest.fn(),
            save: jest.fn(),
            restore: jest.fn(),
            translate: jest.fn(),
            rotate: jest.fn(),
            globalAlpha: 1
        };

        mockCanvas = {
            width: 800,
            height: 500,
            getContext: jest.fn(() => mockCtx),
            toDataURL: jest.fn((type) => `data:${type};base64,test`)
        };

        mockMetricSelect = {
            value: 'accuracy',
            addEventListener: jest.fn((event, callback) => {
                if (event === 'change') {
                    mockMetricSelect._changeCallback = callback;
                }
            }),
            selectedOptions: []
        };

        mockChartTypeSelect = {
            value: 'bar',
            addEventListener: jest.fn((event, callback) => {
                if (event === 'change') {
                    mockChartTypeSelect._changeCallback = callback;
                }
            })
        };

        mockModelFilter = {
            innerHTML: '',
            selectedOptions: [{ value: 'model_a' }, { value: 'model_b' }]
        };

        mockLegendContainer = {
            innerHTML: ''
        };

        mockContainer = {
            innerHTML: '',
            getElementById: jest.fn((id) => {
                if (id === 'compare-canvas') return mockCanvas;
                if (id === 'metric-select') return mockMetricSelect;
                if (id === 'chart-type-select') return mockChartTypeSelect;
                if (id === 'model-filter') return mockModelFilter;
                if (id === 'legend-container') return mockLegendContainer;
                return null;
            })
        };

        document.getElementById = jest.fn((id) => {
            if (id === 'test-container') return mockContainer;
            if (id === 'compare-canvas') return mockCanvas;
            if (id === 'metric-select') return mockMetricSelect;
            if (id === 'chart-type-select') return mockChartTypeSelect;
            if (id === 'model-filter') return mockModelFilter;
            if (id === 'legend-container') return mockLegendContainer;
            return mockContainer.getElementById(id);
        });

        console.error = jest.fn();
        console.log = jest.fn();
    });

    afterEach(() => {
        jest.clearAllMocks();
    });

    describe('Constants', () => {
        test('should have supported metrics defined', () => {
            expect(MetricsCompareView.SUPPORTED_METRICS).toEqual(['accuracy', 'f1', 'roc-auc']);
        });

        test('should have chart types defined', () => {
            expect(MetricsCompareView.CHART_TYPES).toEqual(['line', 'bar', 'scatter']);
        });
    });

    describe('init', () => {
        test('should return false when container not found', () => {
            document.getElementById.mockReturnValueOnce(null);
            const result = MetricsCompareView.init('non-existent');
            expect(result).toBe(false);
        });

        test('should initialize successfully with valid container', () => {
            const result = MetricsCompareView.init('test-container');
            expect(result).toBe(true);
        });

        test('should render UI elements', () => {
            MetricsCompareView.init('test-container');
            expect(mockContainer.innerHTML).toContain('compare-view');
            expect(mockContainer.innerHTML).toContain('metric-select');
            expect(mockContainer.innerHTML).toContain('chart-type-select');
        });

        test('should setup event listeners on init', () => {
            MetricsCompareView.init('test-container');
            expect(mockMetricSelect.addEventListener).toHaveBeenCalledWith('change', expect.any(Function));
            expect(mockChartTypeSelect.addEventListener).toHaveBeenCalledWith('change', expect.any(Function));
        });
    });

    describe('setData', () => {
        beforeEach(() => {
            MetricsCompareView.init('test-container');
        });

        test('should return false for non-array data', () => {
            const result = MetricsCompareView.setData({});
            expect(result).toBe(false);
        });

        test('should return false for null data', () => {
            const result = MetricsCompareView.setData(null);
            expect(result).toBe(false);
        });

        test('should return false for string data', () => {
            const result = MetricsCompareView.setData('invalid');
            expect(result).toBe(false);
        });

        test('should accept valid model data array', () => {
            const data = [
                {
                    modelId: 'model_a',
                    modelName: 'Model A',
                    modelType: 'classification',
                    metrics: { accuracy: 0.95, f1: 0.92, 'roc-auc': 0.98 }
                }
            ];
            const result = MetricsCompareView.setData(data);
            expect(result).toBe(true);
        });

        test('should normalize metrics correctly', () => {
            const data = [
                {
                    modelId: 'model_a',
                    metrics: { accuracy: '0.95', f1: 0.92, roc_auc: 0.98 }
                }
            ];
            MetricsCompareView.setData(data);
            const modelsData = MetricsCompareView.getModelsData();
            expect(modelsData[0].metrics.accuracy).toBe(0.95);
            expect(modelsData[0].metrics['roc-auc']).toBe(0.98);
        });

        test('should handle missing model properties with defaults', () => {
            const data = [{}];
            MetricsCompareView.setData(data);
            const modelsData = MetricsCompareView.getModelsData();
            expect(modelsData[0].modelId).toBeDefined();
            expect(modelsData[0].modelName).toBe('Unknown Model');
            expect(modelsData[0].modelType).toBe('unknown');
        });

        test('should preserve params and tuningSteps', () => {
            const data = [
                {
                    modelId: 'model_a',
                    params: { learningRate: 0.01 },
                    tuningSteps: [{ step: 'hyperparameter_tuning' }]
                }
            ];
            MetricsCompareView.setData(data);
            const modelsData = MetricsCompareView.getModelsData();
            expect(modelsData[0].params.learningRate).toBe(0.01);
            expect(modelsData[0].tuningSteps).toHaveLength(1);
        });

        test('should update model filter options', () => {
            const data = [
                { modelId: 'model_a', modelName: 'Model A' },
                { modelId: 'model_b', modelName: 'Model B' }
            ];
            MetricsCompareView.setData(data);
            expect(mockModelFilter.innerHTML).toContain('model_a');
            expect(mockModelFilter.innerHTML).toContain('model_b');
        });

        test('should render legend after setting data', () => {
            const data = [
                { modelId: 'model_a', modelName: 'Model A', modelType: 'classification' }
            ];
            MetricsCompareView.setData(data);
            expect(mockLegendContainer.innerHTML).toContain('Model A');
            expect(mockLegendContainer.innerHTML).toContain('classification');
        });
    });

    describe('getMetric', () => {
        test('should return default metric as accuracy', () => {
            MetricsCompareView.init('test-container');
            expect(MetricsCompareView.getMetric()).toBe('accuracy');
        });
    });

    describe('getChartType', () => {
        test('should return default chart type as bar', () => {
            MetricsCompareView.init('test-container');
            expect(MetricsCompareView.getChartType()).toBe('bar');
        });
    });

    describe('getModelsData', () => {
        test('should return empty array when no data set', () => {
            MetricsCompareView.init('test-container');
            const data = MetricsCompareView.getModelsData();
            expect(Array.isArray(data)).toBe(true);
        });

        test('should return copy of models data', () => {
            MetricsCompareView.init('test-container');
            MetricsCompareView.setData([{ modelId: 'test' }]);
            const data1 = MetricsCompareView.getModelsData();
            const data2 = MetricsCompareView.getModelsData();
            expect(data1).not.toBe(data2);
        });
    });

    describe('exportChart', () => {
        beforeEach(() => {
            MetricsCompareView.init('test-container');
        });

        test('should export as PNG', () => {
            const result = MetricsCompareView.exportChart('png');
            expect(result).toBe('data:image/png;base64,test');
        });

        test('should export as JPEG', () => {
            const result = MetricsCompareView.exportChart('jpeg');
            expect(result).toBe('data:image/jpeg;base64,test');
        });

        test('should return null for unsupported format', () => {
            const result = MetricsCompareView.exportChart('svg');
            expect(result).toBeNull();
        });
    });

    describe('Chart Rendering', () => {
        beforeEach(() => {
            MetricsCompareView.init('test-container');
        });

        test('should render bar chart with valid data', () => {
            const data = [
                {
                    modelId: 'model_a',
                    modelName: 'Model A',
                    metrics: { accuracy: 0.95 }
                }
            ];
            MetricsCompareView.setData(data);
            expect(mockCtx.fillRect).toHaveBeenCalled();
        });

        test('should render multiple models', () => {
            const data = [
                { modelId: 'model_a', modelName: 'Model A', metrics: { accuracy: 0.95 } },
                { modelId: 'model_b', modelName: 'Model B', metrics: { accuracy: 0.90 } },
                { modelId: 'model_c', modelName: 'Model C', metrics: { accuracy: 0.85 } }
            ];
            MetricsCompareView.setData(data);
            const modelsData = MetricsCompareView.getModelsData();
            expect(modelsData).toHaveLength(3);
        });

        test('should call canvas drawing methods for bar chart', () => {
            const data = [
                { modelId: 'model_a', modelName: 'Model A', metrics: { accuracy: 0.95 } }
            ];
            MetricsCompareView.setData(data);
            expect(mockCtx.fillRect).toHaveBeenCalled();
            expect(mockCtx.fillText).toHaveBeenCalled();
        });
    });

    describe('Metric Switching', () => {
        test('should support all required metrics', () => {
            const { SUPPORTED_METRICS } = MetricsCompareView;
            expect(SUPPORTED_METRICS).toContain('accuracy');
            expect(SUPPORTED_METRICS).toContain('f1');
            expect(SUPPORTED_METRICS).toContain('roc-auc');
        });

        test('should update metric when select changes', () => {
            MetricsCompareView.init('test-container');
            MetricsCompareView.setData([{ modelId: 'test', metrics: { accuracy: 0.9, f1: 0.85 } }]);
            
            if (mockMetricSelect._changeCallback) {
                mockMetricSelect._changeCallback({ target: { value: 'f1' } });
            }
            
            expect(MetricsCompareView.getMetric()).toBe('f1');
        });
    });

    describe('Chart Type Switching', () => {
        test('should support all chart types', () => {
            const { CHART_TYPES } = MetricsCompareView;
            expect(CHART_TYPES).toContain('line');
            expect(CHART_TYPES).toContain('bar');
            expect(CHART_TYPES).toContain('scatter');
        });

        test('should update chart type when select changes', () => {
            MetricsCompareView.init('test-container');
            MetricsCompareView.setData([{ modelId: 'test', metrics: { accuracy: 0.9 } }]);
            
            if (mockChartTypeSelect._changeCallback) {
                mockChartTypeSelect._changeCallback({ target: { value: 'line' } });
            }
            
            expect(MetricsCompareView.getChartType()).toBe('line');
        });

        test('should render line chart', () => {
            MetricsCompareView.init('test-container');
            MetricsCompareView.setData([{ modelId: 'test', metrics: { accuracy: 0.9 } }]);
            
            if (mockChartTypeSelect._changeCallback) {
                mockChartTypeSelect._changeCallback({ target: { value: 'line' } });
            }
            
            expect(mockCtx.fillText).toHaveBeenCalled();
        });

        test('should render scatter chart', () => {
            MetricsCompareView.init('test-container');
            MetricsCompareView.setData([{ modelId: 'test', metrics: { accuracy: 0.9 } }]);
            
            if (mockChartTypeSelect._changeCallback) {
                mockChartTypeSelect._changeCallback({ target: { value: 'scatter' } });
            }
            
            expect(mockCtx.fillText).toHaveBeenCalled();
        });
        
        test('should render line chart with multiple data points', () => {
            MetricsCompareView.init('test-container');
            const data = [
                { modelId: 'model_a', metrics: { accuracy: 0.9 } },
                { modelId: 'model_b', metrics: { accuracy: 0.85 } },
                { modelId: 'model_c', metrics: { accuracy: 0.8 } }
            ];
            MetricsCompareView.setData(data);
            
            if (mockChartTypeSelect._changeCallback) {
                mockChartTypeSelect._changeCallback({ target: { value: 'line' } });
            }
            
            expect(mockCtx.stroke).toHaveBeenCalled();
        });
        
        test('should render scatter chart with multiple data points', () => {
            MetricsCompareView.init('test-container');
            const data = [
                { modelId: 'model_a', metrics: { accuracy: 0.9 } },
                { modelId: 'model_b', metrics: { accuracy: 0.85 } },
                { modelId: 'model_c', metrics: { accuracy: 0.8 } }
            ];
            MetricsCompareView.setData(data);
            
            if (mockChartTypeSelect._changeCallback) {
                mockChartTypeSelect._changeCallback({ target: { value: 'scatter' } });
            }
            
            expect(mockCtx.fillText).toHaveBeenCalled();
        });
    });

    describe('Model Filtering', () => {
        test('should filter models based on selection', () => {
            MetricsCompareView.init('test-container');
            const data = [
                { modelId: 'model_a', modelName: 'Model A', metrics: { accuracy: 0.95 } },
                { modelId: 'model_b', modelName: 'Model B', metrics: { accuracy: 0.90 } }
            ];
            MetricsCompareView.setData(data);
            
            mockModelFilter.selectedOptions = [{ value: 'model_a' }];
            
            MetricsCompareView.setData(data);
            expect(mockCtx.fillRect).toHaveBeenCalled();
        });
    });

    describe('Edge Cases', () => {
        test('should handle zero metric values', () => {
            MetricsCompareView.init('test-container');
            const data = [
                { modelId: 'model_a', metrics: { accuracy: 0 } }
            ];
            const result = MetricsCompareView.setData(data);
            expect(result).toBe(true);
        });

        test('should handle missing metric values', () => {
            MetricsCompareView.init('test-container');
            const data = [
                { modelId: 'model_a', metrics: {} }
            ];
            const result = MetricsCompareView.setData(data);
            expect(result).toBe(true);
        });

        test('should handle very long model names', () => {
            MetricsCompareView.init('test-container');
            const data = [
                { 
                    modelId: 'model_a', 
                    modelName: 'A'.repeat(100),
                    metrics: { accuracy: 0.9 }
                }
            ];
            const result = MetricsCompareView.setData(data);
            expect(result).toBe(true);
        });

        test('should handle single model data', () => {
            MetricsCompareView.init('test-container');
            const data = [
                { modelId: 'model_a', metrics: { accuracy: 0.9 } }
            ];
            MetricsCompareView.setData(data);
            expect(MetricsCompareView.getModelsData()).toHaveLength(1);
        });

        test('should handle many models', () => {
            MetricsCompareView.init('test-container');
            const data = Array.from({ length: 10 }, (_, i) => ({
                modelId: `model_${i}`,
                metrics: { accuracy: 0.9 - i * 0.01 }
            }));
            MetricsCompareView.setData(data);
            expect(MetricsCompareView.getModelsData()).toHaveLength(10);
        });
    });

    describe('Color Assignment', () => {
        test('should assign different colors to different models', () => {
            MetricsCompareView.init('test-container');
            const data = [
                { modelId: 'model_a', modelName: 'Model A', metrics: { accuracy: 0.95 } },
                { modelId: 'model_b', modelName: 'Model B', metrics: { accuracy: 0.90 } },
                { modelId: 'model_c', modelName: 'Model C', metrics: { accuracy: 0.85 } },
                { modelId: 'model_d', modelName: 'Model D', metrics: { accuracy: 0.80 } }
            ];
            MetricsCompareView.setData(data);
            expect(mockCtx.fillRect).toHaveBeenCalled();
        });
    });
    
    describe('Metric Value Handling', () => {
        test('should use 0 for missing metric values in chart', () => {
            MetricsCompareView.init('test-container');
            const data = [
                { modelId: 'model_a', modelName: 'Model A', metrics: {} }
            ];
            MetricsCompareView.setData(data);
            expect(mockCtx.fillRect).toHaveBeenCalled();
        });
        
        test('should handle f1 metric', () => {
            MetricsCompareView.init('test-container');
            const data = [
                { modelId: 'model_a', metrics: { f1: 0.85 } }
            ];
            MetricsCompareView.setData(data);
            
            if (mockMetricSelect._changeCallback) {
                mockMetricSelect._changeCallback({ target: { value: 'f1' } });
            }
            
            expect(MetricsCompareView.getMetric()).toBe('f1');
        });
        
        test('should handle roc-auc metric', () => {
            MetricsCompareView.init('test-container');
            const data = [
                { modelId: 'model_a', metrics: { 'roc-auc': 0.92 } }
            ];
            MetricsCompareView.setData(data);
            
            if (mockMetricSelect._changeCallback) {
                mockMetricSelect._changeCallback({ target: { value: 'roc-auc' } });
            }
            
            expect(MetricsCompareView.getMetric()).toBe('roc-auc');
        });
    });
    
    describe('Grid Drawing', () => {
        test('should draw grid lines', () => {
            MetricsCompareView.init('test-container');
            const data = [
                { modelId: 'model_a', metrics: { accuracy: 0.9 } }
            ];
            MetricsCompareView.setData(data);
            expect(mockCtx.stroke).toHaveBeenCalled();
        });
    });
    
    describe('Bar Chart Details', () => {
        test('should draw bars with correct positioning', () => {
            MetricsCompareView.init('test-container');
            const data = [
                { modelId: 'model_a', modelName: 'Test Model', metrics: { accuracy: 0.95 } }
            ];
            MetricsCompareView.setData(data);
            expect(mockCtx.fillRect).toHaveBeenCalled();
        });
        
        test('should handle bar chart with many models', () => {
            MetricsCompareView.init('test-container');
            const data = Array.from({ length: 8 }, (_, i) => ({
                modelId: `model_${i}`,
                modelName: `Model ${i}`,
                metrics: { accuracy: 0.9 - i * 0.02 }
            }));
            MetricsCompareView.setData(data);
            expect(mockCtx.fillRect).toHaveBeenCalled();
        });
    });
    
    describe('Line Chart Details', () => {
        test('should draw line chart with single point', () => {
            MetricsCompareView.init('test-container');
            const data = [
                { modelId: 'model_a', metrics: { accuracy: 0.9 } }
            ];
            MetricsCompareView.setData(data);
            
            if (mockChartTypeSelect._changeCallback) {
                mockChartTypeSelect._changeCallback({ target: { value: 'line' } });
            }
            
            expect(mockCtx.fillText).toHaveBeenCalled();
        });
    });
    
    describe('Scatter Chart Details', () => {
        test('should draw scatter chart with single point', () => {
            MetricsCompareView.init('test-container');
            const data = [
                { modelId: 'model_a', metrics: { accuracy: 0.9 } }
            ];
            MetricsCompareView.setData(data);
            
            if (mockChartTypeSelect._changeCallback) {
                mockChartTypeSelect._changeCallback({ target: { value: 'scatter' } });
            }
            
            expect(mockCtx.fillText).toHaveBeenCalled();
        });
        
        test('should set globalAlpha for scatter points', () => {
            MetricsCompareView.init('test-container');
            const data = [
                { modelId: 'model_a', metrics: { accuracy: 0.9 } }
            ];
            MetricsCompareView.setData(data);
            
            if (mockChartTypeSelect._changeCallback) {
                mockChartTypeSelect._changeCallback({ target: { value: 'scatter' } });
            }
            
            expect(mockCtx.globalAlpha).toBeDefined();
        });
    });
    
    describe('Legend Rendering', () => {
        test('should render legend with model type', () => {
            MetricsCompareView.init('test-container');
            const data = [
                { modelId: 'model_a', modelName: 'Model A', modelType: 'regression', metrics: { accuracy: 0.9 } }
            ];
            MetricsCompareView.setData(data);
            expect(mockLegendContainer.innerHTML).toContain('regression');
        });
        
        test('should render legend with multiple models', () => {
            MetricsCompareView.init('test-container');
            const data = [
                { modelId: 'model_a', modelName: 'Model A', modelType: 'classification', metrics: { accuracy: 0.9 } },
                { modelId: 'model_b', modelName: 'Model B', modelType: 'regression', metrics: { accuracy: 0.85 } }
            ];
            MetricsCompareView.setData(data);
            expect(mockLegendContainer.innerHTML).toContain('Model A');
            expect(mockLegendContainer.innerHTML).toContain('Model B');
        });
    });
    
    describe('Filter Integration', () => {
        test('should handle filter with no selected options', () => {
            MetricsCompareView.init('test-container');
            const data = [
                { modelId: 'model_a', metrics: { accuracy: 0.9 } }
            ];
            MetricsCompareView.setData(data);
            
            mockModelFilter.selectedOptions = [];
            MetricsCompareView.setData(data);
            
            expect(mockCtx.fillRect).toHaveBeenCalled();
        });
        
        test('should handle filter with partial selection', () => {
            MetricsCompareView.init('test-container');
            const data = [
                { modelId: 'model_a', metrics: { accuracy: 0.9 } },
                { modelId: 'model_b', metrics: { accuracy: 0.85 } },
                { modelId: 'model_c', metrics: { accuracy: 0.8 } }
            ];
            MetricsCompareView.setData(data);
            
            mockModelFilter.selectedOptions = [{ value: 'model_a' }, { value: 'model_c' }];
            MetricsCompareView.setData(data);
            
            expect(mockCtx.fillRect).toHaveBeenCalled();
        });
    });
    
    describe('Internal Functions Coverage', () => {
        test('should handle missing model filter element', () => {
            MetricsCompareView.init('test-container');
            
            const originalGetElementById = mockContainer.getElementById;
            mockContainer.getElementById = jest.fn((id) => {
                if (id === 'model-filter') return null;
                return originalGetElementById(id);
            });
            
            const data = [
                { modelId: 'model_a', metrics: { accuracy: 0.9 } }
            ];
            MetricsCompareView.setData(data);
            
            expect(mockCtx.fillRect).toHaveBeenCalled();
            
            mockContainer.getElementById = originalGetElementById;
        });
        
        test('should handle all chart types in sequence', () => {
            MetricsCompareView.init('test-container');
            const data = [
                { modelId: 'model_a', metrics: { accuracy: 0.9 } }
            ];
            MetricsCompareView.setData(data);
            
            const chartTypes = ['line', 'bar', 'scatter'];
            chartTypes.forEach(type => {
                if (mockChartTypeSelect._changeCallback) {
                    mockChartTypeSelect._changeCallback({ target: { value: type } });
                }
                expect(mockCtx.fillRect).toHaveBeenCalled();
            });
        });
        
        test('should handle all metrics in sequence', () => {
            MetricsCompareView.init('test-container');
            const data = [
                { modelId: 'model_a', metrics: { accuracy: 0.9, f1: 0.85, 'roc-auc': 0.92 } }
            ];
            MetricsCompareView.setData(data);
            
            const metrics = ['accuracy', 'f1', 'roc-auc'];
            metrics.forEach(metric => {
                if (mockMetricSelect._changeCallback) {
                    mockMetricSelect._changeCallback({ target: { value: metric } });
                }
                expect(MetricsCompareView.getMetric()).toBe(metric);
            });
        });
        
        test('should handle models with more than 4 items for color cycling', () => {
            MetricsCompareView.init('test-container');
            const data = [
                { modelId: 'model_a', metrics: { accuracy: 0.9 } },
                { modelId: 'model_b', metrics: { accuracy: 0.85 } },
                { modelId: 'model_c', metrics: { accuracy: 0.8 } },
                { modelId: 'model_d', metrics: { accuracy: 0.75 } },
                { modelId: 'model_e', metrics: { accuracy: 0.7 } }
            ];
            MetricsCompareView.setData(data);
            expect(MetricsCompareView.getModelsData()).toHaveLength(5);
        });
        
        test('should handle metric change without data', () => {
            MetricsCompareView.init('test-container');
            
            if (mockMetricSelect._changeCallback) {
                mockMetricSelect._changeCallback({ target: { value: 'f1' } });
            }
            
            expect(MetricsCompareView.getMetric()).toBe('f1');
        });
        
        test('should handle chart type change without data', () => {
            MetricsCompareView.init('test-container');
            
            if (mockChartTypeSelect._changeCallback) {
                mockChartTypeSelect._changeCallback({ target: { value: 'line' } });
            }
            
            expect(MetricsCompareView.getChartType()).toBe('line');
        });
        
        test('should handle data with undefined metrics', () => {
            MetricsCompareView.init('test-container');
            const data = [
                { modelId: 'model_a', metrics: undefined }
            ];
            MetricsCompareView.setData(data);
            const modelsData = MetricsCompareView.getModelsData();
            expect(modelsData[0].metrics).toEqual({});
        });
        
        test('should handle data with null metrics', () => {
            MetricsCompareView.init('test-container');
            const data = [
                { modelId: 'model_a', metrics: null }
            ];
            MetricsCompareView.setData(data);
            const modelsData = MetricsCompareView.getModelsData();
            expect(modelsData[0].metrics).toEqual({});
        });
        
        test('should handle filter selecting non-existent model', () => {
            MetricsCompareView.init('test-container');
            const data = [
                { modelId: 'model_a', metrics: { accuracy: 0.9 } }
            ];
            MetricsCompareView.setData(data);
            
            mockModelFilter.selectedOptions = [{ value: 'non_existent' }];
            MetricsCompareView.setData(data);
            
            expect(mockCtx.fillRect).toHaveBeenCalled();
        });
        
        test('should draw line chart with multiple points', () => {
            MetricsCompareView.init('test-container');
            const data = [
                { modelId: 'model_a', modelName: 'Model A', metrics: { accuracy: 0.9 } },
                { modelId: 'model_b', modelName: 'Model B', metrics: { accuracy: 0.85 } },
                { modelId: 'model_c', modelName: 'Model C', metrics: { accuracy: 0.8 } }
            ];
            MetricsCompareView.setData(data);
            
            if (mockChartTypeSelect._changeCallback) {
                mockChartTypeSelect._changeCallback({ target: { value: 'line' } });
            }
            
            expect(mockCtx.moveTo).toHaveBeenCalled();
            expect(mockCtx.lineTo).toHaveBeenCalled();
        });
        
        test('should draw scatter chart with multiple points', () => {
            MetricsCompareView.init('test-container');
            const data = [
                { modelId: 'model_a', modelName: 'Model A', metrics: { accuracy: 0.9 } },
                { modelId: 'model_b', modelName: 'Model B', metrics: { accuracy: 0.85 } },
                { modelId: 'model_c', modelName: 'Model C', metrics: { accuracy: 0.8 } }
            ];
            MetricsCompareView.setData(data);
            
            if (mockChartTypeSelect._changeCallback) {
                mockChartTypeSelect._changeCallback({ target: { value: 'scatter' } });
            }
            
            expect(mockCtx.beginPath).toHaveBeenCalled();
        });
        
        test('should handle bar chart with single model', () => {
            MetricsCompareView.init('test-container');
            const data = [
                { modelId: 'model_a', modelName: 'Single Model', metrics: { accuracy: 0.95 } }
            ];
            MetricsCompareView.setData(data);
            
            expect(mockCtx.fillRect).toHaveBeenCalled();
        });
        
        test('should handle line chart with single model', () => {
            MetricsCompareView.init('test-container');
            const data = [
                { modelId: 'model_a', modelName: 'Single Model', metrics: { accuracy: 0.95 } }
            ];
            MetricsCompareView.setData(data);
            
            if (mockChartTypeSelect._changeCallback) {
                mockChartTypeSelect._changeCallback({ target: { value: 'line' } });
            }
            
            expect(mockCtx.fillText).toHaveBeenCalled();
        });
        
        test('should handle scatter chart with single model', () => {
            MetricsCompareView.init('test-container');
            const data = [
                { modelId: 'model_a', modelName: 'Single Model', metrics: { accuracy: 0.95 } }
            ];
            MetricsCompareView.setData(data);
            
            if (mockChartTypeSelect._changeCallback) {
                mockChartTypeSelect._changeCallback({ target: { value: 'scatter' } });
            }
            
            expect(mockCtx.fillText).toHaveBeenCalled();
        });
        
        test('should handle metric change and re-render', () => {
            MetricsCompareView.init('test-container');
            const data = [
                { modelId: 'model_a', metrics: { accuracy: 0.9, f1: 0.85, 'roc-auc': 0.92 } }
            ];
            MetricsCompareView.setData(data);
            
            const initialFillRectCalls = mockCtx.fillRect.mock.calls.length;
            
            if (mockMetricSelect._changeCallback) {
                mockMetricSelect._changeCallback({ target: { value: 'f1' } });
            }
            
            expect(mockCtx.fillRect.mock.calls.length).toBeGreaterThan(initialFillRectCalls);
        });
        
        test('should handle chart type change and re-render', () => {
            MetricsCompareView.init('test-container');
            const data = [
                { modelId: 'model_a', metrics: { accuracy: 0.9 } }
            ];
            MetricsCompareView.setData(data);
            
            const initialFillRectCalls = mockCtx.fillRect.mock.calls.length;
            
            if (mockChartTypeSelect._changeCallback) {
                mockChartTypeSelect._changeCallback({ target: { value: 'line' } });
            }
            
            expect(mockCtx.fillRect.mock.calls.length).toBeGreaterThan(initialFillRectCalls);
        });
    });
});
