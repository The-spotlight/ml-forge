/**
 * ContextLogger 单元测试
 */

const ContextLogger = require('./logger.js');

describe('ContextLogger', () => {
    beforeEach(() => {
        ContextLogger.clearLogs();
        ContextLogger.clearContext();
        ContextLogger.setLogLevel('INFO');
        
        console.log = jest.fn();
        console.warn = jest.fn();
        console.error = jest.fn();
    });

    afterEach(() => {
        jest.clearAllMocks();
    });

    describe('Constants', () => {
        test('should have log levels defined', () => {
            expect(ContextLogger.LOG_LEVELS).toBeDefined();
            expect(ContextLogger.LOG_LEVELS.DEBUG).toBe(0);
            expect(ContextLogger.LOG_LEVELS.INFO).toBe(1);
            expect(ContextLogger.LOG_LEVELS.WARN).toBe(2);
            expect(ContextLogger.LOG_LEVELS.ERROR).toBe(3);
        });
    });

    describe('setLogLevel', () => {
        test('should set valid log level', () => {
            const result = ContextLogger.setLogLevel('DEBUG');
            expect(result).toBe(true);
            expect(ContextLogger.getLogLevel()).toBe('DEBUG');
        });

        test('should return false for invalid log level', () => {
            const result = ContextLogger.setLogLevel('INVALID');
            expect(result).toBe(false);
        });

        test('should accept all valid log levels', () => {
            const levels = ['DEBUG', 'INFO', 'WARN', 'ERROR'];
            levels.forEach(level => {
                expect(ContextLogger.setLogLevel(level)).toBe(true);
            });
        });
    });

    describe('createContext', () => {
        test('should create context with default values', () => {
            const context = ContextLogger.createContext();
            expect(context.modelId).toBeDefined();
            expect(context.runId).toBeDefined();
            expect(context.modelType).toBe('unknown');
            expect(context.params).toEqual({});
            expect(context.tuningSteps).toEqual([]);
        });

        test('should create context with custom values', () => {
            const options = {
                modelId: 'model_a',
                runId: 'run_001',
                modelType: 'classification',
                params: { learningRate: 0.01 },
                metadata: { version: '1.0' }
            };
            const context = ContextLogger.createContext(options);
            expect(context.modelId).toBe('model_a');
            expect(context.runId).toBe('run_001');
            expect(context.modelType).toBe('classification');
            expect(context.params.learningRate).toBe(0.01);
            expect(context.metadata.version).toBe('1.0');
        });

        test('should set current context', () => {
            ContextLogger.createContext({ modelId: 'test_model' });
            const current = ContextLogger.getCurrentContext();
            expect(current.modelId).toBe('test_model');
        });
    });

    describe('getCurrentContext', () => {
        test('should return null when no context set', () => {
            ContextLogger.clearContext();
            expect(ContextLogger.getCurrentContext()).toBeNull();
        });

        test('should return current context', () => {
            ContextLogger.createContext({ modelId: 'model_a' });
            const context = ContextLogger.getCurrentContext();
            expect(context.modelId).toBe('model_a');
        });
    });

    describe('setContext', () => {
        test('should set valid context', () => {
            const result = ContextLogger.setContext({
                modelId: 'model_a',
                runId: 'run_001',
                modelType: 'regression'
            });
            expect(result).toBe(true);
            expect(ContextLogger.getCurrentContext().modelId).toBe('model_a');
        });

        test('should return false for invalid context', () => {
            const result = ContextLogger.setContext(null);
            expect(result).toBe(false);
        });

        test('should return false for non-object context', () => {
            const result = ContextLogger.setContext('invalid');
            expect(result).toBe(false);
        });
    });

    describe('clearContext', () => {
        test('should clear current context', () => {
            ContextLogger.createContext({ modelId: 'model_a' });
            ContextLogger.clearContext();
            expect(ContextLogger.getCurrentContext()).toBeNull();
        });
    });

    describe('logTrainingParams', () => {
        test('should log training params to current context', () => {
            ContextLogger.createContext({ modelId: 'model_a' });
            const params = ContextLogger.logTrainingParams({
                epochs: 100,
                batchSize: 32
            });
            expect(params.epochs).toBe(100);
            expect(params.batchSize).toBe(32);
            expect(params.loggedAt).toBeDefined();
        });

        test('should create default context if none exists', () => {
            const params = ContextLogger.logTrainingParams({ lr: 0.01 });
            expect(params.lr).toBe(0.01);
            expect(ContextLogger.getCurrentContext()).not.toBeNull();
        });

        test('should merge with existing params', () => {
            ContextLogger.createContext({ params: { epochs: 50 } });
            ContextLogger.logTrainingParams({ batchSize: 16 });
            const context = ContextLogger.getCurrentContext();
            expect(context.params.epochs).toBe(50);
            expect(context.params.batchSize).toBe(16);
        });
    });

    describe('logTuningStep', () => {
        test('should log tuning step to current context', () => {
            ContextLogger.createContext({ modelId: 'model_a' });
            const step = ContextLogger.logTuningStep({
                stepName: 'hyperparameter_search',
                params: { n_estimators: 100 },
                metrics: { accuracy: 0.95 }
            });
            expect(step.stepName).toBe('hyperparameter_search');
            expect(step.params.n_estimators).toBe(100);
            expect(step.metrics.accuracy).toBe(0.95);
            expect(step.timestamp).toBeDefined();
        });

        test('should create default context if none exists', () => {
            const step = ContextLogger.logTuningStep({ stepName: 'test' });
            expect(step.stepName).toBe('test');
            expect(ContextLogger.getCurrentContext()).not.toBeNull();
        });

        test('should use default values for missing properties', () => {
            ContextLogger.createContext();
            const step = ContextLogger.logTuningStep({});
            expect(step.stepId).toBeDefined();
            expect(step.stepName).toBe('unnamed_step');
            expect(step.params).toEqual({});
            expect(step.metrics).toEqual({});
        });

        test('should accumulate multiple tuning steps', () => {
            ContextLogger.createContext();
            ContextLogger.logTuningStep({ stepName: 'step1' });
            ContextLogger.logTuningStep({ stepName: 'step2' });
            ContextLogger.logTuningStep({ stepName: 'step3' });
            const context = ContextLogger.getCurrentContext();
            expect(context.tuningSteps).toHaveLength(3);
        });
    });

    describe('Logging Methods', () => {
        test('debug should create log entry', () => {
            ContextLogger.setLogLevel('DEBUG');
            ContextLogger.createContext({ modelId: 'test' });
            ContextLogger.debug('debug message');
            const logs = ContextLogger.getLogs();
            expect(logs.length).toBeGreaterThan(0);
            expect(logs[logs.length - 1].level).toBe('DEBUG');
        });

        test('info should create log entry', () => {
            ContextLogger.createContext({ modelId: 'test' });
            ContextLogger.info('info message');
            const logs = ContextLogger.getLogs();
            expect(logs.length).toBeGreaterThan(0);
            expect(logs[logs.length - 1].level).toBe('INFO');
        });

        test('warn should create log entry', () => {
            ContextLogger.createContext({ modelId: 'test' });
            ContextLogger.warn('warn message');
            const logs = ContextLogger.getLogs();
            expect(logs.length).toBeGreaterThan(0);
            expect(logs[logs.length - 1].level).toBe('WARN');
        });

        test('error should create log entry', () => {
            ContextLogger.createContext({ modelId: 'test' });
            ContextLogger.error('error message');
            const logs = ContextLogger.getLogs();
            expect(logs.length).toBeGreaterThan(0);
            expect(logs[logs.length - 1].level).toBe('ERROR');
        });

        test('should respect log level filtering', () => {
            ContextLogger.setLogLevel('WARN');
            ContextLogger.debug('debug message');
            ContextLogger.info('info message');
            ContextLogger.warn('warn message');
            const logs = ContextLogger.getLogs({ level: 'DEBUG' });
            expect(logs).toHaveLength(0);
        });
    });

    describe('getLogs', () => {
        test('should return all logs without filters', () => {
            ContextLogger.createContext({ modelId: 'model_a' });
            ContextLogger.info('message 1');
            ContextLogger.info('message 2');
            const logs = ContextLogger.getLogs();
            expect(logs.length).toBeGreaterThanOrEqual(2);
        });

        test('should filter by modelId', () => {
            ContextLogger.createContext({ modelId: 'model_a' });
            ContextLogger.info('message for model_a');
            ContextLogger.createContext({ modelId: 'model_b' });
            ContextLogger.info('message for model_b');
            
            const logsA = ContextLogger.getLogs({ modelId: 'model_a' });
            const logsB = ContextLogger.getLogs({ modelId: 'model_b' });
            
            expect(logsA.every(l => l.context.modelId === 'model_a')).toBe(true);
            expect(logsB.every(l => l.context.modelId === 'model_b')).toBe(true);
        });

        test('should filter by runId', () => {
            ContextLogger.createContext({ modelId: 'm', runId: 'run_001' });
            ContextLogger.info('message 1');
            ContextLogger.createContext({ modelId: 'm', runId: 'run_002' });
            ContextLogger.info('message 2');
            
            const logs = ContextLogger.getLogs({ runId: 'run_001' });
            expect(logs.every(l => l.context.runId === 'run_001')).toBe(true);
        });

        test('should filter by modelType', () => {
            ContextLogger.createContext({ modelType: 'classification' });
            ContextLogger.info('classification log');
            ContextLogger.createContext({ modelType: 'regression' });
            ContextLogger.info('regression log');
            
            const logs = ContextLogger.getLogs({ modelType: 'classification' });
            expect(logs.every(l => l.context.modelType === 'classification')).toBe(true);
        });

        test('should filter by level', () => {
            ContextLogger.createContext();
            ContextLogger.info('info');
            ContextLogger.warn('warn');
            ContextLogger.error('error');
            
            const errorLogs = ContextLogger.getLogs({ level: 'ERROR' });
            expect(errorLogs.every(l => l.level === 'ERROR')).toBe(true);
        });

        test('should filter by time range', () => {
            ContextLogger.createContext();
            const startTime = new Date().toISOString();
            ContextLogger.info('message');
            const endTime = new Date().toISOString();
            
            const logs = ContextLogger.getLogs({ startTime, endTime });
            expect(logs.length).toBeGreaterThan(0);
        });

        test('should limit results', () => {
            ContextLogger.createContext();
            for (let i = 0; i < 10; i++) {
                ContextLogger.info(`message ${i}`);
            }
            const logs = ContextLogger.getLogs({ limit: 5 });
            expect(logs.length).toBe(5);
        });
    });

    describe('getLogsByModelId', () => {
        test('should return logs filtered by modelId', () => {
            ContextLogger.createContext({ modelId: 'model_a' });
            ContextLogger.info('message');
            const logs = ContextLogger.getLogsByModelId('model_a');
            expect(logs.every(l => l.context.modelId === 'model_a')).toBe(true);
        });
    });

    describe('getLogsByRunId', () => {
        test('should return logs filtered by runId', () => {
            ContextLogger.createContext({ runId: 'run_001' });
            ContextLogger.info('message');
            const logs = ContextLogger.getLogsByRunId('run_001');
            expect(logs.every(l => l.context.runId === 'run_001')).toBe(true);
        });
    });

    describe('getContextHistory', () => {
        test('should return context history for modelId', () => {
            ContextLogger.createContext({ modelId: 'model_a', runId: 'run_001' });
            ContextLogger.info('message 1');
            ContextLogger.info('message 2');
            
            const history = ContextLogger.getContextHistory('model_a');
            expect(history.modelId).toBe('model_a');
            expect(history.runs).toBeDefined();
            expect(history.totalSteps).toBeGreaterThan(0);
        });

        test('should handle model with no logs', () => {
            const history = ContextLogger.getContextHistory('non_existent');
            expect(history.modelId).toBe('non_existent');
            expect(history.runs).toEqual([]);
            expect(history.totalSteps).toBe(0);
        });
    });

    describe('exportLogs', () => {
        test('should export logs as JSON', () => {
            ContextLogger.createContext();
            ContextLogger.info('test message');
            const exported = ContextLogger.exportLogs('json');
            const parsed = JSON.parse(exported);
            expect(Array.isArray(parsed)).toBe(true);
        });

        test('should export logs as CSV', () => {
            ContextLogger.createContext({ modelId: 'test' });
            ContextLogger.info('test message');
            const exported = ContextLogger.exportLogs('csv');
            expect(exported).toContain('id,timestamp,level');
        });

        test('should return null for unsupported format', () => {
            const exported = ContextLogger.exportLogs('xml');
            expect(exported).toBeNull();
        });
    });

    describe('clearLogs', () => {
        test('should clear all logs', () => {
            ContextLogger.createContext();
            ContextLogger.info('message 1');
            ContextLogger.info('message 2');
            ContextLogger.clearLogs();
            const logs = ContextLogger.getLogs();
            expect(logs.length).toBe(1);
        });
    });

    describe('getStats', () => {
        test('should return stats object', () => {
            ContextLogger.createContext({ modelId: 'test' });
            const stats = ContextLogger.getStats();
            expect(stats.totalLogs).toBeDefined();
            expect(stats.currentContext).toBeDefined();
            expect(stats.logLevel).toBeDefined();
            expect(stats.memoryUsage).toBeDefined();
        });

        test('should show null currentContext when no context', () => {
            ContextLogger.clearContext();
            const stats = ContextLogger.getStats();
            expect(stats.currentContext).toBeNull();
        });

        test('should include tuning steps count', () => {
            ContextLogger.createContext();
            ContextLogger.logTuningStep({ stepName: 'step1' });
            ContextLogger.logTuningStep({ stepName: 'step2' });
            const stats = ContextLogger.getStats();
            expect(stats.currentContext.tuningStepsCount).toBe(2);
        });
    });

    describe('Integration Tests', () => {
        test('should track complete model training workflow', () => {
            const context = ContextLogger.createContext({
                modelId: 'model_a',
                runId: 'run_001',
                modelType: 'classification'
            });
            
            ContextLogger.logTrainingParams({
                algorithm: 'RandomForest',
                n_estimators: 100,
                max_depth: 10
            });
            
            ContextLogger.logTuningStep({
                stepName: 'grid_search',
                params: { n_estimators: [50, 100, 200] },
                metrics: { best_score: 0.95 }
            });
            
            ContextLogger.logTuningStep({
                stepName: 'final_training',
                params: { n_estimators: 100 },
                metrics: { accuracy: 0.96, f1: 0.94 }
            });
            
            const currentContext = ContextLogger.getCurrentContext();
            expect(currentContext.params.algorithm).toBe('RandomForest');
            expect(currentContext.tuningSteps).toHaveLength(2);
            
            const logs = ContextLogger.getLogsByModelId('model_a');
            expect(logs.length).toBeGreaterThan(0);
            
            const history = ContextLogger.getContextHistory('model_a');
            expect(history.totalSteps).toBeGreaterThan(0);
        });

        test('should filter logs by model type', () => {
            ContextLogger.createContext({ modelId: 'm1', modelType: 'classification' });
            ContextLogger.info('classification log');
            ContextLogger.createContext({ modelId: 'm2', modelType: 'regression' });
            ContextLogger.info('regression log');
            
            const classLogs = ContextLogger.getLogs({ modelType: 'classification' });
            const regLogs = ContextLogger.getLogs({ modelType: 'regression' });
            
            expect(classLogs.length).toBeGreaterThan(0);
            expect(regLogs.length).toBeGreaterThan(0);
        });
    });
});
