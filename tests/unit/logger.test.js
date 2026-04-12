import { Logger, LogLevel } from '../../logger/logger.js';

describe('Logger', () => {
  let logger;

  beforeEach(() => {
    logger = new Logger();
  });

  afterEach(() => {
    logger.clearLogs();
    logger.clearContext();
  });

  describe('Context Management', () => {
    test('should set and get context correctly', () => {
      logger.setContext('modelId', 'model_a');
      expect(logger.getContext().modelId).toBe('model_a');
    });

    test('should remove context key correctly', () => {
      logger.setContext('modelId', 'model_a');
      logger.setContext('runId', 'run_123');
      logger.removeContext('modelId');
      expect(logger.getContext().modelId).toBeUndefined();
      expect(logger.getContext().runId).toBe('run_123');
    });

    test('should clear all context', () => {
      logger.setContext('modelId', 'model_a');
      logger.setContext('runId', 'run_123');
      logger.clearContext();
      expect(logger.getContext()).toEqual({});
    });
  });

  describe('Logging', () => {
    test('should log message with correct level', () => {
      const entry = logger.info('Test message');
      expect(entry.level).toBe(LogLevel.INFO);
      expect(entry.message).toBe('Test message');
      expect(entry.timestamp).toBeDefined();
    });

    test('should log debug level message', () => {
      const entry = logger.debug('Debug message');
      expect(entry.level).toBe(LogLevel.DEBUG);
    });

    test('should log warn level message', () => {
      const entry = logger.warn('Warn message');
      expect(entry.level).toBe(LogLevel.WARN);
    });

    test('should log error level message', () => {
      const entry = logger.error('Error message');
      expect(entry.level).toBe(LogLevel.ERROR);
    });

    test('should include metadata in log entry', () => {
      const metadata = { epoch: 10, loss: 0.05 };
      const entry = logger.info('Training step', metadata);
      expect(entry.metadata).toEqual(metadata);
    });

    test('should include context in log entry', () => {
      logger.setContext('modelId', 'model_a');
      const entry = logger.info('Training started');
      expect(entry.context.modelId).toBe('model_a');
    });

    test('should get all logs', () => {
      logger.info('Message 1');
      logger.info('Message 2');
      expect(logger.getLogs().length).toBe(2);
    });

    test('should clear all logs', () => {
      logger.info('Message 1');
      logger.clearLogs();
      expect(logger.getLogs().length).toBe(0);
    });
  });

  describe('Filtering', () => {
    beforeEach(() => {
      logger.setContext('modelId', 'model_a');
      logger.info('Model A training');
      logger.clearContext();
      
      logger.setContext('modelId', 'model_b');
      logger.info('Model B training');
      logger.clearContext();
      
      logger.setContext('runId', 'run_123');
      logger.info('Run 123 execution');
      logger.clearContext();
    });

    test('should filter logs by modelId', () => {
      const modelALogs = logger.filterByModelId('model_a');
      expect(modelALogs.length).toBe(1);
      expect(modelALogs[0].message).toBe('Model A training');
    });

    test('should filter logs by runId', () => {
      const runLogs = logger.filterByRunId('run_123');
      expect(runLogs.length).toBe(1);
      expect(runLogs[0].message).toBe('Run 123 execution');
    });

    test('should filter logs by custom context key', () => {
      logger.setContext('phase', 'evaluation');
      logger.info('Evaluation step');
      const evalLogs = logger.filterByContext('phase', 'evaluation');
      expect(evalLogs.length).toBe(1);
    });

    test('should return empty array when no matches found', () => {
      const logs = logger.filterByModelId('nonexistent');
      expect(logs).toEqual([]);
    });
  });

  describe('Training Context Recording', () => {
    test('should record training parameters with context', () => {
      const params = {
        modelType: 'Logistic Regression',
        hyperparameters: { C: 1.0, penalty: 'l2' },
        datasetSize: 10000
      };
      
      logger.recordTrainingParams('model_a', params);
      const logs = logger.filterByModelId('model_a');
      
      expect(logs.length).toBe(1);
      expect(logs[0].context.phase).toBe('training');
      expect(logs[0].metadata.modelType).toBe('Logistic Regression');
      expect(logs[0].metadata.datasetSize).toBe(10000);
    });

    test('should record tuning step with metrics', () => {
      const params = { learning_rate: 0.01 };
      const metrics = { accuracy: 0.85, loss: 0.3 };
      
      logger.recordTuningStep('model_a', 1, params, metrics);
      const logs = logger.filterByModelId('model_a');
      
      expect(logs.length).toBe(1);
      expect(logs[0].context.phase).toBe('tuning');
      expect(logs[0].metadata.step).toBe(1);
      expect(logs[0].metadata.metrics.accuracy).toBe(0.85);
    });

    test('should record evaluation with all metrics', () => {
      const metrics = {
        accuracy: 0.92,
        f1: 0.91,
        roc_auc: 0.94
      };
      
      logger.recordEvaluation('model_a', metrics);
      const logs = logger.filterByModelId('model_a');
      
      expect(logs.length).toBe(1);
      expect(logs[0].context.phase).toBe('evaluation');
      expect(logs[0].metadata.accuracy).toBe(0.92);
      expect(logs[0].metadata.f1).toBe(0.91);
      expect(logs[0].metadata.roc_auc).toBe(0.94);
    });
  });

  describe('Integration Scenarios', () => {
    test('train --model A should have logs with modelId and training params', () => {
      const params = {
        modelType: 'Linear Regression',
        hyperparameters: { fit_intercept: true },
        datasetSize: 5000
      };
      
      logger.recordTrainingParams('model_a', params);
      logger.recordTuningStep('model_a', 1, { alpha: 0.1 }, { accuracy: 0.82 });
      logger.recordTuningStep('model_a', 2, { alpha: 0.01 }, { accuracy: 0.85 });
      logger.recordEvaluation('model_a', { accuracy: 0.85, f1: 0.84, roc_auc: 0.87 });

      const modelALogs = logger.filterByModelId('model_a');
      expect(modelALogs.length).toBe(4);
      
      const trainingLog = modelALogs.find(l => l.context.phase === 'training');
      expect(trainingLog).toBeDefined();
      expect(trainingLog.metadata.datasetSize).toBe(5000);
      
      const tuningLogs = modelALogs.filter(l => l.context.phase === 'tuning');
      expect(tuningLogs.length).toBe(2);
      
      const evalLog = modelALogs.find(l => l.context.phase === 'evaluation');
      expect(evalLog).toBeDefined();
      expect(evalLog.metadata.accuracy).toBe(0.85);
    });
  });
});
