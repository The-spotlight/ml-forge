/**
 * @jest-environment jsdom
 */

const { Logger } = require('../../logger/logger.js');

describe('Logger', () => {
  let consoleSpy;

  beforeEach(() => {
    consoleSpy = {
      debug: jest.spyOn(console, 'debug').mockImplementation(),
      info: jest.spyOn(console, 'info').mockImplementation(),
      warn: jest.spyOn(console, 'warn').mockImplementation(),
      error: jest.spyOn(console, 'error').mockImplementation(),
      log: jest.spyOn(console, 'log').mockImplementation()
    };
    Logger.clearLogs();
    Logger.configure({ level: 'DEBUG', enableConsoleOutput: true });
  });

  afterEach(() => {
    Object.values(consoleSpy).forEach(spy => spy.mockRestore());
    jest.clearAllMocks();
  });

  describe('Module exports', () => {
    test('should export Logger object', () => {
      expect(Logger).toBeDefined();
      expect(typeof Logger).toBe('object');
    });

    test('should have all required methods', () => {
      expect(typeof Logger.debug).toBe('function');
      expect(typeof Logger.info).toBe('function');
      expect(typeof Logger.warn).toBe('function');
      expect(typeof Logger.error).toBe('function');
      expect(typeof Logger.log).toBe('function');
      expect(typeof Logger.createContextLogger).toBe('function');
      expect(typeof Logger.setContext).toBe('function');
      expect(typeof Logger.getContext).toBe('function');
      expect(typeof Logger.filterLogs).toBe('function');
      expect(typeof Logger.logTrainingStart).toBe('function');
      expect(typeof Logger.logTrainingEnd).toBe('function');
      expect(typeof Logger.logTuningStep).toBe('function');
      expect(typeof Logger.logEvaluation).toBe('function');
      expect(typeof Logger.getLogsByModel).toBe('function');
      expect(typeof Logger.getLogsByRun).toBe('function');
      expect(typeof Logger.exportLogs).toBe('function');
      expect(typeof Logger.configure).toBe('function');
      expect(typeof Logger.getStats).toBe('function');
    });

    test('should have LOG_LEVELS constant', () => {
      expect(Logger.LOG_LEVELS).toEqual({
        DEBUG: 0,
        INFO: 1,
        WARN: 2,
        ERROR: 3
      });
    });
  });

  describe('Basic logging', () => {
    test('should log debug message', () => {
      Logger.debug('Test debug message');
      expect(consoleSpy.debug).toHaveBeenCalled();
    });

    test('should log info message', () => {
      Logger.info('Test info message');
      expect(consoleSpy.info).toHaveBeenCalled();
    });

    test('should log warn message', () => {
      Logger.warn('Test warn message');
      expect(consoleSpy.warn).toHaveBeenCalled();
    });

    test('should log error message', () => {
      Logger.error('Test error message');
      expect(consoleSpy.error).toHaveBeenCalled();
    });

    test('should include context in log entry', () => {
      const context = { modelId: 'test-model', runId: 'run-123' };
      const entry = Logger.info('Test message', context);
      
      expect(entry.context).toEqual(context);
    });

    test('should generate unique IDs for each entry', () => {
      const entry1 = Logger.info('Message 1');
      const entry2 = Logger.info('Message 2');
      
      expect(entry1.id).not.toBe(entry2.id);
    });

    test('should include timestamp', () => {
      const before = Date.now();
      const entry = Logger.info('Test');
      const after = Date.now();
      const entryTime = new Date(entry.timestamp).getTime();
      
      expect(entryTime).toBeGreaterThanOrEqual(before);
      expect(entryTime).toBeLessThanOrEqual(after);
    });
  });

  describe('Log level filtering', () => {
    test('should not log DEBUG when level is INFO', () => {
      Logger.configure({ level: 'INFO' });
      Logger.debug('Debug message');
      
      expect(consoleSpy.debug).not.toHaveBeenCalled();
    });

    test('should log INFO when level is INFO', () => {
      Logger.configure({ level: 'INFO' });
      Logger.info('Info message');
      
      expect(consoleSpy.info).toHaveBeenCalled();
    });

    test('should not log INFO when level is WARN', () => {
      Logger.configure({ level: 'WARN' });
      Logger.info('Info message');
      
      expect(consoleSpy.info).not.toHaveBeenCalled();
    });

    test('should log WARN when level is WARN', () => {
      Logger.configure({ level: 'WARN' });
      Logger.warn('Warn message');
      
      expect(consoleSpy.warn).toHaveBeenCalled();
    });

    test('should log ERROR when level is ERROR', () => {
      Logger.configure({ level: 'ERROR' });
      Logger.error('Error message');
      
      expect(consoleSpy.error).toHaveBeenCalled();
    });
  });

  describe('Context management', () => {
    test('should set and get context', () => {
      Logger.setContext('test-key', { value: 'test' });
      const ctx = Logger.getContext('test-key');
      
      expect(ctx).toEqual({ value: 'test' });
    });

    test('should return undefined for non-existent context', () => {
      const ctx = Logger.getContext('non-existent');
      expect(ctx).toBeUndefined();
    });

    test('should remove context', () => {
      Logger.setContext('to-remove', { value: 123 });
      Logger.removeContext('to-remove');
      
      expect(Logger.getContext('to-remove')).toBeUndefined();
    });

    test('should clear all context', () => {
      Logger.setContext('key1', { value: 1 });
      Logger.setContext('key2', { value: 2 });
      Logger.clearContext();
      
      expect(Logger.getContext('key1')).toBeUndefined();
      expect(Logger.getContext('key2')).toBeUndefined();
    });

    test('should get all context', () => {
      Logger.clearContext();
      Logger.setContext('key1', { value: 1 });
      Logger.setContext('key2', { value: 2 });
      
      const all = Logger.getAllContext();
      expect(Object.keys(all).length).toBe(2);
    });
  });

  describe('Context logger', () => {
    test('should create context logger with base context', () => {
      const ctxLogger = Logger.createContextLogger({ modelId: 'model-A' });
      
      expect(typeof ctxLogger.info).toBe('function');
      expect(typeof ctxLogger.debug).toBe('function');
      expect(typeof ctxLogger.warn).toBe('function');
      expect(typeof ctxLogger.error).toBe('function');
    });

    test('should log with base context', () => {
      const ctxLogger = Logger.createContextLogger({ modelId: 'model-A' });
      const entry = ctxLogger.info('Test message');
      
      expect(entry.context.modelId).toBe('model-A');
    });

    test('should merge additional context', () => {
      const ctxLogger = Logger.createContextLogger({ modelId: 'model-A' });
      const entry = ctxLogger.info('Test', { runId: 'run-123' });
      
      expect(entry.context.modelId).toBe('model-A');
      expect(entry.context.runId).toBe('run-123');
    });

    test('should create nested context logger', () => {
      const ctxLogger = Logger.createContextLogger({ modelId: 'model-A' });
      const nestedLogger = ctxLogger.withContext({ phase: 'training' });
      
      expect(nestedLogger.getContext()).toEqual({ modelId: 'model-A', phase: 'training' });
    });
  });

  describe('Training lifecycle logging', () => {
    test('should log training start', () => {
      const entry = Logger.logTrainingStart('model-A', { epochs: 100, lr: 0.01 });
      
      expect(entry.level).toBe('INFO');
      expect(entry.context.modelId).toBe('model-A');
      expect(entry.context.phase).toBe('training');
      expect(entry.context.event).toBe('start');
      expect(entry.context.params).toEqual({ epochs: 100, lr: 0.01 });
      expect(entry.context.runId).toBeDefined();
    });

    test('should log training end', () => {
      Logger.logTrainingStart('model-A', {});
      const entry = Logger.logTrainingEnd('model-A', { accuracy: 0.95 });
      
      expect(entry.context.modelId).toBe('model-A');
      expect(entry.context.phase).toBe('training');
      expect(entry.context.event).toBe('end');
      expect(entry.context.metrics).toEqual({ accuracy: 0.95 });
      expect(entry.context.duration).toBeDefined();
    });

    test('should log tuning step', () => {
      Logger.logTrainingStart('model-A', {});
      const entry = Logger.logTuningStep('model-A', 1, { lr: 0.01 }, 0.85);
      
      expect(entry.context.modelId).toBe('model-A');
      expect(entry.context.phase).toBe('tuning');
      expect(entry.context.step).toBe(1);
      expect(entry.context.params).toEqual({ lr: 0.01 });
      expect(entry.context.score).toBe(0.85);
    });

    test('should log evaluation', () => {
      Logger.logTrainingStart('model-A', {});
      const entry = Logger.logEvaluation('model-A', { accuracy: 0.92, f1: 0.90 });
      
      expect(entry.context.modelId).toBe('model-A');
      expect(entry.context.phase).toBe('evaluation');
      expect(entry.context.metrics).toEqual({ accuracy: 0.92, f1: 0.90 });
    });
  });

  describe('Log filtering', () => {
    beforeEach(() => {
      Logger.info('Message 1', { modelId: 'model-A', runId: 'run-1', phase: 'training' });
      Logger.info('Message 2', { modelId: 'model-B', runId: 'run-2', phase: 'tuning' });
      Logger.warn('Message 3', { modelId: 'model-A', runId: 'run-3', phase: 'evaluation' });
      Logger.error('Message 4', { modelId: 'model-C', runId: 'run-1', phase: 'training' });
    });

    test('should filter by level', () => {
      const logs = Logger.filterLogs({ level: 'ERROR' });
      expect(logs.length).toBe(1);
      expect(logs[0].message).toBe('Message 4');
    });

    test('should filter by modelId', () => {
      const logs = Logger.filterLogs({ modelId: 'model-A' });
      expect(logs.length).toBe(2);
    });

    test('should filter by runId', () => {
      const logs = Logger.filterLogs({ runId: 'run-1' });
      expect(logs.length).toBe(2);
    });

    test('should filter by context', () => {
      const logs = Logger.filterLogs({ contextFilter: { phase: 'training' } });
      expect(logs.length).toBe(2);
    });

    test('should filter by message content', () => {
      const logs = Logger.filterLogs({ messageContains: 'Message 2' });
      expect(logs.length).toBe(1);
    });

    test('should combine multiple filters', () => {
      const logs = Logger.filterLogs({ modelId: 'model-A', level: 'WARN' });
      expect(logs.length).toBe(1);
      expect(logs[0].message).toBe('Message 3');
    });

    test('getLogsByModel should return model-specific logs', () => {
      const logs = Logger.getLogsByModel('model-B');
      expect(logs.length).toBe(1);
      expect(logs[0].context.modelId).toBe('model-B');
    });

    test('getLogsByRun should return run-specific logs', () => {
      const logs = Logger.getLogsByRun('run-2');
      expect(logs.length).toBe(1);
      expect(logs[0].context.runId).toBe('run-2');
    });

    test('getTrainingLogs should return training phase logs', () => {
      const logs = Logger.getTrainingLogs('model-A');
      expect(logs.length).toBe(1);
      expect(logs[0].context.phase).toBe('training');
    });

    test('getTuningLogs should return tuning phase logs', () => {
      const logs = Logger.getTuningLogs('model-B');
      expect(logs.length).toBe(1);
      expect(logs[0].context.phase).toBe('tuning');
    });
  });

  describe('Log export', () => {
    beforeEach(() => {
      Logger.info('Test message', { modelId: 'model-A', phase: 'training' });
    });

    test('should export logs as JSON', () => {
      const json = Logger.exportLogs('json');
      const parsed = JSON.parse(json);
      
      expect(Array.isArray(parsed)).toBe(true);
      expect(parsed.length).toBe(1);
      expect(parsed[0].message).toBe('Test message');
    });

    test('should export logs as CSV', () => {
      const csv = Logger.exportLogs('csv');
      const lines = csv.split('\n');
      
      expect(lines[0]).toBe('timestamp,level,message,modelId,runId,phase');
      expect(lines.length).toBe(2);
    });

    test('should export empty array for no logs', () => {
      Logger.clearLogs();
      const json = Logger.exportLogs('json');
      
      expect(JSON.parse(json)).toEqual([]);
    });

    test('should throw error for unsupported format', () => {
      expect(() => {
        Logger.exportLogs('xml');
      }).toThrow('Unsupported export format: xml');
    });

    test('should export filtered logs', () => {
      Logger.info('Another message', { modelId: 'model-B' });
      const json = Logger.exportLogs('json', { modelId: 'model-A' });
      const parsed = JSON.parse(json);
      
      expect(parsed.length).toBe(1);
    });
  });

  describe('Configuration', () => {
    test('should update configuration', () => {
      const config = Logger.configure({ level: 'WARN', enableConsoleOutput: false });
      
      expect(config.level).toBe('WARN');
      expect(config.enableConsoleOutput).toBe(false);
    });

    test('should get current configuration', () => {
      Logger.configure({ level: 'ERROR' });
      const config = Logger.getConfig();
      
      expect(config.level).toBe('ERROR');
    });

    test('should preserve existing config values', () => {
      Logger.configure({ level: 'WARN' });
      Logger.configure({ enableConsoleOutput: false });
      
      const config = Logger.getConfig();
      expect(config.level).toBe('WARN');
      expect(config.enableConsoleOutput).toBe(false);
    });

    test('should disable console output', () => {
      Logger.configure({ enableConsoleOutput: false });
      Logger.info('Should not appear');
      
      expect(consoleSpy.info).not.toHaveBeenCalled();
    });
  });

  describe('Statistics', () => {
    beforeEach(() => {
      Logger.clearLogs();
    });

    test('should return stats for empty logs', () => {
      const stats = Logger.getStats();
      
      expect(stats.totalEntries).toBe(0);
      expect(stats.byLevel).toEqual({});
      expect(stats.byModel).toEqual({});
      expect(stats.byPhase).toEqual({});
    });

    test('should calculate stats correctly', () => {
      Logger.info('Info 1', { modelId: 'A', phase: 'training' });
      Logger.info('Info 2', { modelId: 'A', phase: 'tuning' });
      Logger.warn('Warn 1', { modelId: 'B', phase: 'training' });
      
      const stats = Logger.getStats();
      
      expect(stats.totalEntries).toBe(3);
      expect(stats.byLevel.INFO).toBe(2);
      expect(stats.byLevel.WARN).toBe(1);
      expect(stats.byModel.A).toBe(2);
      expect(stats.byModel.B).toBe(1);
      expect(stats.byPhase.training).toBe(2);
      expect(stats.byPhase.tuning).toBe(1);
    });
  });

  describe('Clear logs', () => {
    test('should clear all logs', () => {
      Logger.info('Message 1');
      Logger.info('Message 2');
      
      Logger.clearLogs();
      const logs = Logger.filterLogs({});
      
      expect(logs.length).toBe(0);
    });
  });

  describe('Edge cases', () => {
    test('should handle empty context', () => {
      const entry = Logger.info('No context');
      expect(entry.context).toEqual({});
    });

    test('should handle null/undefined context values', () => {
      const entry = Logger.info('Test', { nullValue: null, undefinedValue: undefined });
      expect(entry.context.nullValue).toBeNull();
      expect(entry.context.undefinedValue).toBeUndefined();
    });

    test('should handle nested objects in context', () => {
      const nested = { params: { lr: 0.01, layers: [64, 128, 64] } };
      const entry = Logger.info('Nested', nested);
      expect(entry.context.params.layers).toEqual([64, 128, 64]);
    });

    test('should handle training end without start', () => {
      const entry = Logger.logTrainingEnd('orphan-model', { accuracy: 0.9 });
      expect(entry.context.modelId).toBe('orphan-model');
      expect(entry.context.runId).toBeDefined();
    });

    test('should handle log level DEBUG', () => {
      Logger.configure({ level: 'DEBUG' });
      const entry = Logger.debug('Debug test');
      expect(entry).toBeDefined();
      expect(entry.level).toBe('DEBUG');
    });

    test('should handle log level WARN', () => {
      Logger.configure({ level: 'WARN' });
      const entry = Logger.warn('Warn test');
      expect(entry).toBeDefined();
      expect(entry.level).toBe('WARN');
    });

    test('should handle log level ERROR', () => {
      Logger.configure({ level: 'ERROR' });
      const entry = Logger.error('Error test');
      expect(entry).toBeDefined();
      expect(entry.level).toBe('ERROR');
    });

    test('should handle unknown log level gracefully', () => {
      Logger.configure({ level: 'DEBUG' });
      const entry = Logger.log('UNKNOWN', 'Custom level message');
      expect(entry).toBeDefined();
      expect(entry.level).toBe('UNKNOWN');
    });

    test('should handle filter by startTime', () => {
      const startTime = new Date(Date.now() - 1000).toISOString();
      Logger.info('Recent message', { modelId: 'recent' });
      const logs = Logger.filterLogs({ startTime });
      expect(logs.length).toBeGreaterThan(0);
    });

    test('should handle filter by endTime', () => {
      const endTime = new Date(Date.now() + 1000).toISOString();
      Logger.info('Old message', { modelId: 'old' });
      const logs = Logger.filterLogs({ endTime });
      expect(logs.length).toBeGreaterThan(0);
    });

    test('should handle filter with no matches', () => {
      const logs = Logger.filterLogs({ modelId: 'non-existent-model-xyz' });
      expect(logs.length).toBe(0);
    });

    test('should handle empty CSV export', () => {
      Logger.clearLogs();
      const csv = Logger.exportLogs('csv');
      expect(csv).toBe('');
    });

    test('should handle localStorage when available', () => {
      const mockSetItem = jest.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {});
      const mockGetItem = jest.spyOn(Storage.prototype, 'getItem').mockReturnValue('[]');
      
      Logger.configure({ enableStorage: true });
      Logger.info('Storage test');
      
      expect(mockSetItem).toHaveBeenCalled();
      
      mockSetItem.mockRestore();
      mockGetItem.mockRestore();
    });

    test('should handle localStorage errors gracefully', () => {
      const mockSetItem = jest.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {
        throw new Error('Storage full');
      });
      const mockWarn = jest.spyOn(console, 'warn').mockImplementation();
      
      Logger.configure({ enableStorage: true });
      Logger.info('Storage error test');
      
      expect(mockWarn).toHaveBeenCalled();
      
      mockSetItem.mockRestore();
      mockWarn.mockRestore();
    });

    test('should clear logs from localStorage', () => {
      const mockRemoveItem = jest.spyOn(Storage.prototype, 'removeItem').mockImplementation(() => {});
      
      Logger.configure({ enableStorage: true });
      Logger.clearLogs();
      
      expect(mockRemoveItem).toHaveBeenCalledWith('mlforge_logs');
      
      mockRemoveItem.mockRestore();
    });

    test('should handle console output for each level', () => {
      Logger.configure({ level: 'DEBUG', enableConsoleOutput: true });
      
      Logger.debug('Debug output');
      expect(consoleSpy.debug).toHaveBeenCalled();
      
      Logger.info('Info output');
      expect(consoleSpy.info).toHaveBeenCalled();
      
      Logger.warn('Warn output');
      expect(consoleSpy.warn).toHaveBeenCalled();
      
      Logger.error('Error output');
      expect(consoleSpy.error).toHaveBeenCalled();
    });

    test('should handle default console log for unknown level', () => {
      Logger.configure({ level: 'DEBUG', enableConsoleOutput: true });
      Logger.log('UNKNOWN', 'Unknown level message');
      expect(consoleSpy.log).toHaveBeenCalled();
    });

    test('should handle max log entries limit', () => {
      Logger.configure({ maxLogEntries: 5 });
      Logger.clearLogs();
      
      for (let i = 0; i < 10; i++) {
        Logger.info(`Message ${i}`);
      }
      
      const logs = Logger.filterLogs({});
      expect(logs.length).toBe(5);
    });

    test('should handle training context storage', () => {
      Logger.clearContext();
      Logger.logTrainingStart('test-model', { epochs: 10 });
      
      const ctx = Logger.getContext('training:test-model');
      expect(ctx).toBeDefined();
      expect(ctx.params).toEqual({ epochs: 10 });
    });

    test('should handle training context removal on end', () => {
      Logger.logTrainingStart('remove-model', {});
      Logger.logTrainingEnd('remove-model', {});
      
      const ctx = Logger.getContext('training:remove-model');
      expect(ctx).toBeUndefined();
    });

    test('should handle config level undefined', () => {
      Logger.configure({ level: 'CUSTOM_LEVEL' });
      const entry = Logger.info('Test with custom config level');
      expect(entry).toBeDefined();
    });

    test('should handle log entries without context', () => {
      Logger.clearLogs();
      Logger.info('No context message');
      
      const logs = Logger.filterLogs({ modelId: 'test' });
      expect(logs.length).toBe(0);
    });

    test('should handle filter with contextFilter on entry without context', () => {
      Logger.clearLogs();
      Logger.info('Message without context');
      
      const logs = Logger.filterLogs({ contextFilter: { phase: 'training' } });
      expect(logs.length).toBe(0);
    });

    test('should handle endTime filter excluding all logs', () => {
      Logger.clearLogs();
      const pastTime = new Date(Date.now() - 10000).toISOString();
      Logger.info('Future message');
      
      const logs = Logger.filterLogs({ endTime: pastTime });
      expect(logs.length).toBe(0);
    });

    test('should handle startTime filter excluding all logs', () => {
      Logger.clearLogs();
      const futureTime = new Date(Date.now() + 10000).toISOString();
      Logger.info('Past message');
      
      const logs = Logger.filterLogs({ startTime: futureTime });
      expect(logs.length).toBe(0);
    });

    test('should handle empty context object', () => {
      const entry = Logger.info('Empty context', {});
      expect(entry.context).toEqual({});
    });

    test('should handle context with only undefined values', () => {
      const entry = Logger.info('Undefined context', { a: undefined, b: undefined });
      expect(entry.context.a).toBeUndefined();
      expect(entry.context.b).toBeUndefined();
    });

    test('should handle multiple context filters', () => {
      Logger.clearLogs();
      Logger.info('Message', { modelId: 'A', phase: 'training', runId: 'run-1' });
      Logger.info('Message', { modelId: 'A', phase: 'tuning', runId: 'run-1' });
      
      const logs = Logger.filterLogs({ 
        modelId: 'A', 
        contextFilter: { phase: 'training' } 
      });
      expect(logs.length).toBe(1);
    });

    test('should handle getTuningLogs with no tuning logs', () => {
      Logger.clearLogs();
      Logger.info('Training only', { modelId: 'no-tuning', phase: 'training' });
      
      const logs = Logger.getTuningLogs('no-tuning');
      expect(logs.length).toBe(0);
    });

    test('should handle getTrainingLogs with no training logs', () => {
      Logger.clearLogs();
      Logger.info('Tuning only', { modelId: 'no-training', phase: 'tuning' });
      
      const logs = Logger.getTrainingLogs('no-training');
      expect(logs.length).toBe(0);
    });

    test('should handle getLogsByRun with no matching logs', () => {
      Logger.clearLogs();
      Logger.info('Some message', { runId: 'run-a' });
      
      const logs = Logger.getLogsByRun('non-existent-run');
      expect(logs.length).toBe(0);
    });

    test('should handle getLogsByModel with no matching logs', () => {
      Logger.clearLogs();
      Logger.info('Some message', { modelId: 'model-x' });
      
      const logs = Logger.getLogsByModel('non-existent-model');
      expect(logs.length).toBe(0);
    });

    test('should handle stats with logs having no modelId or phase', () => {
      Logger.clearLogs();
      Logger.info('Plain message');
      Logger.warn('Another plain message');
      
      const stats = Logger.getStats();
      expect(stats.totalEntries).toBe(2);
      expect(Object.keys(stats.byModel).length).toBe(0);
      expect(Object.keys(stats.byPhase).length).toBe(0);
    });

    test('should handle export with special characters in message', () => {
      Logger.clearLogs();
      Logger.info('Message with "quotes" and, commas', { modelId: 'test' });
      
      const csv = Logger.exportLogs('csv');
      expect(csv).toContain('""quotes""');
    });

    test('should handle configure with partial options', () => {
      const initialConfig = Logger.getConfig();
      Logger.configure({ maxLogEntries: 500 });
      
      const newConfig = Logger.getConfig();
      expect(newConfig.maxLogEntries).toBe(500);
      expect(newConfig.level).toBe(initialConfig.level);
    });

    test('should handle logTuningStep without training context', () => {
      Logger.clearContext();
      const entry = Logger.logTuningStep('no-ctx-model', 1, { lr: 0.01 }, 0.85);
      
      expect(entry.context.modelId).toBe('no-ctx-model');
      expect(entry.context.runId).toBeDefined();
    });

    test('should handle logEvaluation without training context', () => {
      Logger.clearContext();
      const entry = Logger.logEvaluation('no-ctx-model', { accuracy: 0.9 });
      
      expect(entry.context.modelId).toBe('no-ctx-model');
      expect(entry.context.runId).toBeDefined();
    });

    test('should handle multiple training sessions for same model', () => {
      Logger.clearContext();
      Logger.logTrainingStart('multi-session', { epochs: 10 });
      Logger.logTrainingEnd('multi-session', { accuracy: 0.8 });
      Logger.logTrainingStart('multi-session', { epochs: 20 });
      Logger.logTrainingEnd('multi-session', { accuracy: 0.9 });
      
      const logs = Logger.getTrainingLogs('multi-session');
      expect(logs.length).toBe(4);
    });

    test('should handle createContextLogger with empty base context', () => {
      const ctxLogger = Logger.createContextLogger();
      const entry = ctxLogger.info('Test');
      
      expect(entry).toBeDefined();
      expect(entry.context).toEqual({});
    });

    test('should handle nested context loggers', () => {
      const logger1 = Logger.createContextLogger({ level: 1 });
      const logger2 = logger1.withContext({ level: 2 });
      const logger3 = logger2.withContext({ level: 3 });
      
      const entry = logger3.info('Deep nested');
      expect(entry.context).toEqual({ level: 3 });
    });

    test('should handle filterLogs with empty criteria', () => {
      Logger.clearLogs();
      Logger.info('Message 1');
      Logger.info('Message 2');
      
      const logs = Logger.filterLogs({});
      expect(logs.length).toBe(2);
    });

    test('should handle messageContains filter with no matches', () => {
      Logger.clearLogs();
      Logger.info('Hello world');
      
      const logs = Logger.filterLogs({ messageContains: 'xyz' });
      expect(logs.length).toBe(0);
    });

    test('should handle messageContains filter with matches', () => {
      Logger.clearLogs();
      Logger.info('Hello world');
      Logger.info('Goodbye world');
      
      const logs = Logger.filterLogs({ messageContains: 'Hello' });
      expect(logs.length).toBe(1);
    });

    test('should handle level filter with no matches', () => {
      Logger.clearLogs();
      Logger.info('Info message');
      
      const logs = Logger.filterLogs({ level: 'ERROR' });
      expect(logs.length).toBe(0);
    });

    test('should handle contextFilter with partial match', () => {
      Logger.clearLogs();
      Logger.info('Message', { modelId: 'A', phase: 'training' });
      
      const logs = Logger.filterLogs({ 
        contextFilter: { modelId: 'A', phase: 'tuning' } 
      });
      expect(logs.length).toBe(0);
    });

    test('should handle getAllContext with empty store', () => {
      Logger.clearContext();
      const all = Logger.getAllContext();
      expect(all).toEqual({});
    });

    test('should handle removeContext for non-existent key', () => {
      expect(() => {
        Logger.removeContext('non-existent-key');
      }).not.toThrow();
    });

    test('should handle clearLogs multiple times', () => {
      Logger.clearLogs();
      Logger.clearLogs();
      
      const logs = Logger.filterLogs({});
      expect(logs.length).toBe(0);
    });

    test('should handle configure multiple times', () => {
      Logger.configure({ level: 'INFO' });
      Logger.configure({ enableConsoleOutput: false });
      Logger.configure({ maxLogEntries: 1000 });
      
      const config = Logger.getConfig();
      expect(config.level).toBe('INFO');
      expect(config.enableConsoleOutput).toBe(false);
      expect(config.maxLogEntries).toBe(1000);
    });

    test('should handle log entry with very long message', () => {
      const longMessage = 'a'.repeat(10000);
      const entry = Logger.info(longMessage);
      
      expect(entry.message).toBe(longMessage);
    });

    test('should handle log entry with unicode characters', () => {
      const entry = Logger.info('测试中文 🎉 émojis');
      expect(entry.message).toBe('测试中文 🎉 émojis');
    });

    test('should handle log entry with special JSON characters', () => {
      const entry = Logger.info('Test', { 
        json: '{"key": "value"}',
        array: [1, 2, 3],
        nested: { a: { b: { c: 1 } } }
      });
      
      expect(entry.context.nested.a.b.c).toBe(1);
    });

    test('should handle getStats after clearLogs', () => {
      Logger.clearLogs();
      const stats = Logger.getStats();
      
      expect(stats.totalEntries).toBe(0);
      expect(stats.byLevel).toEqual({});
    });

    test('should handle multiple log levels in stats', () => {
      Logger.clearLogs();
      Logger.debug('Debug');
      Logger.info('Info');
      Logger.warn('Warn');
      Logger.error('Error');
      
      const stats = Logger.getStats();
      expect(stats.byLevel.DEBUG).toBe(1);
      expect(stats.byLevel.INFO).toBe(1);
      expect(stats.byLevel.WARN).toBe(1);
      expect(stats.byLevel.ERROR).toBe(1);
    });

    test('should handle localStorage with existing data', () => {
      const mockSetItem = jest.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {});
      const mockGetItem = jest.spyOn(Storage.prototype, 'getItem').mockReturnValue(JSON.stringify([
        { id: '1', message: 'Existing' }
      ]));
      
      Logger.configure({ enableStorage: true });
      Logger.info('New message');
      
      expect(mockSetItem).toHaveBeenCalled();
      
      mockSetItem.mockRestore();
      mockGetItem.mockRestore();
    });

    test('should handle localStorage with invalid JSON', () => {
      const mockGetItem = jest.spyOn(Storage.prototype, 'getItem').mockReturnValue('invalid json');
      const mockWarn = jest.spyOn(console, 'warn').mockImplementation();
      
      Logger.configure({ enableStorage: true });
      Logger.info('Test');
      
      expect(mockWarn).toHaveBeenCalled();
      
      mockGetItem.mockRestore();
      mockWarn.mockRestore();
    });
  });
});
