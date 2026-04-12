const LogLevel = {
  DEBUG: 'debug',
  INFO: 'info',
  WARN: 'warn',
  ERROR: 'error'
};

class Logger {
  constructor() {
    this.logs = [];
    this.context = new Map();
  }

  setContext(key, value) {
    this.context.set(key, value);
  }

  clearContext() {
    this.context.clear();
  }

  removeContext(key) {
    this.context.delete(key);
  }

  getContext() {
    return Object.fromEntries(this.context);
  }

  log(level, message, metadata = {}) {
    const logEntry = {
      timestamp: new Date().toISOString(),
      level,
      message,
      context: this.getContext(),
      metadata
    };
    this.logs.push(logEntry);
    console[level](`[${logEntry.timestamp}] [${level.toUpperCase()}] ${message}`, logEntry.context, metadata);
    return logEntry;
  }

  debug(message, metadata = {}) {
    return this.log(LogLevel.DEBUG, message, metadata);
  }

  info(message, metadata = {}) {
    return this.log(LogLevel.INFO, message, metadata);
  }

  warn(message, metadata = {}) {
    return this.log(LogLevel.WARN, message, metadata);
  }

  error(message, metadata = {}) {
    return this.log(LogLevel.ERROR, message, metadata);
  }

  filterByModelId(modelId) {
    return this.logs.filter(log => log.context.modelId === modelId);
  }

  filterByRunId(runId) {
    return this.logs.filter(log => log.context.runId === runId);
  }

  filterByContext(contextKey, contextValue) {
    return this.logs.filter(log => log.context[contextKey] === contextValue);
  }

  getLogs() {
    return [...this.logs];
  }

  clearLogs() {
    this.logs = [];
  }

  recordTrainingParams(modelId, params) {
    this.setContext('modelId', modelId);
    this.setContext('phase', 'training');
    this.info('Starting model training', {
      modelType: params.modelType,
      hyperparameters: params.hyperparameters,
      datasetSize: params.datasetSize
    });
  }

  recordTuningStep(modelId, step, params, metrics) {
    this.setContext('modelId', modelId);
    this.setContext('phase', 'tuning');
    this.info(`Hyperparameter tuning step ${step}`, {
      step,
      params,
      metrics
    });
  }

  recordEvaluation(modelId, metrics) {
    this.setContext('modelId', modelId);
    this.setContext('phase', 'evaluation');
    this.info('Model evaluation completed', {
      accuracy: metrics.accuracy,
      f1: metrics.f1,
      roc_auc: metrics.roc_auc
    });
  }
}

const logger = new Logger();

export { Logger, LogLevel, logger };
