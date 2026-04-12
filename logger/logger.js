/**
 * 日志上下文追踪模块 — ML Forge v2.3
 * 支持按 modelId 或 runId 过滤，记录模型训练参数和调优步骤
 */

const Logger = (() => {
  const LOG_LEVELS = {
    DEBUG: 0,
    INFO: 1,
    WARN: 2,
    ERROR: 3
  };

  const DEFAULT_CONFIG = {
    level: 'INFO',
    enableContextTracking: true,
    maxLogEntries: 10000,
    enableConsoleOutput: true,
    enableStorage: false
  };

  let globalConfig = { ...DEFAULT_CONFIG };
  const logEntries = [];
  const contextStore = new Map();

  const generateId = () => {
    return `${Date.now()}-${Math.random().toString(36).substr(2, 9)}`;
  };

  const getTimestamp = () => {
    return new Date().toISOString();
  };

  const shouldLog = (level) => {
    const entryLevel = LOG_LEVELS[level] !== undefined ? LOG_LEVELS[level] : 0;
    const configLevel = LOG_LEVELS[globalConfig.level] !== undefined ? LOG_LEVELS[globalConfig.level] : 1;
    return entryLevel >= configLevel;
  };

  const formatMessage = (level, message, context = {}) => {
    const timestamp = getTimestamp();
    const entry = {
      id: generateId(),
      timestamp,
      level,
      message,
      context: { ...context }
    };
    return entry;
  };

  const storeLogEntry = (entry) => {
    logEntries.push(entry);
    
    if (logEntries.length > globalConfig.maxLogEntries) {
      logEntries.shift();
    }

    if (globalConfig.enableStorage && typeof localStorage !== 'undefined') {
      try {
        const stored = JSON.parse(localStorage.getItem('mlforge_logs') || '[]');
        stored.push(entry);
        if (stored.length > globalConfig.maxLogEntries) {
          stored.shift();
        }
        localStorage.setItem('mlforge_logs', JSON.stringify(stored));
      } catch (e) {
        console.warn('Failed to store log entry:', e);
      }
    }
  };

  const outputToConsole = (entry) => {
    if (!globalConfig.enableConsoleOutput) return;

    const { level, message, context, timestamp } = entry;
    const prefix = `[${timestamp}] [${level}]`;
    const contextStr = Object.keys(context).length > 0 ? ` ${JSON.stringify(context)}` : '';
    
    const formattedMessage = `${prefix}: ${message}${contextStr}`;

    switch (level) {
      case 'DEBUG':
        console.debug(formattedMessage);
        break;
      case 'INFO':
        console.info(formattedMessage);
        break;
      case 'WARN':
        console.warn(formattedMessage);
        break;
      case 'ERROR':
        console.error(formattedMessage);
        break;
      default:
        console.log(formattedMessage);
    }
  };

  const log = (level, message, context = {}) => {
    if (!shouldLog(level)) return;

    const entry = formatMessage(level, message, context);
    storeLogEntry(entry);
    outputToConsole(entry);

    return entry;
  };

  const createContextLogger = (baseContext = {}) => {
    const contextLogger = {};
    
    Object.keys(LOG_LEVELS).forEach((level) => {
      contextLogger[level.toLowerCase()] = (message, additionalContext = {}) => {
        return log(level, message, { ...baseContext, ...additionalContext });
      };
    });

    contextLogger.withContext = (extraContext) => {
      return createContextLogger({ ...baseContext, ...extraContext });
    };

    contextLogger.getContext = () => ({ ...baseContext });

    return contextLogger;
  };

  const setContext = (key, value) => {
    contextStore.set(key, {
      value,
      timestamp: getTimestamp()
    });
  };

  const getContext = (key) => {
    const ctx = contextStore.get(key);
    return ctx ? ctx.value : undefined;
  };

  const removeContext = (key) => {
    contextStore.delete(key);
  };

  const clearContext = () => {
    contextStore.clear();
  };

  const getAllContext = () => {
    const result = {};
    contextStore.forEach((value, key) => {
      result[key] = value;
    });
    return result;
  };

  const filterLogs = (criteria = {}) => {
    let filtered = [...logEntries];

    if (criteria.level) {
      filtered = filtered.filter(entry => entry.level === criteria.level);
    }

    if (criteria.modelId) {
      filtered = filtered.filter(entry => 
        entry.context && entry.context.modelId === criteria.modelId
      );
    }

    if (criteria.runId) {
      filtered = filtered.filter(entry => 
        entry.context && entry.context.runId === criteria.runId
      );
    }

    if (criteria.startTime) {
      filtered = filtered.filter(entry => 
        new Date(entry.timestamp) >= new Date(criteria.startTime)
      );
    }

    if (criteria.endTime) {
      filtered = filtered.filter(entry => 
        new Date(entry.timestamp) <= new Date(criteria.endTime)
      );
    }

    if (criteria.messageContains) {
      filtered = filtered.filter(entry => 
        entry.message.includes(criteria.messageContains)
      );
    }

    if (criteria.contextFilter) {
      filtered = filtered.filter(entry => {
        if (!entry.context) return false;
        return Object.entries(criteria.contextFilter).every(([key, value]) => 
          entry.context[key] === value
        );
      });
    }

    return filtered;
  };

  const logTrainingStart = (modelId, params = {}) => {
    const runId = generateId();
    const context = {
      modelId,
      runId,
      phase: 'training',
      event: 'start',
      params: { ...params }
    };
    
    setContext(`training:${modelId}`, { runId, params, startTime: getTimestamp() });
    
    return log('INFO', `Training started for model: ${modelId}`, context);
  };

  const logTrainingEnd = (modelId, metrics = {}) => {
    const trainingContext = getContext(`training:${modelId}`);
    const runId = trainingContext ? trainingContext.runId : generateId();
    
    const context = {
      modelId,
      runId,
      phase: 'training',
      event: 'end',
      metrics: { ...metrics }
    };
    
    if (trainingContext) {
      context.duration = Date.now() - new Date(trainingContext.startTime).getTime();
      removeContext(`training:${modelId}`);
    }
    
    return log('INFO', `Training completed for model: ${modelId}`, context);
  };

  const logTuningStep = (modelId, step, params, score) => {
    const trainingContext = getContext(`training:${modelId}`);
    const runId = trainingContext ? trainingContext.runId : generateId();
    
    const context = {
      modelId,
      runId,
      phase: 'tuning',
      step,
      params: { ...params },
      score
    };
    
    return log('INFO', `Tuning step ${step} for model: ${modelId}, score: ${score}`, context);
  };

  const logEvaluation = (modelId, metrics = {}) => {
    const trainingContext = getContext(`training:${modelId}`);
    const runId = trainingContext ? trainingContext.runId : generateId();
    
    const context = {
      modelId,
      runId,
      phase: 'evaluation',
      metrics: { ...metrics }
    };
    
    return log('INFO', `Evaluation completed for model: ${modelId}`, context);
  };

  const getLogsByModel = (modelId, options = {}) => {
    return filterLogs({ modelId, ...options });
  };

  const getLogsByRun = (runId, options = {}) => {
    return filterLogs({ runId, ...options });
  };

  const getTrainingLogs = (modelId) => {
    return filterLogs({
      modelId,
      contextFilter: { phase: 'training' }
    });
  };

  const getTuningLogs = (modelId) => {
    return filterLogs({
      modelId,
      contextFilter: { phase: 'tuning' }
    });
  };

  const exportLogs = (format = 'json', criteria = {}) => {
    const logs = filterLogs(criteria);
    
    switch (format.toLowerCase()) {
      case 'json':
        return JSON.stringify(logs, null, 2);
      case 'csv':
        if (logs.length === 0) return '';
        const headers = ['timestamp', 'level', 'message', 'modelId', 'runId', 'phase'];
        const rows = logs.map(entry => [
          entry.timestamp,
          entry.level,
          `"${entry.message.replace(/"/g, '""')}"`,
          entry.context?.modelId || '',
          entry.context?.runId || '',
          entry.context?.phase || ''
        ]);
        return [headers.join(','), ...rows.map(r => r.join(','))].join('\n');
      default:
        throw new Error(`Unsupported export format: ${format}`);
    }
  };

  const clearLogs = () => {
    logEntries.length = 0;
    if (globalConfig.enableStorage && typeof localStorage !== 'undefined') {
      localStorage.removeItem('mlforge_logs');
    }
  };

  const configure = (config) => {
    globalConfig = { ...globalConfig, ...config };
    return { ...globalConfig };
  };

  const getConfig = () => ({ ...globalConfig });

  const getStats = () => {
    const stats = {
      totalEntries: logEntries.length,
      byLevel: {},
      byModel: {},
      byPhase: {}
    };

    logEntries.forEach(entry => {
      stats.byLevel[entry.level] = (stats.byLevel[entry.level] || 0) + 1;
      
      if (entry.context?.modelId) {
        stats.byModel[entry.context.modelId] = (stats.byModel[entry.context.modelId] || 0) + 1;
      }
      
      if (entry.context?.phase) {
        stats.byPhase[entry.context.phase] = (stats.byPhase[entry.context.phase] || 0) + 1;
      }
    });

    return stats;
  };

  const logger = {
    debug: (msg, ctx) => log('DEBUG', msg, ctx),
    info: (msg, ctx) => log('INFO', msg, ctx),
    warn: (msg, ctx) => log('WARN', msg, ctx),
    error: (msg, ctx) => log('ERROR', msg, ctx),
    log,
    createContextLogger,
    setContext,
    getContext,
    removeContext,
    clearContext,
    getAllContext,
    filterLogs,
    logTrainingStart,
    logTrainingEnd,
    logTuningStep,
    logEvaluation,
    getLogsByModel,
    getLogsByRun,
    getTrainingLogs,
    getTuningLogs,
    exportLogs,
    clearLogs,
    configure,
    getConfig,
    getStats,
    LOG_LEVELS
  };

  return logger;
})();

if (typeof module !== 'undefined' && module.exports) {
  module.exports = { Logger };
}
