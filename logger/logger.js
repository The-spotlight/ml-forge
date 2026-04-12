/**
 * 日志上下文追踪模块
 * 支持按 modelId/runId 过滤，记录训练参数和调优步骤
 */

const ContextLogger = (() => {
    const LOG_LEVELS = {
        DEBUG: 0,
        INFO: 1,
        WARN: 2,
        ERROR: 3
    };

    let logs = [];
    let currentContext = null;
    let logLevel = LOG_LEVELS.INFO;
    const MAX_LOGS = 10000;

    const setLogLevel = (level) => {
        if (LOG_LEVELS[level] !== undefined) {
            logLevel = LOG_LEVELS[level];
            return true;
        }
        return false;
    };

    const getLogLevel = () => Object.keys(LOG_LEVELS).find(key => LOG_LEVELS[key] === logLevel);

    const createContext = (options = {}) => {
        const context = {
            modelId: options.modelId || `model_${Date.now()}`,
            runId: options.runId || `run_${Date.now()}`,
            modelType: options.modelType || 'unknown',
            params: options.params || {},
            tuningSteps: [],
            startTime: new Date().toISOString(),
            metadata: options.metadata || {}
        };
        
        currentContext = context;
        _log('INFO', `Context created for model: ${context.modelId}`, context);
        
        return context;
    };

    const getCurrentContext = () => currentContext;

    const setContext = (context) => {
        if (context && typeof context === 'object') {
            currentContext = context;
            return true;
        }
        return false;
    };

    const clearContext = () => {
        if (currentContext) {
            _log('INFO', `Context cleared for model: ${currentContext.modelId}`, currentContext);
        }
        currentContext = null;
    };

    const logTrainingParams = (params) => {
        if (!currentContext) {
            _log('WARN', 'No active context, creating default context');
            createContext();
        }
        
        currentContext.params = {
            ...currentContext.params,
            ...params,
            loggedAt: new Date().toISOString()
        };
        
        _log('INFO', `Training params logged: ${JSON.stringify(params)}`, currentContext);
        
        return currentContext.params;
    };

    const logTuningStep = (step) => {
        if (!currentContext) {
            _log('WARN', 'No active context, creating default context');
            createContext();
        }
        
        const tuningStep = {
            stepId: step.stepId || `step_${Date.now()}`,
            stepName: step.stepName || 'unnamed_step',
            params: step.params || {},
            metrics: step.metrics || {},
            timestamp: new Date().toISOString(),
            notes: step.notes || ''
        };
        
        currentContext.tuningSteps.push(tuningStep);
        
        _log('INFO', `Tuning step logged: ${tuningStep.stepName}`, currentContext);
        
        return tuningStep;
    };

    const _log = (level, message, context = null) => {
        if (LOG_LEVELS[level] < logLevel) return;
        
        const logEntry = {
            id: `log_${Date.now()}_${Math.random().toString(36).substr(2, 9)}`,
            level,
            message,
            timestamp: new Date().toISOString(),
            context: context ? {
                modelId: context.modelId,
                runId: context.runId,
                modelType: context.modelType
            } : null
        };
        
        logs.push(logEntry);
        
        if (logs.length > MAX_LOGS) {
            logs = logs.slice(-MAX_LOGS);
        }
        
        _output(logEntry);
    };

    const _output = (entry) => {
        const prefix = `[${entry.timestamp}] [${entry.level}]`;
        const contextStr = entry.context 
            ? ` [${entry.context.modelId}/${entry.context.runId}]` 
            : '';
        
        const output = `${prefix}${contextStr} ${entry.message}`;
        
        switch (entry.level) {
            case 'DEBUG':
            case 'INFO':
                console.log(output);
                break;
            case 'WARN':
                console.warn(output);
                break;
            case 'ERROR':
                console.error(output);
                break;
        }
    };

    const debug = (message) => _log('DEBUG', message, currentContext);
    const info = (message) => _log('INFO', message, currentContext);
    const warn = (message) => _log('WARN', message, currentContext);
    const error = (message) => _log('ERROR', message, currentContext);

    const getLogs = (filters = {}) => {
        let filteredLogs = [...logs];
        
        if (filters.modelId) {
            filteredLogs = filteredLogs.filter(log => 
                log.context && log.context.modelId === filters.modelId
            );
        }
        
        if (filters.runId) {
            filteredLogs = filteredLogs.filter(log => 
                log.context && log.context.runId === filters.runId
            );
        }
        
        if (filters.modelType) {
            filteredLogs = filteredLogs.filter(log => 
                log.context && log.context.modelType === filters.modelType
            );
        }
        
        if (filters.level) {
            filteredLogs = filteredLogs.filter(log => log.level === filters.level);
        }
        
        if (filters.startTime) {
            const start = new Date(filters.startTime);
            filteredLogs = filteredLogs.filter(log => 
                new Date(log.timestamp) >= start
            );
        }
        
        if (filters.endTime) {
            const end = new Date(filters.endTime);
            filteredLogs = filteredLogs.filter(log => 
                new Date(log.timestamp) <= end
            );
        }
        
        if (filters.limit && filters.limit > 0) {
            filteredLogs = filteredLogs.slice(-filters.limit);
        }
        
        return filteredLogs;
    };

    const getLogsByModelId = (modelId) => getLogs({ modelId });

    const getLogsByRunId = (runId) => getLogs({ runId });

    const getContextHistory = (modelId) => {
        const contextLogs = getLogsByModelId(modelId);
        
        const history = {
            modelId,
            runs: [],
            totalSteps: 0
        };
        
        const runMap = new Map();
        
        contextLogs.forEach(log => {
            if (!log.context) return;
            
            const runId = log.context.runId;
            if (!runMap.has(runId)) {
                runMap.set(runId, {
                    runId,
                    modelType: log.context.modelType,
                    logs: [],
                    startTime: log.timestamp,
                    endTime: log.timestamp
                });
            }
            
            const run = runMap.get(runId);
            run.logs.push(log);
            run.endTime = log.timestamp;
        });
        
        history.runs = Array.from(runMap.values());
        history.totalSteps = history.runs.reduce((sum, run) => sum + run.logs.length, 0);
        
        return history;
    };

    const exportLogs = (format = 'json') => {
        if (format === 'json') {
            return JSON.stringify(logs, null, 2);
        } else if (format === 'csv') {
            const headers = 'id,timestamp,level,modelId,runId,modelType,message';
            const rows = logs.map(log => {
                const ctx = log.context || {};
                return [
                    log.id,
                    log.timestamp,
                    log.level,
                    ctx.modelId || '',
                    ctx.runId || '',
                    ctx.modelType || '',
                    `"${log.message.replace(/"/g, '""')}"`
                ].join(',');
            });
            return [headers, ...rows].join('\n');
        }
        return null;
    };

    const clearLogs = () => {
        logs = [];
        _log('INFO', 'Logs cleared');
    };

    const getStats = () => ({
        totalLogs: logs.length,
        currentContext: currentContext ? {
            modelId: currentContext.modelId,
            runId: currentContext.runId,
            modelType: currentContext.modelType,
            tuningStepsCount: currentContext.tuningSteps.length
        } : null,
        logLevel: getLogLevel(),
        memoryUsage: {
            logsCount: logs.length,
            maxLogs: MAX_LOGS
        }
    });

    return {
        setLogLevel,
        getLogLevel,
        createContext,
        getCurrentContext,
        setContext,
        clearContext,
        logTrainingParams,
        logTuningStep,
        debug,
        info,
        warn,
        error,
        getLogs,
        getLogsByModelId,
        getLogsByRunId,
        getContextHistory,
        exportLogs,
        clearLogs,
        getStats,
        LOG_LEVELS
    };
})();

if (typeof module !== 'undefined' && module.exports) {
    module.exports = ContextLogger;
}
