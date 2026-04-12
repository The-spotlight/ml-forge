const ChartType = {
  LINE: 'line',
  BAR: 'bar',
  SCATTER: 'scatter'
};

const MetricType = {
  ACCURACY: 'accuracy',
  F1: 'f1',
  ROC_AUC: 'roc_auc'
};

class CompareView {
  constructor(containerId) {
    this.container = document.getElementById(containerId);
    this.currentMetric = MetricType.ACCURACY;
    this.currentChartType = ChartType.BAR;
    this.models = [];
    this.selectedModels = [];
    this.init();
  }

  init() {
    this.renderLayout();
    this.bindEvents();
    this.loadSampleData();
  }

  renderLayout() {
    this.container.innerHTML = `
      <div class="compare-container">
        <div class="compare-header">
          <h1>模型对比分析</h1>
          <div class="controls">
            <div class="control-group">
              <label>评估指标:</label>
              <select id="metric-select">
                <option value="accuracy">Accuracy</option>
                <option value="f1">F1 Score</option>
                <option value="roc_auc">ROC AUC</option>
              </select>
            </div>
            <div class="control-group">
              <label>图表类型:</label>
              <select id="chart-type-select">
                <option value="bar">柱状图</option>
                <option value="line">折线图</option>
                <option value="scatter">散点图</option>
              </select>
            </div>
          </div>
        </div>
        
        <div class="compare-content">
          <div class="model-selector">
            <h3>选择模型</h3>
            <div id="model-list"></div>
          </div>
          
          <div class="chart-container">
            <canvas id="compare-chart" width="800" height="500"></canvas>
          </div>
        </div>
        
        <div class="metrics-table">
          <h3>详细指标对比</h3>
          <table id="metrics-table">
            <thead>
              <tr>
                <th>模型名称</th>
                <th>Accuracy</th>
                <th>F1 Score</th>
                <th>ROC AUC</th>
                <th>训练时间</th>
              </tr>
            </thead>
            <tbody id="metrics-body"></tbody>
          </table>
        </div>
      </div>
    `;
    
    this.canvas = document.getElementById('compare-chart');
    if (this.canvas) {
      this.ctx = this.canvas.getContext('2d') || this.createMockContext();
    } else {
      this.ctx = this.createMockContext();
    }
  }

  createMockContext() {
    const noop = () => {};
    return {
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
    };
  }

  bindEvents() {
    document.getElementById('metric-select').addEventListener('change', (e) => {
      this.currentMetric = e.target.value;
      this.renderChart();
    });

    document.getElementById('chart-type-select').addEventListener('change', (e) => {
      this.currentChartType = e.target.value;
      this.renderChart();
    });
  }

  loadSampleData() {
    this.models = [
      {
        id: 'model_a',
        name: 'Logistic Regression',
        type: 'regression',
        accuracy: 0.85,
        f1: 0.83,
        roc_auc: 0.88,
        trainingTime: '2.3s'
      },
      {
        id: 'model_b',
        name: 'Random Forest',
        type: 'ensemble',
        accuracy: 0.92,
        f1: 0.91,
        roc_auc: 0.95,
        trainingTime: '5.8s'
      },
      {
        id: 'model_c',
        name: 'XGBoost',
        type: 'ensemble',
        accuracy: 0.94,
        f1: 0.93,
        roc_auc: 0.96,
        trainingTime: '8.2s'
      },
      {
        id: 'model_d',
        name: 'SVM',
        type: 'kernel',
        accuracy: 0.88,
        f1: 0.87,
        roc_auc: 0.90,
        trainingTime: '12.5s'
      }
    ];

    this.selectedModels = ['model_a', 'model_b'];
    this.renderModelList();
    this.renderMetricsTable();
    this.renderChart();
  }

  renderModelList() {
    const modelList = document.getElementById('model-list');
    modelList.innerHTML = this.models.map(model => `
      <div class="model-item ${this.selectedModels.includes(model.id) ? 'selected' : ''}">
        <label>
          <input type="checkbox" 
                 value="${model.id}" 
                 ${this.selectedModels.includes(model.id) ? 'checked' : ''}>
          ${model.name}
        </label>
        <span class="model-badge">${model.type}</span>
      </div>
    `).join('');

    modelList.querySelectorAll('input[type="checkbox"]').forEach(checkbox => {
      checkbox.addEventListener('change', (e) => {
        const modelId = e.target.value;
        if (e.target.checked) {
          if (!this.selectedModels.includes(modelId)) {
            this.selectedModels.push(modelId);
          }
        } else {
          this.selectedModels = this.selectedModels.filter(id => id !== modelId);
        }
        this.renderModelList();
        this.renderMetricsTable();
        this.renderChart();
      });
    });
  }

  renderMetricsTable() {
    const tbody = document.getElementById('metrics-body');
    const filteredModels = this.models.filter(m => this.selectedModels.includes(m.id));
    
    tbody.innerHTML = filteredModels.map(model => `
      <tr>
        <td>${model.name}</td>
        <td>${(model.accuracy * 100).toFixed(2)}%</td>
        <td>${(model.f1 * 100).toFixed(2)}%</td>
        <td>${(model.roc_auc * 100).toFixed(2)}%</td>
        <td>${model.trainingTime}</td>
      </tr>
    `).join('');
  }

  renderChart() {
    const filteredModels = this.models.filter(m => this.selectedModels.includes(m.id));
    
    if (filteredModels.length === 0) {
      this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
      this.ctx.fillStyle = '#666';
      this.ctx.font = '16px Arial';
      this.ctx.textAlign = 'center';
      this.ctx.fillText('请至少选择一个模型进行对比', this.canvas.width / 2, this.canvas.height / 2);
      return;
    }

    this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
    this.drawChartBackground();
    this.drawAxes();

    switch (this.currentChartType) {
      case ChartType.BAR:
        this.drawBarChart(filteredModels);
        break;
      case ChartType.LINE:
        this.drawLineChart(filteredModels);
        break;
      case ChartType.SCATTER:
        this.drawScatterChart(filteredModels);
        break;
    }

    this.drawLegend(filteredModels);
    this.drawChartTitle();
  }

  drawChartBackground() {
    this.ctx.fillStyle = '#f8f9fa';
    this.ctx.fillRect(0, 0, this.canvas.width, this.canvas.height);
    
    this.ctx.strokeStyle = '#e9ecef';
    this.ctx.lineWidth = 1;
    for (let i = 0; i <= 5; i++) {
      const y = 50 + i * 80;
      this.ctx.beginPath();
      this.ctx.moveTo(60, y);
      this.ctx.lineTo(760, y);
      this.ctx.stroke();
    }
  }

  drawAxes() {
    this.ctx.strokeStyle = '#333';
    this.ctx.lineWidth = 2;
    
    this.ctx.beginPath();
    this.ctx.moveTo(60, 50);
    this.ctx.lineTo(60, 450);
    this.ctx.lineTo(760, 450);
    this.ctx.stroke();

    this.ctx.fillStyle = '#333';
    this.ctx.font = '12px Arial';
    this.ctx.textAlign = 'right';
    for (let i = 0; i <= 5; i++) {
      const value = (1 - i * 0.2).toFixed(1);
      const y = 50 + i * 80;
      this.ctx.fillText(value, 50, y + 4);
    }

    this.ctx.save();
    this.ctx.translate(20, 250);
    this.ctx.rotate(-Math.PI / 2);
    this.ctx.textAlign = 'center';
    this.ctx.fillText('Score', 0, 0);
    this.ctx.restore();
  }

  drawBarChart(models) {
    const colors = ['#4299e1', '#48bb78', '#ed8936', '#f56565'];
    const barWidth = Math.min(60, 500 / models.length);
    const spacing = (680 - barWidth * models.length) / (models.length + 1);

    models.forEach((model, index) => {
      const value = model[this.currentMetric];
      const x = 80 + spacing + index * (barWidth + spacing);
      const height = value * 400;
      const y = 450 - height;

      this.ctx.fillStyle = colors[index % colors.length];
      this.ctx.fillRect(x, y, barWidth, height);

      this.ctx.fillStyle = '#333';
      this.ctx.textAlign = 'center';
      this.ctx.fillText((value * 100).toFixed(1) + '%', x + barWidth / 2, y - 8);
      this.ctx.fillText(model.name.substring(0, 8), x + barWidth / 2, 470);
    });
  }

  drawLineChart(models) {
    const colors = ['#4299e1', '#48bb78', '#ed8936', '#f56565'];
    const pointSpacing = 680 / (models.length + 1);

    models.forEach((model, index) => {
      const value = model[this.currentMetric];
      const x = 80 + pointSpacing * (index + 1);
      const y = 450 - value * 400;

      this.ctx.strokeStyle = colors[index % colors.length];
      this.ctx.lineWidth = 3;
      this.ctx.beginPath();
      
      if (index === 0) {
        this.ctx.moveTo(x, y);
      } else {
        const prevValue = models[index - 1][this.currentMetric];
        const prevX = 80 + pointSpacing * index;
        const prevY = 450 - prevValue * 400;
        this.ctx.moveTo(prevX, prevY);
        this.ctx.lineTo(x, y);
      }
      this.ctx.stroke();

      this.ctx.fillStyle = colors[index % colors.length];
      this.ctx.beginPath();
      this.ctx.arc(x, y, 8, 0, Math.PI * 2);
      this.ctx.fill();

      this.ctx.fillStyle = '#fff';
      this.ctx.beginPath();
      this.ctx.arc(x, y, 4, 0, Math.PI * 2);
      this.ctx.fill();

      this.ctx.fillStyle = '#333';
      this.ctx.textAlign = 'center';
      this.ctx.fillText((value * 100).toFixed(1) + '%', x, y - 15);
      this.ctx.fillText(model.name.substring(0, 8), x, 470);
    });
  }

  drawScatterChart(models) {
    const colors = ['#4299e1', '#48bb78', '#ed8936', '#f56565'];

    models.forEach((model, index) => {
      const value = model[this.currentMetric];
      const x = 100 + Math.random() * 600;
      const y = 450 - value * 400 + (Math.random() - 0.5) * 20;

      this.ctx.fillStyle = colors[index % colors.length];
      this.ctx.beginPath();
      this.ctx.arc(x, y, 12, 0, Math.PI * 2);
      this.ctx.fill();

      this.ctx.fillStyle = '#fff';
      this.ctx.font = 'bold 10px Arial';
      this.ctx.textAlign = 'center';
      this.ctx.fillText((value * 100).toFixed(0), x, y + 4);

      this.ctx.fillStyle = '#333';
      this.ctx.font = '12px Arial';
      this.ctx.fillText(model.name, x, y + 28);
    });
  }

  drawLegend(models) {
    const colors = ['#4299e1', '#48bb78', '#ed8936', '#f56565'];
    
    this.ctx.fillStyle = '#fff';
    this.ctx.fillRect(620, 60, 130, models.length * 25 + 20);
    this.ctx.strokeStyle = '#e9ecef';
    this.ctx.strokeRect(620, 60, 130, models.length * 25 + 20);

    models.forEach((model, index) => {
      const y = 75 + index * 25;
      this.ctx.fillStyle = colors[index % colors.length];
      this.ctx.fillRect(630, y, 12, 12);
      
      this.ctx.fillStyle = '#333';
      this.ctx.font = '11px Arial';
      this.ctx.textAlign = 'left';
      this.ctx.fillText(model.name, 650, y + 10);
    });
  }

  drawChartTitle() {
    const metricNames = {
      accuracy: 'Accuracy',
      f1: 'F1 Score',
      roc_auc: 'ROC AUC'
    };
    const chartNames = {
      bar: '柱状图',
      line: '折线图',
      scatter: '散点图'
    };

    this.ctx.fillStyle = '#333';
    this.ctx.font = 'bold 18px Arial';
    this.ctx.textAlign = 'center';
    this.ctx.fillText(
      `模型对比 - ${metricNames[this.currentMetric]} (${chartNames[this.currentChartType]})`,
      this.canvas.width / 2,
      30
    );
  }

  setMetric(metric) {
    this.currentMetric = metric;
    this.renderChart();
  }

  setChartType(chartType) {
    this.currentChartType = chartType;
    this.renderChart();
  }

  selectModels(modelIds) {
    this.selectedModels = modelIds;
    this.renderModelList();
    this.renderMetricsTable();
    this.renderChart();
  }

  addModel(model) {
    this.models.push(model);
    this.renderModelList();
    this.renderMetricsTable();
    this.renderChart();
  }
}

if (typeof document !== 'undefined') {
  document.addEventListener('DOMContentLoaded', () => {
    new CompareView('app');
  });
}

export { CompareView, ChartType, MetricType };
