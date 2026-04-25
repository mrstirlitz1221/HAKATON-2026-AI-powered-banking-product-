const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];

const demos = {
  good: {
    applicant_name: 'Low risk client',
    personal_number: '20501200123456',
    age: 45,
    monthly_income: 120000,
    employment_years: 20,
    loan_amount: 150000,
    loan_term_months: 24,
    interest_rate: 15,
    past_due_30d: 0,
    inquiries_6m: 0,
  },
  medium: {
    applicant_name: 'Manual review client',
    personal_number: '10506200123457',
    age: 51,
    monthly_income: 60000,
    employment_years: 20,
    loan_amount: 500000,
    loan_term_months: 12,
    interest_rate: 25,
    past_due_30d: 0,
    inquiries_6m: 0,
  },
  bad: {
    applicant_name: 'Policy reject client',
    personal_number: '20101200123458',
    age: 12,
    monthly_income: 0,
    employment_years: 0,
    loan_amount: 123123123,
    loan_term_months: 123,
    interest_rate: 1,
    past_due_30d: 0,
    inquiries_6m: 0,
  },
};

function money(value) {
  if (value === null || value === undefined) return '—';
  return new Intl.NumberFormat('ru-RU').format(Number(value));
}

function percent(value) {
  if (value === null || value === undefined) return '—';
  return `${(Number(value) * 100).toFixed(2)}%`;
}

async function api(path, options = {}) {
  const response = await fetch(path, {
    headers: { 'Content-Type': 'application/json' },
    ...options,
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || 'Ошибка запроса');
  return data;
}

function switchPage(page) {
  $$('.nav-item').forEach((btn) => btn.classList.toggle('active', btn.dataset.page === page));
  $$('.page').forEach((section) => section.classList.toggle('active', section.id === `page-${page}`));
  if (page === 'history') loadHistory();
  if (page === 'model') loadModelInfo();
}

function formPayload() {
  const form = $('#scoreForm');
  const fd = new FormData(form);
  const payload = {};
  for (const [key, value] of fd.entries()) {
    payload[key] = (key === 'applicant_name' || key === 'personal_number') ? value : Number(value);
  }
  return payload;
}

function fillForm(data) {
  Object.entries(data).forEach(([key, value]) => {
    const input = $(`[name="${key}"]`);
    if (input) input.value = value;
  });
}

function renderDashboard(data) {
  $('#dashboardCards').innerHTML = `
    <div class="stat-card"><div class="stat-icon">📄</div><div><div class="stat-title">Всего заявок</div><div class="stat-value">${data.total_applications}</div></div></div>
    <div class="stat-card approve"><div class="stat-icon">✅</div><div><div class="stat-title">Одобрено</div><div class="stat-value">${data.approved}</div></div></div>
    <div class="stat-card manual"><div class="stat-icon">🕘</div><div><div class="stat-title">Ручная проверка</div><div class="stat-value">${data.manual_review}</div></div></div>
    <div class="stat-card reject"><div class="stat-icon">⛔</div><div><div class="stat-title">Отказ</div><div class="stat-value">${data.rejected}</div></div></div>
  `;
}

function decisionTitle(code) {
  if (code === 'APPROVE') return '✅ Одобрить';
  if (code === 'REJECT') return '⛔ Отклонить';
  return '🕘 Ручная проверка';
}

function renderNotices(title, items, type) {
  if (!items || !items.length) return '';
  return `<div class="notice ${type}"><b>${title}</b><br>${items.map((x) => `• ${x}`).join('<br>')}</div>`;
}

function renderResult(result) {
  const defaultPct = Math.max(0, Math.min(100, result.probability_default_percent));
  const nonDefaultPct = Math.max(0, Math.min(100, result.probability_non_default_percent));
  const explanations = result.explanations || [];

  $('#resultCard').innerHTML = `
    <div class="result-shell">
      <div class="result-top">
        <div>
          <h2>Результат скоринга</h2>
          <p>Заявка #${result.application_id ? result.application_id.slice(0, 8) : '—'}</p>
        </div>
        <div class="decision-badge ${result.decision_code}">${decisionTitle(result.decision_code)}</div>
      </div>

      <div class="prob-grid">
        <div class="prob-card">
          <div class="prob-title">Вероятность дефолта</div>
          <div class="prob-value">${result.probability_default_percent}%</div>
          <div class="progress default"><span style="width:${defaultPct}%"></span></div>
        </div>
        <div class="prob-card">
          <div class="prob-title">Вероятность возврата</div>
          <div class="prob-value">${result.probability_non_default_percent}%</div>
          <div class="progress"><span style="width:${nonDefaultPct}%"></span></div>
        </div>
      </div>

      <div class="notice">
        <b>Класс клиента:</b> ${result.prediction_label}<br>
        <b>Уровень риска:</b> ${result.risk_level}<br>
        <b>Решение:</b> ${result.decision}<br>
        <b>Порог модели:</b> ${result.threshold_percent}%
      </div>

      ${renderNotices('Ошибки валидации', result.validation_errors, 'error')}
      ${renderNotices('Предупреждения', result.warnings, 'warning')}

      <div>
        <h2>Объяснение решения</h2>
        <div class="explain-grid">
          ${explanations.map((item) => `
            <div class="explain ${item.impact}">
              <b>${item.title}</b>
              <p>${item.text}</p>
            </div>
          `).join('')}
        </div>
      </div>
    </div>
  `;
}

async function submitScore(event) {
  event.preventDefault();
  const button = $('#scoreForm .primary');
  button.disabled = true;
  button.textContent = 'Считаю риск...';
  try {
    const result = await api('/api/score', {
      method: 'POST',
      body: JSON.stringify(formPayload()),
    });
    renderResult(result);
    await loadDashboard();
  } catch (error) {
    $('#resultCard').innerHTML = `<div class="notice error"><b>Ошибка</b><br>${error.message}</div>`;
  } finally {
    button.disabled = false;
    button.textContent = 'Оценить кредитную заявку';
  }
}

function renderHistory(items) {
  const tbody = $('#historyTable');
  if (!items.length) {
    tbody.innerHTML = `<tr><td colspan="8">История пока пустая.</td></tr>`;
    return;
  }
  tbody.innerHTML = items.map((item) => `
    <tr>
      <td>${item.created_at || '—'}</td>
      <td>${item.applicant_name || 'Без имени'}</td>
      <td>${item.personal_number || '—'}</td>
      <td>${money(item.monthly_income)}</td>
      <td>${money(item.loan_amount)}</td>
      <td>${percent(item.probability_default)}</td>
      <td>${item.risk_level}</td>
      <td><span class="pill ${item.decision_code}">${decisionTitle(item.decision_code)}</span></td>
    </tr>
  `).join('');
}

async function loadHistory() {
  const items = await api('/api/applications?limit=100');
  renderHistory(items);
}

async function loadDashboard() {
  const data = await api('/api/dashboard');
  renderDashboard(data);
}

function renderMetrics(metrics) {
  const keys = [
    ['ensemble_f1', 'Ensemble F1'],
    ['ensemble_roc_auc', 'Ensemble ROC-AUC'],
    ['ensemble_pr_auc', 'Ensemble PR-AUC'],
    ['ensemble_threshold', 'Threshold'],
    ['mlp_f1', 'MLP F1'],
    ['xgb_f1', 'XGBoost F1'],
    ['mlp_roc_auc', 'MLP ROC-AUC'],
    ['xgb_roc_auc', 'XGBoost ROC-AUC'],
  ];
  $('#metricsGrid').innerHTML = keys.map(([key, label]) => `
    <div class="metric"><span>${label}</span><b>${metrics[key] !== undefined ? Number(metrics[key]).toFixed(4) : '—'}</b></div>
  `).join('');
}

async function loadModelInfo() {
  const info = await api('/api/model-info');
  $('#modelInfoCard').innerHTML = `
    <h2>Информация о модели</h2>
    <p>${info.model_type}</p>
    <div class="notice">
      <b>Финальный порог:</b> ${(info.threshold * 100).toFixed(2)}%<br>
      <b>Файл модели:</b> ${info.model_path.split(/[\\/]/).pop()}<br>
      <b>Признаки:</b> ${info.base_feature_columns.join(', ')}
    </div>
    <h2 style="margin-top:18px">Feature engineering</h2>
    <div class="feature-list">
      ${info.feature_columns.map((name, idx) => `
        <div class="feature-row">
          <div class="feature-name">${name}</div>
          <div class="feature-bar"><span style="width:${Math.max(12, 100 - idx * 8)}%"></span></div>
        </div>
      `).join('')}
    </div>
  `;
  renderMetrics(info.metrics || {});
}

async function checkHealth() {
  const badge = $('#healthBadge');
  try {
    const data = await api('/api/health');
    badge.className = 'hero-badge ok';
    badge.textContent = `● API online · ${data.database}`;
  } catch (error) {
    badge.className = 'hero-badge error';
    badge.textContent = '● API offline';
  }
}

async function clearHistory() {
  if (!confirm('Очистить историю заявок?')) return;
  await api('/api/applications', { method: 'DELETE' });
  await loadHistory();
  await loadDashboard();
}

function init() {
  $$('.nav-item').forEach((btn) => btn.addEventListener('click', () => switchPage(btn.dataset.page)));
  $$('.demo-buttons .ghost').forEach((btn) => btn.addEventListener('click', () => fillForm(demos[btn.dataset.demo])));
  $('#scoreForm').addEventListener('submit', submitScore);
  $('#clearHistoryBtn').addEventListener('click', clearHistory);
  checkHealth();
  loadDashboard();
}

document.addEventListener('DOMContentLoaded', init);
