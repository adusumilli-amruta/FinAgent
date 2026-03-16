/* ============================================= */
/* FinAgent — Interactive Demo Application        */
/* ============================================= */

// ============================================= //
// Simulated Agent Responses                      //
// ============================================= //

const AGENT_RESPONSES = {
    "nvda": {
        steps: [
            { type: "thought", text: "I need to look up NVDA's current financial data to analyze its valuation." },
            { type: "action", tool: "data_lookup", input: '{"ticker": "NVDA"}' },
            { type: "observation", text: "NVIDIA Corporation (NVDA): Market Cap $3.39T, P/E 62.4x, EPS $2.19, Revenue $96.3B (+122.4% YoY), Profit Margin 55.0%, Beta 1.68" },
            { type: "thought", text: "NVDA has a very high P/E ratio at 62.4x. Let me compare this to the sector average and calculate fair value." },
            { type: "action", tool: "calculator", input: '{"operation": "pe_ratio", "values": "price=136.74,eps=2.19"}' },
            { type: "observation", text: "P/E Ratio: 62.44x (Price: $136.74, EPS: $2.19)" },
            { type: "action", tool: "document_search", input: '{"query": "technology sector average PE ratio 2024"}' },
            { type: "observation", text: "The technology sector trades at an average P/E of 32.5x, with AI-focused companies averaging 45x." },
            { type: "final", text: "**NVDA Valuation Analysis:**\n\n• **Current P/E: 62.4x** — significantly above both the tech sector average (32.5x) and AI sub-sector average (45x)\n• **Revenue growth of 122.4%** partially justifies the premium, reflecting massive AI infrastructure demand\n• **Profit margin of 55.0%** is exceptionally high, indicating strong pricing power and competitive moat\n• **Beta of 1.68** suggests high volatility relative to market\n\n**Verdict:** NVDA trades at a premium to peers, but the extraordinary revenue growth and margin profile provide some justification. The PEG ratio (P/E divided by growth) is approximately 0.51, which suggests the stock may be reasonably valued relative to its growth rate. However, investors should be aware of the high beta and the risk that AI capex cycles could moderate." }
        ]
    },
    "risk": {
        steps: [
            { type: "thought", text: "I need to assess the risks for a technology-heavy portfolio. Let me search for relevant risk factors." },
            { type: "action", tool: "document_search", input: '{"query": "technology portfolio risk factors 2025"}' },
            { type: "observation", text: "Key risks: elevated valuations (S&P 500 forward P/E at 21.5x vs 20-year average of 17.5x), geopolitical tensions, potential EPS disappointments. Technology sector leads with 35.7% return but faces concentration risk." },
            { type: "action", tool: "data_lookup", input: '{"metric": "vix"}' },
            { type: "observation", text: "VIX: 14.2 (as of Dec 2024, trend: low)" },
            { type: "thought", text: "The low VIX suggests complacency. Let me look at portfolio concentration metrics." },
            { type: "action", tool: "calculator", input: '{"operation": "evaluate", "expression": "38.2 / 28.1 * 100 - 100"}' },
            { type: "observation", text: "Result: 35.9 (technology overweight of 35.9% vs benchmark)" },
            { type: "final", text: "**Key Risks for a Tech-Heavy Portfolio in 2025:**\n\n1. **Concentration Risk** — Technology at 38.2% of portfolio vs 28.1% benchmark weight (35.9% overweight)\n2. **Valuation Compression** — Forward P/E at 21.5x vs 17.5x historical average; rate-sensitive if Fed pauses cuts\n3. **AI Capex Cycle** — Risk that hyperscaler AI spending moderates, impacting semiconductor and cloud stocks\n4. **Geopolitical Risk** — US-China tech restrictions, export controls on advanced semiconductors\n5. **Low VIX Complacency** — VIX at 14.2 suggests markets are not pricing tail risks\n\n**Recommendation:** Consider reducing tech overweight by 5-10%, adding defensive sectors (healthcare, utilities), and implementing tail-risk hedges through put options or VIX calls." }
        ]
    },
    "cagr": {
        steps: [
            { type: "thought", text: "I need to calculate the Compound Annual Growth Rate (CAGR) from $50M to $95M over 5 years." },
            { type: "action", tool: "calculator", input: '{"operation": "cagr", "values": "begin_value=50,end_value=95,years=5"}' },
            { type: "observation", text: "CAGR: 13.70% ($50M → $95M over 5 years)" },
            { type: "thought", text: "A 13.7% CAGR is strong. Let me provide context by comparing to benchmarks." },
            { type: "action", tool: "document_search", input: '{"query": "average revenue growth rate benchmarks"}' },
            { type: "observation", text: "The S&P 500 revenue growth averaged 6-8% annually. High-growth tech companies average 15-25%. The company's long-term target is 15%+ annual revenue growth." },
            { type: "final", text: "**CAGR Calculation Result:**\n\n• **CAGR = 13.70%** for revenue growing from $50M to $95M over 5 years\n• Formula: (95/50)^(1/5) - 1 = 0.1370\n\n**Context:**\n• This exceeds the S&P 500 average revenue growth of 6-8%\n• Slightly below high-growth tech benchmarks of 15-25%\n• Indicates a healthy, above-market growth trajectory\n• At this rate, revenue would double approximately every 5.4 years" }
        ]
    },
    "default": {
        steps: [
            { type: "thought", text: "Let me analyze this financial question by searching for relevant information." },
            { type: "action", tool: "document_search", input: '{"query": "financial analysis market data"}' },
            { type: "observation", text: "S&P 500 advanced 24.2% in 2024. GDP growth at 2.8%. Core PCE inflation at 2.7%. Fed managing soft landing." },
            { type: "action", tool: "data_lookup", input: '{"metric": "gdp_growth"}' },
            { type: "observation", text: "GDP Growth: 2.8% (Q3 2024, trend: stable)" },
            { type: "final", text: "Based on my analysis of current market data:\n\n• **Economic Growth:** GDP at 2.8%, suggesting a resilient economy\n• **Inflation:** Core PCE at 2.7%, trending toward the Fed's 2% target\n• **Market Performance:** S&P 500 up 24.2% in 2024\n• **Outlook:** Conditions suggest continued moderate growth with easing monetary policy\n\nThe data points to a soft landing scenario, though investors should remain vigilant about geopolitical risks and valuation levels." }
        ]
    }
};

// ============================================= //
// Chat Functionality                             //
// ============================================= //

const chatMessages = document.getElementById('chat-messages');
const chatInput = document.getElementById('chat-input');
const sendBtn = document.getElementById('send-btn');

function selectResponse(query) {
    const q = query.toLowerCase();
    if (q.includes('nvda') || q.includes('nvidia') || q.includes('valuation')) return AGENT_RESPONSES.nvda;
    if (q.includes('risk') || q.includes('portfolio')) return AGENT_RESPONSES.risk;
    if (q.includes('cagr') || q.includes('compound') || q.includes('grew from')) return AGENT_RESPONSES.cagr;
    return AGENT_RESPONSES.default;
}

function addMessage(html, type) {
    const div = document.createElement('div');
    div.className = `message ${type}-message`;
    div.innerHTML = `<div class="message-content">${html}</div>`;
    chatMessages.appendChild(div);
    chatMessages.scrollTop = chatMessages.scrollHeight;
    return div;
}

function addTypingIndicator() {
    const div = document.createElement('div');
    div.className = 'message agent-message';
    div.id = 'typing-indicator';
    div.innerHTML = `<div class="message-content"><div class="typing-indicator"><span></span><span></span><span></span></div></div>`;
    chatMessages.appendChild(div);
    chatMessages.scrollTop = chatMessages.scrollHeight;
    return div;
}

function removeTypingIndicator() {
    const el = document.getElementById('typing-indicator');
    if (el) el.remove();
}

function formatStepHTML(step) {
    if (step.type === 'thought') {
        return `<div class="thought-step thought"><span class="step-label">💭 Thought</span><div class="step-text">${step.text}</div></div>`;
    } else if (step.type === 'action') {
        return `<div class="thought-step action"><span class="step-label">🔧 Action: ${step.tool}</span><div class="step-text"><code>${step.input}</code></div></div>`;
    } else if (step.type === 'observation') {
        return `<div class="thought-step observation"><span class="step-label">👁 Observation</span><div class="step-text">${step.text}</div></div>`;
    } else if (step.type === 'final') {
        return `<div class="thought-step final"><span class="step-label">✅ Final Answer</span><div class="step-text">${step.text.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>').replace(/\n/g, '<br>')}</div></div>`;
    }
    return '';
}

async function simulateAgent(query) {
    // Add user message
    addMessage(`<p>${query}</p>`, 'user');

    // Show typing
    addTypingIndicator();

    const response = selectResponse(query);
    let stepsHTML = '';

    for (let i = 0; i < response.steps.length; i++) {
        await sleep(600 + Math.random() * 400);
        stepsHTML += formatStepHTML(response.steps[i]);
        removeTypingIndicator();
        
        // Show accumulated steps
        const msgDiv = document.querySelector('.agent-steps-live');
        if (msgDiv) {
            msgDiv.innerHTML = stepsHTML;
        } else {
            const msg = addMessage(`<div class="agent-steps-live">${stepsHTML}</div>`, 'agent');
        }
        chatMessages.scrollTop = chatMessages.scrollHeight;

        // Show typing for next step
        if (i < response.steps.length - 1) {
            addTypingIndicator();
        }
    }
}

function sleep(ms) {
    return new Promise(resolve => setTimeout(resolve, ms));
}

// Event listeners
sendBtn.addEventListener('click', () => {
    const query = chatInput.value.trim();
    if (query) {
        chatInput.value = '';
        simulateAgent(query);
    }
});

chatInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') {
        const query = chatInput.value.trim();
        if (query) {
            chatInput.value = '';
            simulateAgent(query);
        }
    }
});

// Sample query buttons
document.querySelectorAll('.sample-btn').forEach(btn => {
    btn.addEventListener('click', () => {
        const query = btn.dataset.query;
        chatInput.value = '';
        simulateAgent(query);
    });
});

// ============================================= //
// Charts                                         //
// ============================================= //

function initCharts() {
    // Chart.js global config for dark theme
    Chart.defaults.color = '#a0a0b8';
    Chart.defaults.borderColor = 'rgba(255,255,255,0.06)';
    Chart.defaults.font.family = "'Inter', sans-serif";

    // Benchmark Results Bar Chart
    const benchCtx = document.getElementById('benchmark-chart');
    if (benchCtx) {
        new Chart(benchCtx, {
            type: 'bar',
            data: {
                labels: ['F001', 'F002', 'F003', 'F004', 'F005', 'F006', 'F007', 'F008', 'F009', 'F010'],
                datasets: [{
                    label: 'F1 Score',
                    data: [0.85, 0.92, 0.68, 0.88, 0.55, 0.78, 0.91, 0.82, 0.62, 0.74],
                    backgroundColor: (ctx) => {
                        const gradient = ctx.chart.ctx.createLinearGradient(0, 0, 0, 250);
                        gradient.addColorStop(0, 'rgba(99, 102, 241, 0.8)');
                        gradient.addColorStop(1, 'rgba(6, 182, 212, 0.3)');
                        return gradient;
                    },
                    borderRadius: 6,
                    borderSkipped: false,
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { display: false },
                    tooltip: {
                        backgroundColor: '#16161f',
                        borderColor: 'rgba(99, 102, 241, 0.3)',
                        borderWidth: 1,
                        padding: 12,
                        titleFont: { weight: '600' },
                        callbacks: {
                            title: (items) => `Question ${items[0].label}`,
                            label: (item) => `F1 Score: ${(item.raw * 100).toFixed(1)}%`
                        }
                    }
                },
                scales: {
                    y: {
                        beginAtZero: true,
                        max: 1,
                        ticks: { callback: v => (v * 100) + '%' },
                        grid: { color: 'rgba(255,255,255,0.03)' }
                    },
                    x: {
                        grid: { display: false }
                    }
                }
            }
        });
    }

    // Category Performance Radar Chart
    const catCtx = document.getElementById('category-chart');
    if (catCtx) {
        new Chart(catCtx, {
            type: 'radar',
            data: {
                labels: ['Financial Math', 'Valuation', 'Portfolio', 'Macro', 'AI-Finance'],
                datasets: [{
                    label: 'Performance',
                    data: [88, 82, 75, 65, 72],
                    borderColor: '#6366f1',
                    backgroundColor: 'rgba(99, 102, 241, 0.15)',
                    pointBackgroundColor: '#6366f1',
                    pointBorderColor: '#6366f1',
                    pointRadius: 5,
                    pointHoverRadius: 7,
                    borderWidth: 2,
                }, {
                    label: 'Baseline',
                    data: [55, 50, 48, 42, 38],
                    borderColor: 'rgba(160, 160, 184, 0.4)',
                    backgroundColor: 'rgba(160, 160, 184, 0.05)',
                    pointBackgroundColor: 'rgba(160, 160, 184, 0.4)',
                    pointBorderColor: 'rgba(160, 160, 184, 0.4)',
                    pointRadius: 3,
                    borderWidth: 1,
                    borderDash: [5, 5],
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: {
                        position: 'bottom',
                        labels: {
                            usePointStyle: true,
                            pointStyle: 'circle',
                            padding: 20,
                        }
                    },
                    tooltip: {
                        backgroundColor: '#16161f',
                        borderColor: 'rgba(99, 102, 241, 0.3)',
                        borderWidth: 1,
                        padding: 12,
                        callbacks: {
                            label: (item) => `${item.dataset.label}: ${item.raw}%`
                        }
                    }
                },
                scales: {
                    r: {
                        beginAtZero: true,
                        max: 100,
                        ticks: { display: false },
                        grid: { color: 'rgba(255,255,255,0.05)' },
                        pointLabels: {
                            font: { size: 12, weight: '500' },
                            color: '#a0a0b8'
                        },
                        angleLines: { color: 'rgba(255,255,255,0.05)' }
                    }
                }
            }
        });
    }
}

// ============================================= //
// Scroll Animations                              //
// ============================================= //

function initScrollAnimations() {
    const elements = document.querySelectorAll(
        '.section-header, .pipeline-step, .eval-card, .arch-layer'
    );

    const observer = new IntersectionObserver((entries) => {
        entries.forEach(entry => {
            if (entry.isIntersecting) {
                entry.target.classList.add('visible');
            }
        });
    }, {
        threshold: 0.1,
        rootMargin: '0px 0px -50px 0px'
    });

    elements.forEach(el => observer.observe(el));
}

// ============================================= //
// Navbar Scroll Effect                           //
// ============================================= //

function initNavbar() {
    const navbar = document.getElementById('navbar');
    window.addEventListener('scroll', () => {
        if (window.scrollY > 50) {
            navbar.classList.add('scrolled');
        } else {
            navbar.classList.remove('scrolled');
        }
    });
}

// ============================================= //
// Counter Animation                              //
// ============================================= //

function animateCounters() {
    const counters = document.querySelectorAll('.stat-value');
    counters.forEach(counter => {
        const target = parseInt(counter.textContent);
        let current = 0;
        const increment = target / 30;
        const timer = setInterval(() => {
            current += increment;
            if (current >= target) {
                counter.textContent = target;
                clearInterval(timer);
            } else {
                counter.textContent = Math.ceil(current);
            }
        }, 50);
    });
}

// ============================================= //
// SVG Gradient for Metric Rings                  //
// ============================================= //

function addSVGGradient() {
    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    svg.setAttribute('width', '0');
    svg.setAttribute('height', '0');
    svg.style.position = 'absolute';
    svg.innerHTML = `
        <defs>
            <linearGradient id="ring-gradient" x1="0%" y1="0%" x2="100%" y2="100%">
                <stop offset="0%" stop-color="#6366f1"/>
                <stop offset="100%" stop-color="#06b6d4"/>
            </linearGradient>
        </defs>
    `;
    document.body.prepend(svg);
}

// ============================================= //
// Initialize                                     //
// ============================================= //

document.addEventListener('DOMContentLoaded', () => {
    addSVGGradient();
    initNavbar();
    initScrollAnimations();
    animateCounters();
    
    // Initialize charts after Chart.js loads
    if (typeof Chart !== 'undefined') {
        initCharts();
    } else {
        // Wait for Chart.js CDN to load
        const checkChart = setInterval(() => {
            if (typeof Chart !== 'undefined') {
                clearInterval(checkChart);
                initCharts();
            }
        }, 100);
    }
});
