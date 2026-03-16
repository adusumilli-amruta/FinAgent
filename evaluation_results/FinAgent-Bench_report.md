# Evaluation Report: FinAgent-Bench

## Summary
- **Total Questions**: 10
- **Pass Rate**: 0.0%
- **Avg Latency**: 0.00s

## Aggregate Metrics
| Metric | Score |
|--------|-------|
| Avg Exact Match | 0.000 |
| Avg F1 | 0.061 |
| Avg Numerical Accuracy | 0.033 |

## Per-Question Results

### ❌ fin_001
**Q**: If a company's revenue grew from $50M to $72M over 3 years, what is the CAGR?
**Expected**: 12.9%
**Predicted**: Based on the retrieved financial documents, the current market conditions show a mixed outlook. Key indicators suggest:

1. **GDP Growth**: Q3 2024 GDP growth came in at 2.8%, slightly above consensus
**Steps**: 4 | **Tools**: document_search, data_lookup, calculator
**Metrics**: exact_match: 0.000 | f1: 0.000 | numerical_accuracy: 0.000

### ❌ fin_002
**Q**: A company has a stock price of $150 and EPS of $6.25. What is its P/E ratio and how does it compare to the S&P 500 average of 22x?
**Expected**: The P/E ratio is 24x (150/6.25), which is approximately 9% above the S&P 500 average of 22x, suggesting a slight premium valuation.
**Predicted**: Based on the retrieved financial documents, the current market conditions show a mixed outlook. Key indicators suggest:

1. **GDP Growth**: Q3 2024 GDP growth came in at 2.8%, slightly above consensus
**Steps**: 4 | **Tools**: document_search, data_lookup, calculator
**Metrics**: exact_match: 0.000 | f1: 0.114 | numerical_accuracy: 0.000

### ❌ fin_003
**Q**: Given a portfolio with 60% stocks (expected return 10%, std dev 15%) and 40% bonds (expected return 4%, std dev 5%) with a correlation of 0.2, what is the portfolio's expected return?
**Expected**: 7.6%
**Predicted**: Based on the retrieved financial documents, the current market conditions show a mixed outlook. Key indicators suggest:

1. **GDP Growth**: Q3 2024 GDP growth came in at 2.8%, slightly above consensus
**Steps**: 4 | **Tools**: document_search, data_lookup, calculator
**Metrics**: exact_match: 0.000 | f1: 0.000 | numerical_accuracy: 0.000

### ❌ fin_004
**Q**: A company reports operating income of $25M, depreciation of $5M, and capital expenditures of $8M. What is its free cash flow (simplified)?
**Expected**: Free cash flow = Operating Income + Depreciation - CapEx = $25M + $5M - $8M = $22M
**Predicted**: Based on the retrieved financial documents, the current market conditions show a mixed outlook. Key indicators suggest:

1. **GDP Growth**: Q3 2024 GDP growth came in at 2.8%, slightly above consensus
**Steps**: 4 | **Tools**: document_search, data_lookup, calculator
**Metrics**: exact_match: 0.000 | f1: 0.000 | numerical_accuracy: 0.000

### ❌ fin_005
**Q**: If the Federal Reserve raises interest rates by 75 basis points, how does this typically affect bond prices, growth stock valuations, and bank profitability? Explain the mechanisms.
**Expected**: Bond prices decrease as yields rise (inverse relationship). Growth stock valuations decline because higher discount rates reduce the present value of future cash flows. Bank profitability generally in
**Predicted**: Based on the retrieved financial documents, the current market conditions show a mixed outlook. Key indicators suggest:

1. **GDP Growth**: Q3 2024 GDP growth came in at 2.8%, slightly above consensus
**Steps**: 4 | **Tools**: document_search, data_lookup, calculator
**Metrics**: exact_match: 0.000 | f1: 0.074 | numerical_accuracy: 0.000

### ❌ fin_006
**Q**: What is the difference between Enterprise Value (EV) and Market Capitalization, and why is EV often preferred for valuation multiples?
**Expected**: EV = Market Cap + Total Debt - Cash. EV is preferred because it represents the total value of a business regardless of capital structure, making it more suitable for comparing companies with different
**Predicted**: Based on the retrieved financial documents, the current market conditions show a mixed outlook. Key indicators suggest:

1. **GDP Growth**: Q3 2024 GDP growth came in at 2.8%, slightly above consensus
**Steps**: 4 | **Tools**: document_search, data_lookup, calculator
**Metrics**: exact_match: 0.000 | f1: 0.100 | numerical_accuracy: 0.000

### ❌ fin_007
**Q**: Calculate the Sharpe Ratio for a portfolio with 12% return, 3% risk-free rate, and 18% standard deviation.
**Expected**: 0.50
**Predicted**: Based on the retrieved financial documents, the current market conditions show a mixed outlook. Key indicators suggest:

1. **GDP Growth**: Q3 2024 GDP growth came in at 2.8%, slightly above consensus
**Steps**: 4 | **Tools**: document_search, data_lookup, calculator
**Metrics**: exact_match: 0.000 | f1: 0.000 | numerical_accuracy: 0.000

### ❌ fin_008
**Q**: A company's total debt is $200M and total equity is $500M. What is the Debt/Equity ratio and what does it imply about the company's leverage?
**Expected**: D/E = 0.4x. This indicates conservative leverage — the company relies more on equity than debt financing. A ratio below 1.0 generally indicates moderate risk.
**Predicted**: Based on the retrieved financial documents, the current market conditions show a mixed outlook. Key indicators suggest:

1. **GDP Growth**: Q3 2024 GDP growth came in at 2.8%, slightly above consensus
**Steps**: 4 | **Tools**: document_search, data_lookup, calculator
**Metrics**: exact_match: 0.000 | f1: 0.065 | numerical_accuracy: 0.333

### ❌ fin_009
**Q**: Explain how a Retrieval-Augmented Generation (RAG) system can improve financial analysis compared to a standard LLM. Include specific advantages and potential risks.
**Expected**: RAG improves financial analysis by grounding LLM responses in retrieved factual documents, reducing hallucinations on real-time data, enabling citation of specific sources, and staying current with ma
**Predicted**: Based on the retrieved financial documents, the current market conditions show a mixed outlook. Key indicators suggest:

1. **GDP Growth**: Q3 2024 GDP growth came in at 2.8%, slightly above consensus
**Steps**: 4 | **Tools**: document_search, data_lookup, calculator
**Metrics**: exact_match: 0.000 | f1: 0.180 | numerical_accuracy: 0.000

### ❌ fin_010
**Q**: What are the key components of a DCF (Discounted Cash Flow) model and what are its primary assumptions?
**Expected**: Key components: projected free cash flows, discount rate (WACC), terminal value, and growth assumptions. Primary assumptions: future cash flows can be estimated, an appropriate discount rate reflects 
**Predicted**: Based on the retrieved financial documents, the current market conditions show a mixed outlook. Key indicators suggest:

1. **GDP Growth**: Q3 2024 GDP growth came in at 2.8%, slightly above consensus
**Steps**: 4 | **Tools**: document_search, data_lookup, calculator
**Metrics**: exact_match: 0.000 | f1: 0.074 | numerical_accuracy: 0.000
