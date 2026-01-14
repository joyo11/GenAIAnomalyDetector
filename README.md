# GenAI Risk and Anomaly Detector

🎯 **Purpose**: Detects abnormal changes in business KPIs and generates executive risk memos with recommended actions.

## Features

- **Month-over-Month Analysis**: Computes changes for Revenue, Costs, Customer Churn, and New Customers
- **Anomaly Detection**: Flags risks using configurable thresholds
- **Risk Register**: Structured CSV output with severity levels and business impact
- **Executive Memo**: AI-generated risk memo with analysis and recommendations
- **Visualization**: Charts highlighting anomaly months

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Set OpenAI API key (optional, for LLM-generated memos):
```bash
export OPENAI_API_KEY="your-api-key-here"
```

If no API key is provided, the script will generate a fallback memo without LLM.

## Usage

```bash
python risk_anomaly_detector.py
```

## Input

- **business_data.csv**: CSV file with columns:
  - `Month`: Month identifier (e.g., "2024-01")
  - `Revenue`: Monthly revenue
  - `Costs`: Monthly costs
  - `Customer_Churn`: Churn percentage
  - `New_Customers`: Number of new customers

## Output

1. **risk_register.csv**: Structured risk register with:
   - Month
   - Metric
   - Change
   - Severity (Low/Medium/High)
   - Business Impact
   - Likely Causes
   - Suggested Actions

2. **executive_risk_memo.md**: Executive memo containing:
   - Executive Summary
   - Top Risks (ranked)
   - Root Cause Hypotheses
   - Recommended Actions
   - Next Data Requests

3. **anomaly_chart.png**: Visualization of anomalies across all metrics

## Anomaly Thresholds

- **Revenue**: Drop > 8% MoM
- **Costs**: Increase > 8% MoM
- **Churn**: Increase > 0.4 percentage points MoM
- **New Customers**: Drop > 10% MoM

## Severity Levels

- **High**: Change ≥ 15% (or ≥ 1.0 pts for Churn)
- **Medium**: Change ≥ 10% (or ≥ 0.6 pts for Churn)
- **Low**: Change below Medium threshold

