"""
GenAI Risk and Anomaly Detector
Detects abnormal changes in business KPIs and generates executive risk memos.
"""

import pandas as pd
import os
from openai import OpenAI
import matplotlib.pyplot as plt
from datetime import datetime

# Configuration
THRESHOLDS = {
    "Revenue_MoM_%": -8.0,         # drop more than 8%
    "Costs_MoM_%": 8.0,            # increase more than 8%
    "Churn_MoM_pts": 0.4,          # increase more than 0.4 points
    "NewCust_MoM_%": -10.0         # drop more than 10%
}

def severity(metric, value):
    """Assign severity level based on metric and change magnitude."""
    v = abs(value)
    if metric in ["Costs_MoM_%", "Revenue_MoM_%", "NewCust_MoM_%"]:
        if v >= 15: return "High"
        if v >= 10: return "Medium"
        return "Low"
    if metric == "Churn_MoM_pts":
        if v >= 1.0: return "High"
        if v >= 0.6: return "Medium"
        return "Low"
    return "Low"

def impact(metric):
    """Return business impact description for each metric."""
    return {
        "Revenue": "Potential topline slowdown affecting forecast and cash planning.",
        "Costs": "Margin pressure risk and potential operational inefficiency.",
        "Customer_Churn": "Retention risk that can drive future revenue decline.",
        "New_Customers": "Pipeline risk and weaker growth momentum."
    }.get(metric, "Business performance risk.")

def load_and_compute_changes(filepath="business_data.csv"):
    """Load business data and compute month-over-month changes."""
    df = pd.read_csv(filepath)
    
    # Compute MoM changes
    df["Revenue_MoM_%"] = df["Revenue"].pct_change() * 100
    df["Costs_MoM_%"] = df["Costs"].pct_change() * 100
    df["Churn_MoM_pts"] = df["Customer_Churn"].diff()
    df["NewCust_MoM_%"] = df["New_Customers"].pct_change() * 100
    
    return df

def detect_anomalies(df):
    """Flag anomalies based on thresholds and create risk register."""
    events = []
    
    for i, row in df.iterrows():
        if i == 0:  # Skip first row (no previous month to compare)
            continue
        
        # Revenue anomaly check
        if row["Revenue_MoM_%"] <= THRESHOLDS["Revenue_MoM_%"]:
            events.append({
                "Month": row["Month"],
                "Metric": "Revenue",
                "Change": round(row["Revenue_MoM_%"], 2),
                "Severity": severity("Revenue_MoM_%", row["Revenue_MoM_%"])
            })
        
        # Costs anomaly check
        if row["Costs_MoM_%"] >= THRESHOLDS["Costs_MoM_%"]:
            events.append({
                "Month": row["Month"],
                "Metric": "Costs",
                "Change": round(row["Costs_MoM_%"], 2),
                "Severity": severity("Costs_MoM_%", row["Costs_MoM_%"])
            })
        
        # Churn anomaly check
        if row["Churn_MoM_pts"] >= THRESHOLDS["Churn_MoM_pts"]:
            events.append({
                "Month": row["Month"],
                "Metric": "Customer_Churn",
                "Change": round(row["Churn_MoM_pts"], 2),
                "Severity": severity("Churn_MoM_pts", row["Churn_MoM_pts"])
            })
        
        # New Customers anomaly check
        if row["NewCust_MoM_%"] <= THRESHOLDS["NewCust_MoM_%"]:
            events.append({
                "Month": row["Month"],
                "Metric": "New_Customers",
                "Change": round(row["NewCust_MoM_%"], 2),
                "Severity": severity("NewCust_MoM_%", row["NewCust_MoM_%"])
            })
    
    # Create risk register DataFrame
    risk_df = pd.DataFrame(events)
    
    if len(risk_df) == 0:
        print("No anomalies detected.")
        return risk_df
    
    # Add consulting fields
    risk_df["Business_Impact"] = risk_df["Metric"].map(impact)
    risk_df["Likely_Causes"] = "Pricing, seasonality, product issues, channel mix, operational changes."
    risk_df["Suggested_Actions"] = "Investigate drivers, validate data, propose mitigation plan."
    
    # Reorder columns
    risk_df = risk_df[["Month", "Metric", "Change", "Severity", "Business_Impact", "Likely_Causes", "Suggested_Actions"]]
    
    return risk_df

def generate_executive_memo(risk_df, api_key=None):
    """Generate executive risk memo using LLM."""
    if len(risk_df) == 0:
        return "# Executive Risk Memo\n\nNo anomalies detected in the reporting period."
    
    # Prepare risk register data for LLM
    risk_data = risk_df.to_dict('records')
    
    # Create prompt
    prompt = f"""You are a senior business consultant analyzing a risk register. Generate a professional executive risk memo.

Risk Register Data:
{risk_data}

Please provide a structured memo with the following sections:

1. **Executive Summary** (3 bullet points)
   - Key findings at a glance
   - Overall risk level
   - Immediate concerns

2. **Top Risks** (ranked High to Low by severity)
   - List each risk with month, metric, and change value
   - Prioritize by severity level

3. **Root Cause Hypotheses**
   - Analyze patterns across the anomalies
   - Suggest likely interconnected causes
   - Consider business context

4. **Recommended Actions** (3 to 5 specific actions)
   - Immediate steps to take
   - Investigation priorities
   - Mitigation strategies

5. **Next Data Requests**
   - What additional data would help diagnose these issues?
   - Specific metrics or reports to request
   - Timeframes for analysis

Format the output as a clean markdown document suitable for executive presentation."""

    # Initialize OpenAI client
    if api_key:
        client = OpenAI(api_key=api_key)
    else:
        # Try to get from environment variable
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            print("Warning: OPENAI_API_KEY not found. Generating memo without LLM.")
            return generate_fallback_memo(risk_df)
        client = OpenAI(api_key=api_key)
    
    try:
        response = client.chat.completions.create(
            model="gpt-4",
            messages=[
                {"role": "system", "content": "You are a senior business consultant specializing in risk analysis and executive reporting."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.7,
            max_tokens=2000
        )
        
        memo = response.choices[0].message.content
        return memo
    except Exception as e:
        print(f"Error calling OpenAI API: {e}")
        print("Generating fallback memo...")
        return generate_fallback_memo(risk_df)

def generate_fallback_memo(risk_df):
    """Generate a memo without LLM if API is unavailable."""
    memo = f"""# Executive Risk Memo
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## Executive Summary
- {len(risk_df)} anomaly events detected across {risk_df['Month'].nunique()} months
- {len(risk_df[risk_df['Severity'] == 'High'])} high-severity risks identified
- Immediate attention required for {', '.join(risk_df[risk_df['Severity'] == 'High']['Metric'].unique())}

## Top Risks (Ranked by Severity)

### High Severity Risks
"""
    
    high_risks = risk_df[risk_df['Severity'] == 'High']
    for _, row in high_risks.iterrows():
        memo += f"- **{row['Month']} - {row['Metric']}**: Change of {row['Change']} ({row['Business_Impact']})\n"
    
    memo += "\n### Medium Severity Risks\n"
    medium_risks = risk_df[risk_df['Severity'] == 'Medium']
    for _, row in medium_risks.iterrows():
        memo += f"- **{row['Month']} - {row['Metric']}**: Change of {row['Change']} ({row['Business_Impact']})\n"
    
    memo += "\n### Low Severity Risks\n"
    low_risks = risk_df[risk_df['Severity'] == 'Low']
    for _, row in low_risks.iterrows():
        memo += f"- **{row['Month']} - {row['Metric']}**: Change of {row['Change']} ({row['Business_Impact']})\n"
    
    memo += f"""
## Root Cause Hypotheses
Based on the detected anomalies, likely causes include:
- Pricing strategy changes or competitive pressure
- Seasonal variations not accounted for in planning
- Product or service quality issues affecting retention
- Channel mix shifts or marketing effectiveness changes
- Operational inefficiencies or cost structure changes

## Recommended Actions
1. **Immediate Investigation**: Validate data accuracy and investigate root causes for high-severity risks
2. **Data Validation**: Cross-reference with operational data and external factors
3. **Mitigation Planning**: Develop action plans for each identified risk area
4. **Monitoring**: Increase frequency of KPI tracking for affected metrics
5. **Stakeholder Communication**: Brief leadership on findings and proposed actions

## Next Data Requests
To deepen the analysis, request:
- Customer segmentation data by cohort
- Product/service performance metrics
- Marketing campaign effectiveness data
- Competitive intelligence reports
- Operational efficiency metrics
- Historical seasonal patterns
"""
    
    return memo

def create_anomaly_chart(df, risk_df, output_path="anomaly_chart.png"):
    """Create a visualization highlighting anomaly months."""
    if len(risk_df) == 0:
        print("No anomalies to chart.")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Business KPI Anomalies Detection', fontsize=16, fontweight='bold')
    
    # Get anomaly months per metric
    anomaly_months = {}
    for _, row in risk_df.iterrows():
        metric = row['Metric']
        month = row['Month']
        if metric not in anomaly_months:
            anomaly_months[metric] = []
        anomaly_months[metric].append(month)
    
    # Revenue chart
    ax1 = axes[0, 0]
    ax1.plot(df['Month'], df['Revenue'], marker='o', linewidth=2, label='Revenue')
    revenue_anomalies = [m for m in anomaly_months.get('Revenue', [])]
    if revenue_anomalies:
        anomaly_data = df[df['Month'].isin(revenue_anomalies)]
        ax1.scatter(anomaly_data['Month'], anomaly_data['Revenue'], 
                   color='red', s=200, marker='X', label='Anomaly', zorder=5)
    ax1.set_title('Revenue with Anomalies', fontweight='bold')
    ax1.set_xlabel('Month')
    ax1.set_ylabel('Revenue')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    # Costs chart
    ax2 = axes[0, 1]
    ax2.plot(df['Month'], df['Costs'], marker='o', linewidth=2, label='Costs', color='orange')
    costs_anomalies = [m for m in anomaly_months.get('Costs', [])]
    if costs_anomalies:
        anomaly_data = df[df['Month'].isin(costs_anomalies)]
        ax2.scatter(anomaly_data['Month'], anomaly_data['Costs'], 
                   color='red', s=200, marker='X', label='Anomaly', zorder=5)
    ax2.set_title('Costs with Anomalies', fontweight='bold')
    ax2.set_xlabel('Month')
    ax2.set_ylabel('Costs')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    # Churn chart
    ax3 = axes[1, 0]
    ax3.plot(df['Month'], df['Customer_Churn'], marker='o', linewidth=2, label='Churn %', color='purple')
    churn_anomalies = [m for m in anomaly_months.get('Customer_Churn', [])]
    if churn_anomalies:
        anomaly_data = df[df['Month'].isin(churn_anomalies)]
        ax3.scatter(anomaly_data['Month'], anomaly_data['Customer_Churn'], 
                   color='red', s=200, marker='X', label='Anomaly', zorder=5)
    ax3.set_title('Customer Churn with Anomalies', fontweight='bold')
    ax3.set_xlabel('Month')
    ax3.set_ylabel('Churn %')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    plt.setp(ax3.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    # New Customers chart
    ax4 = axes[1, 1]
    ax4.plot(df['Month'], df['New_Customers'], marker='o', linewidth=2, label='New Customers', color='green')
    newcust_anomalies = [m for m in anomaly_months.get('New_Customers', [])]
    if newcust_anomalies:
        anomaly_data = df[df['Month'].isin(newcust_anomalies)]
        ax4.scatter(anomaly_data['Month'], anomaly_data['New_Customers'], 
                   color='red', s=200, marker='X', label='Anomaly', zorder=5)
    ax4.set_title('New Customers with Anomalies', fontweight='bold')
    ax4.set_xlabel('Month')
    ax4.set_ylabel('New Customers')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    plt.setp(ax4.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Chart saved to {output_path}")
    plt.close()

def main():
    """Main execution function."""
    print("=" * 60)
    print("GenAI Risk and Anomaly Detector")
    print("=" * 60)
    
    # Step 1: Load and compute changes
    print("\nStep 1: Loading business data and computing MoM changes...")
    df = load_and_compute_changes("business_data.csv")
    print(f"Loaded {len(df)} months of data")
    
    # Step 2: Detect anomalies
    print("\nStep 2: Detecting anomalies...")
    risk_df = detect_anomalies(df)
    
    if len(risk_df) == 0:
        print("No anomalies detected. Exiting.")
        return
    
    print(f"Detected {len(risk_df)} anomaly events")
    
    # Step 3: Save risk register
    print("\nStep 3: Saving risk register...")
    risk_df.to_csv("risk_register.csv", index=False)
    print(f"Saved risk_register.csv with {len(risk_df)} flagged events")
    
    # Step 4: Generate executive memo
    print("\nStep 4: Generating executive risk memo...")
    api_key = os.getenv("OPENAI_API_KEY")
    memo = generate_executive_memo(risk_df, api_key=api_key)
    
    # Step 5: Save memo
    print("\nStep 5: Saving executive memo...")
    with open("executive_risk_memo.md", "w") as f:
        f.write(memo)
    print("Saved executive_risk_memo.md")
    
    # Optional: Create chart
    print("\nCreating anomaly visualization chart...")
    create_anomaly_chart(df, risk_df, "anomaly_chart.png")
    
    print("\n" + "=" * 60)
    print("Analysis complete!")
    print("=" * 60)
    print("\nOutput files:")
    print("  - risk_register.csv")
    print("  - executive_risk_memo.md")
    print("  - anomaly_chart.png")

if __name__ == "__main__":
    main()

