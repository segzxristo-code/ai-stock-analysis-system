import os
from datetime import datetime
import pandas as pd
import requests
from docx import Document

# Load API key securely from environment variable
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")

# FY2024 Financial Metrics Dataset
STOCK_DATA = {
    "AAPL": {
        "name": "Apple Inc.",
        "ratios": {
            "Balance Sheet Date": "2024-09-30",
            "Income Statement Date": "2024-09-30",
            "Cash Flow Date": "2024-09-30",
            "Current Ratio": 1.07,
            "Quick Ratio": 0.95,
            "Cash Ratio": 0.25,
            "Debt-to-Equity Ratio": 1.97,
            "Debt-to-Assets Ratio": 0.32,
            "Book Value per Share (BVPS)": 4.25,
            "Return on Equity (ROE)": 1.47,
            "Return on Assets (ROA)": 0.22,
            "Net Margin": 0.236,
            "EPS": 6.11,
            "Revenue": 391035000000,
            "Net Income": 93736000000,
            "Free Cash Flow": 110543000000,
        },
    },
    "TSLA": {
        "name": "Tesla Inc.",
        "ratios": {
            "Balance Sheet Date": "2024-09-30",
            "Income Statement Date": "2024-09-30",
            "Cash Flow Date": "2024-09-30",
            "Current Ratio": 1.84,
            "Quick Ratio": 1.42,
            "Cash Ratio": 0.52,
            "Debt-to-Equity Ratio": 0.18,
            "Debt-to-Assets Ratio": 0.12,
            "Book Value per Share (BVPS)": 24.50,
            "Return on Equity (ROE)": 0.19,
            "Return on Assets (ROA)": 0.08,
            "Net Margin": 0.12,
            "EPS": 3.65,
            "Revenue": 95318000000,
            "Net Income": 14974000000,
            "Free Cash Flow": 8900000000,
        },
    },
    "MSFT": {
        "name": "Microsoft Corporation",
        "ratios": {
            "Balance Sheet Date": "2024-06-30",
            "Income Statement Date": "2024-06-30",
            "Cash Flow Date": "2024-06-30",
            "Current Ratio": 1.27,
            "Quick Ratio": 1.25,
            "Cash Ratio": 0.45,
            "Debt-to-Equity Ratio": 0.41,
            "Debt-to-Assets Ratio": 0.22,
            "Book Value per Share (BVPS)": 35.80,
            "Return on Equity (ROE)": 0.36,
            "Return on Assets (ROA)": 0.18,
            "Net Margin": 0.36,
            "EPS": 11.80,
            "Revenue": 245122000000,
            "Net Income": 88136000000,
            "Free Cash Flow": 74076000000,
        },
    },
    "GOOGL": {
        "name": "Alphabet Inc.",
        "ratios": {
            "Balance Sheet Date": "2024-09-30",
            "Income Statement Date": "2024-09-30",
            "Cash Flow Date": "2024-09-30",
            "Current Ratio": 2.74,
            "Quick Ratio": 2.72,
            "Cash Ratio": 1.25,
            "Debt-to-Equity Ratio": 0.12,
            "Debt-to-Assets Ratio": 0.06,
            "Book Value per Share (BVPS)": 28.15,
            "Return on Equity (ROE)": 0.29,
            "Return on Assets (ROA)": 0.19,
            "Net Margin": 0.27,
            "EPS": 7.52,
            "Revenue": 307394000000,
            "Net Income": 73795000000,
            "Free Cash Flow": 69495000000,
        },
    },
}


def format_number(value):
    """Format large financial values for readability."""
    if value is None or pd.isna(value):
        return "N/A"
    if isinstance(value, (int, float)):
        if abs(value) >= 1e12:
            return f"${value / 1e12:.2f}T"
        if abs(value) >= 1e9:
            return f"${value / 1e9:.2f}B"
        if abs(value) >= 1e6:
            return f"${value / 1e6:.2f}M"
        if abs(value) >= 1e3:
            return f"${value / 1e3:.2f}K"
        return f"${value:.2f}" if value > 1 else f"{value:.3f}"
    return str(value)


def format_percentage(value):
    """Format decimal ratios as percentages."""
    if value is None or pd.isna(value):
        return "N/A"
    if isinstance(value, (int, float)):
        return f"{value * 100:.2f}%" if abs(value) < 10 else f"{value:.2f}%"
    return str(value)


def generate_ai_analysis(ticker_symbol: str, ratios: dict, api_key: str) -> str:
    """Generate automated fundamental analysis via DeepSeek-R1 on OpenRouter."""
    if not api_key:
        return "Error: OPENROUTER_API_KEY environment variable is not set."

    api_url = "https://openrouter.ai/api/v1/chat/completions"
    prompt = f"""
    Analyze the following financial ratios for {ticker_symbol}:

    - Current Ratio: {format_number(ratios['Current Ratio'])}
    - Quick Ratio: {format_number(ratios['Quick Ratio'])}
    - Debt-to-Equity: {format_number(ratios['Debt-to-Equity Ratio'])}
    - ROE: {format_percentage(ratios['Return on Equity (ROE)'])}
    - ROA: {format_percentage(ratios['Return on Assets (ROA)'])}
    - Net Margin: {format_percentage(ratios['Net Margin'])}

    Provide a clear analysis with:
    1. Strengths and weaknesses of the company's financial position
    2. Reasons to consider buying the stock
    3. Reasons to be cautious

    Use bullet points (at least 5) covering liquidity, profitability, and risk.
    """

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": "deepseek/deepseek-r1",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.7,
    }

    try:
        response = requests.post(api_url, json=payload, headers=headers, timeout=30)
        if response.status_code == 200:
            return response.json()["choices"][0]["message"]["content"].strip()
        return f"API Error: {response.status_code}. {response.text}"
    except Exception as exc:
        return f"Error generating AI analysis: {exc}"


def print_financial_data(ticker: str, company_name: str, ratios: dict):
    """Display formatted financial metrics in the console."""
    print("\n" + "=" * 80)
    print(f"FINANCIAL ANALYSIS: {ticker} - {company_name}")
    print("=" * 80)
    print(f"\nStatement Dates: Balance Sheet ({ratios['Balance Sheet Date']}) | Income ({ratios['Income Statement Date']})")
    print(f"Revenue: {format_number(ratios['Revenue'])} | Net Income: {format_number(ratios['Net Income'])} | FCF: {format_number(ratios['Free Cash Flow'])}")
    print(f"ROE: {format_percentage(ratios['Return on Equity (ROE)'])} | ROA: {format_percentage(ratios['Return on Assets (ROA)'])} | Net Margin: {format_percentage(ratios['Net Margin'])}")
    print(f"Current Ratio: {ratios['Current Ratio']:.2f}x | Quick Ratio: {ratios['Quick Ratio']:.2f}x | Cash Ratio: {ratios['Cash Ratio']:.2f}x")
    print(f"Debt-to-Equity: {ratios['Debt-to-Equity Ratio']:.2f}x | Debt-to-Assets: {ratios['Debt-to-Assets Ratio']:.2f}x")


def create_docx_report(ticker_symbol: str, company_name: str, ratios: dict, analysis: str) -> str:
    """Export financial metrics and AI analysis to a Word document."""
    doc = Document()
    doc.add_heading(f"Financial Analysis: {ticker_symbol} - {company_name}", 0)

    doc.add_heading("Statement Dates", level=1)
    doc.add_paragraph(f"Balance Sheet: {ratios['Balance Sheet Date']}")
    doc.add_paragraph(f"Income Statement: {ratios['Income Statement Date']}")
    doc.add_paragraph(f"Cash Flow: {ratios['Cash Flow Date']}")

    doc.add_heading("Financial Metrics", level=1)
    table = doc.add_table(rows=1, cols=2)
    table.style = "Table Grid"
    hdr_cells = table.rows[0].cells
    hdr_cells[0].text = "Metric"
    hdr_cells[1].text = "Value"

    metrics = [
        ("Revenue", format_number(ratios["Revenue"])),
        ("Net Income", format_number(ratios["Net Income"])),
        ("EPS", format_number(ratios["EPS"])),
        ("Free Cash Flow", format_number(ratios["Free Cash Flow"])),
        ("ROE", format_percentage(ratios["Return on Equity (ROE)"])),
        ("ROA", format_percentage(ratios["Return on Assets (ROA)"])),
        ("Net Margin", format_percentage(ratios["Net Margin"])),
        ("Current Ratio", f"{ratios['Current Ratio']:.2f}x"),
        ("Quick Ratio", f"{ratios['Quick Ratio']:.2f}x"),
        ("Debt-to-Equity", f"{ratios['Debt-to-Equity Ratio']:.2f}x"),
    ]

    for metric, value in metrics:
        row_cells = table.add_row().cells
        row_cells[0].text = metric
        row_cells[1].text = str(value)

    doc.add_heading("AI Analysis", level=1)
    doc.add_paragraph(analysis)

    filename = f"{ticker_symbol}_Analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.docx"
    doc.save(filename)
    return filename


def analyze_stock(ticker: str):
    """Run financial ratio analysis and generate a DOCX report for a ticker."""
    if ticker not in STOCK_DATA:
        print(f"Error: Stock ticker '{ticker}' not found. Available: {', '.join(STOCK_DATA.keys())}")
        return None

    stock_info = STOCK_DATA[ticker]
    company_name = stock_info["name"]
    ratios = stock_info["ratios"]

    print_financial_data(ticker, company_name, ratios)
    print("\nGenerating AI-powered analysis...")
    analysis = generate_ai_analysis(ticker, ratios, OPENROUTER_API_KEY)
    print(analysis)

    filename = create_docx_report(ticker, company_name, ratios, analysis)
    print(f"\nReport saved as: {filename}")
    return {"ticker": ticker, "company_name": company_name, "ratios": ratios, "analysis": analysis, "report_file": filename}


if __name__ == "__main__":
    for symbol in ["AAPL", "TSLA", "MSFT", "GOOGL"]:
        analyze_stock(symbol)
