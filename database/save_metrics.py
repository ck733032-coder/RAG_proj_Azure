from sqlalchemy import text

from database.postgres_sql import get_engine


def _to_multiline(value) -> str:
    """
    Convert value to a newline-separated string safely.
    """
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple, set)):
        return "\n".join(str(v) for v in value if v is not None)
    return str(value)


def save_metrics(
    company: str,
    year: int,
    metrics: dict
) -> None:
    """
    Save extracted financial metrics to PostgreSQL.

    Args:
        company: Company name.
        year: Fiscal year.
        metrics: Extracted KPI dictionary.
    """
    engine = get_engine()

    query = """
    INSERT INTO financial_metrics (
        company,
        year,
        revenue,
        net_income,
        operating_income,
        cash_flow,
        total_assets,
        total_liabilities,
        risk_factors,
        growth_drivers
    )
    VALUES (
        :company,
        :year,
        :revenue,
        :net_income,
        :operating_income,
        :cash_flow,
        :total_assets,
        :total_liabilities,
        :risk_factors,
        :growth_drivers
    )
    """

    risk_raw = metrics.get("Top Risk Factors")
    if risk_raw is None:
        risk_raw = metrics.get("risk_factors")

    growth_raw = metrics.get("Top Growth Drivers")
    if growth_raw is None:
        growth_raw = metrics.get("growth_drivers")

    params = {
        "company": company,
        "year": str(year),
        "revenue": metrics.get("Revenue") or metrics.get("revenue"),
        "net_income": metrics.get("Net Income") or metrics.get("net_income"),
        "operating_income": metrics.get("Operating Income") or metrics.get("operating_income"),
        "cash_flow": metrics.get("Cash Flow from Operating Activities") or metrics.get("cash_flow"),
        "total_assets": metrics.get("Total Assets") or metrics.get("total_assets"),
        "total_liabilities": metrics.get("Total Liabilities") or metrics.get("total_liabilities"),
        "risk_factors": _to_multiline(risk_raw),
        "growth_drivers": _to_multiline(growth_raw)
    }

    with engine.begin() as connection:
        connection.execute(text(query), params)

    print(f"Successfully saved metrics for {company} {year}")


if __name__ == "__main__":
    sample_metrics = {
        "Revenue": "$391,035",
        "Net Income": "$93,736",
        "Operating Income": "$123,216",
        "Cash Flow from Operating Activities": "$118,254",
        "Total Assets": "$364,980",
        "Total Liabilities": "$308,030",
        "Top Risk Factors": [
            "Macroeconomic conditions including inflation, interest rates, and currency fluctuations could materially impact results.",
            "High competition with aggressive pricing, short product life cycles, and rapid technological changes."
        ],
        "Top Growth Drivers": [
            "Increased Services revenue from advertising, App Store, and cloud services.",
            "Higher Mac sales driven by increased laptop demand."
        ]
    }

    save_metrics(
        company="Apple",
        year=2024,
        metrics=sample_metrics
    )