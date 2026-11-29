"""Study B2 universe rules: metadata exclusions, families and priority (protocol, Study B2).

All decisions here use product metadata (name, structure) or, for the
within-family order, warm-up trading volume; never returns.
"""

import json
import re

BOND = re.compile(r"(?i)\b(Bond|Treasury|T-Bill|TIPS|Muni|Municipal|Tax-Exempt|AMT-Free|Senior Loan|"
                  r"Floating Rate|Preferred|Convertible|MBS|Mortgage-Backed|GNMA|CMBS|Debt|Fixed Income|"
                  r"Short Duration|Ultra Short|Short Maturity|Low Duration|Short Term Bond|Inflation|"
                  r"Corporate|Investment Grade|Fallen Angel|CLO|Aggregate|Income Securities|"
                  r"Government|Agency|Credit|Zero Coupon|Target Duration|Yield Optimized)\b")
COUNTRIES = ("Argentina", "Australia", "Austria", "Belgium", "Brazil", "Canada", "Chile", "China",
             "Colombia", "Denmark", "Finland", "France", "Germany", "Greece", "Hong Kong", "India",
             "Indonesia", "Ireland", "Israel", "Italy", "Japan", "Korea", "Kuwait", "Malaysia",
             "Mexico", "Netherlands", "New Zealand", "Norway", "Peru", "Philippines", "Poland",
             "Qatar", "Saudi", "Singapore", "South Africa", "Spain", "Sweden", "Switzerland",
             "Taiwan", "Thailand", "Turkey", "UAE", "United Kingdom", "Vietnam", "DAX", "Nikkei",
             "JPX", "CSI 300", "CSI 500", "Nifty", "Hang Seng", "Golden Dragon", "ChiNext", "U.K.")
REGION = re.compile(r"(?i)(EAFE|Europe|Eurozone|EURO STOXX|Pacific|Asia|Latin America|Emerging|"
                    r"\bEM\b|ACWI|\bWorld\b|International|Intl|Global|Developed|ex[- ]U\.?S|Africa|"
                    r"\bBIC\b|Kokusai|Frontier|Foreign|All Country)")
SECTOR = re.compile(r"(?i)(Technology|\bTech\b|Software|Semiconductor|Internet|Financial|\bBanks?\b|"
                    r"Banking|Insurance|Broker|Capital Markets|Health|Biotech|Pharma|Medical|Energy|"
                    r"\bOil\b|\bGas\b|Utilities|Industrial|Aerospace|Defense|Transportation|Materials|"
                    r"Metals|Mining|Miners|Steel|Consumer|Retail|Homebuilders|Home Construction|"
                    r"Building|Telecom|Communication|Media|Gaming|Video Game|Leisure|Food|Agribusiness|"
                    r"Water|Clean|Solar|Wind|Uranium|Nuclear|Lithium|Cyber|Cloud|Robotics|Genomic|"
                    r"Innovation|Natural Resources|Jets|Cargo|Rare Earth|Agriculture Producers|"
                    r"Comm Services|Social Media|Payments|Online Retail|Artificial Intelligence|\bAI\b|Esports|"
                    r"Cannabis|Alternative Harvest|Nanotechnology|Private Equity|Data|Aging|"
                    r"Millennial|Environmental|Carbon|Climate|Electrification|Power|Vehicles|"
                    r"Refiners|Spin-Off|IPO|BDC|Business Development|Moat)")
US_BROAD = re.compile(r"(?i)(S&P 500 ETF|S&P 500 Index|S&P500|Total (U\.S\. )?Stock|Total Market|"
                      r"Russell 1000 ETF|Russell 3000|Large-Cap ETF|Large Cap ETF|Dow Jones Industrial|"
                      r"\bDow\b|QQQ|Nasdaq-100|Nasdaq Composite|S&P 100|Mega Cap ETF|Broad Market|"
                      r"Composite Stock|1500 Composite|Dow Jones U\.S\. ETF|MSCI USA ETF|Top 200 ETF|"
                      r"Large-Cap ETF|Core S&P Total)")


def load_rules(path):
    with open(path) as file:
        rules = json.load(file)
    rules["_compiled"] = {reason: [re.compile(p) for p in patterns]
                          for reason, patterns in rules["exclude_patterns"].items()}
    return rules


def exclusion(listing, rules):
    """Reason string if the product is excluded by metadata, else None."""
    if listing.symbol in rules["manual_exclusions"]:
        return "manual: " + rules["manual_exclusions"][listing.symbol]
    if listing.structure in rules["exclude_structures"]:
        return "structure: " + listing.structure
    for reason, patterns in rules["_compiled"].items():
        if any(p.search(listing.name) for p in patterns):
            return reason
    return None


def _bond_family(name):
    if re.search(r"(?i)International|Intl|Emerging|\bEM\b|Global|Euro |China|ex-US|ex-U\.S\.", name):
        return "bond_international"
    if re.search(r"(?i)Muni|Municipal|Tax-Exempt|AMT-Free", name):
        return "bond_muni"
    if re.search(r"(?i)TIPS|Inflation", name):
        return "bond_inflation"
    if re.search(r"(?i)High Yield|Senior Loan|Fallen Angel|\bCLO\b|Loan", name):
        return "bond_high_yield"
    if re.search(r"(?i)Treasury|T-Bill|Government|Zero Coupon", name):
        return "bond_treasury"
    if re.search(r"(?i)Corporate|Investment Grade|Credit", name):
        return "bond_corporate"
    return "bond_other"


def classify(listing, rules):
    """Family by keyword rules on the name (first match wins), or None."""
    if listing.symbol in rules["manual_families"]:
        return rules["manual_families"][listing.symbol]
    name = re.sub(r"^Global X ", "", listing.name)
    if re.search(r"(?i)CurrencyShares|USD Index|Dollar Bullish|Currency Strategy", name):
        return "currencies"
    if re.search(r"(?i)Miners|Explorers|Mining", name):
        return "equity_sector_theme"
    if re.search(r"(?i)\b(Gold|Silver|Platinum|Palladium|Precious Metals)\b", name) and not BOND.search(name):
        return "precious_metals"
    if re.search(r"(?i)Oil Fund|Brent Oil|12 Month Oil|Natural Gas Fund|Gasoline|DB Energy|DB Oil", name):
        return "energy_commodities"
    if re.search(r"(?i)Agriculture Fund|Agricultural Fund|Corn Fund|Wheat Fund|Soybean Fund|Sugar Fund", name):
        return "agriculture"
    if re.search(r"(?i)Base Metals|Copper Index", name):
        return "base_metals"
    if re.search(r"(?i)Commodit", name):
        return "broad_commodities"
    if BOND.search(name) and not re.search(r"(?i)Dividend|Equity", name):
        return _bond_family(name)
    if re.search(r"(?i)REIT|Real Estate|Infrastructure|\bMLP\b|Pipeline|Timber", name):
        return "real_estate_infra"
    if SECTOR.search(name):
        return "equity_sector_theme"
    stripped = re.sub(r"(?i)ex[- ](Japan|China)", "", name)
    if any(re.search(rf"\b{re.escape(c)}\b", stripped) for c in COUNTRIES):
        return "equity_country"
    if REGION.search(stripped):
        return "equity_region"
    style = re.search(r"(?i)Mid|Small|Micro|Value|Growth|Dividend|Momentum|Quality|Low Vol|Min Vol|"
                      r"Equal Weight|Factor|Revenue|Buyback|Yield|GARP|Pure|Size|High Beta|Moat|"
                      r"Fundamental|RAFI|AlphaDEX|Multi|Tilt|Focus|Volatility|Insider|Guru|Leaders|"
                      r"Ex-|Aristocrats|Capital Strength|Achievers|Opportunities|ESG|Sustainable|"
                      r"Catholic|Gender|Fossil|Low Carbon|Climate|Shareholder|Cash Cows|Wide Moat", name)
    if style:
        return "equity_us_size_style"
    if US_BROAD.search(name):
        return "equity_us_broad"
    return None


def priority_order(families, ranks, family_order, verified):
    """Round-robin priority. ``families``: symbol -> family; ``ranks``: symbol -> sort key
    within family (lower first). Verified symbols lead their family."""
    by_family = {f: [] for f in family_order}
    for symbol, family in families.items():
        by_family[family].append(symbol)
    for family, members in by_family.items():
        members.sort(key=lambda s: (s not in verified, ranks[s], s))
    out, depth = [], 0
    while any(depth < len(m) for m in by_family.values()):
        for family in family_order:
            if depth < len(by_family[family]):
                out.append(by_family[family][depth])
        depth += 1
    return out


def size_bands(windows, tolerance):
    """Integer p values within ``tolerance`` of n - 1 for each window n."""
    banned = set()
    for n in windows:
        m = n - 1
        banned.update(range(int(-(-m * (1 - tolerance) // 1)), int(m * (1 + tolerance)) + 1))
    return banned


def final_size(available, cap, banned):
    p = min(available, cap)
    while p in banned:
        p -= 1
    return p
