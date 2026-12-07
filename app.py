import pandas as pd
import numpy as np

# ---------------- CORE LOGIC (no Streamlit needed) ----------------

def clean_index(df):
    """Make the date index timezone-free so stock and Nifty dates line up."""
    df = df.copy()
    idx = pd.DatetimeIndex(df.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    df.index = idx.normalize()
    return df

def find_green_runs(df):
    """Runs of consecutive non-red candles (Close >= Open). Same rule as the V20 scanner."""
    is_green = (df["Close"] >= df["Open"]).values
    runs, start = [], None
    for i, g in enumerate(is_green):
        if g and start is None:
            start = i
        elif not g and start is not None:
            runs.append((start, i - 1))
            start = None
    if start is not None:
        runs.append((start, len(df) - 1))
    return runs

def analyse_zones(df, min_gain, nifty_up, entry_pct=25.0, max_wait=None):
    """For every V20 zone, trace what happened after price pulled back into it.
    nifty_up: boolean Series (index = dates) saying if Nifty was above its 200 DMA.
    entry_pct: price must TOUCH the lowest entry_pct% of the zone (measured up from the
    zone low) to count as an entry. Rises above the zone before that touch are ignored.
    max_wait: [MY RULE] max calendar days between the zone forming and the entry touch.
    None means no limit. A later touch is treated as a different setup and not counted."""
    highs, lows, closes = df["High"].values, df["Low"].values, df["Close"].values
    dates = df.index
    n = len(df)
    rows = []

    for start, end in find_green_runs(df):
        zl = lows[start:end + 1].min()
        zh = highs[start:end + 1].max()
        if zl <= 0:
            continue
        gain = (zh - zl) / zl * 100
        if gain < min_gain:
            continue

        # Market state when the zone finished forming
        mkt = nifty_up.get(dates[end], np.nan) if nifty_up is not None else np.nan
        mkt_txt = "Up" if mkt is True or mkt == True else ("Down" if mkt == False else "n/a")
        if pd.isna(mkt):
            mkt_txt = "n/a"

        # Entry = first day price TOUCHES the lower part of the zone (not just any close inside it)
        limit = zl + (entry_pct / 100.0) * (zh - zl)
        entry, broke_before, expired = None, False, False
        for j in range(end + 1, n):
            if max_wait is not None and (dates[j] - dates[end]).days > max_wait:
                expired = True
                break
            if lows[j] <= limit:
                if closes[j] < zl:
                    broke_before = True
                else:
                    entry = j
                break

        base = {
            "Zone Formed": f"{dates[start].date()} to {dates[end].date()}",
            "Zone Low": round(zl, 2),
            "Zone High": round(zh, 2),
            "Zone Gain %": round(gain, 1),
            "Nifty > 200DMA": mkt_txt,
        }

        if entry is None:
            if broke_before:
                status = "Gapped below zone, no entry"
            elif expired:
                status = f"Expired (no entry within {max_wait} days)"
            else:
                status = "No pullback to zone low yet"
            rows.append({**base, "Pullback Date": "-", "Days Zone to Entry": "-", "Entry Close": "-", "Upside From Entry %": "-",
                         "Closed Below Low": "-",
                         "Deepest Dip vs Low %": "-", "Days to Reach High": "-",
                         "Result": status, "_kind": "noentry"})
            continue

        below = next((j for j in range(entry + 1, n) if closes[j] < zl), None)
        reach = next((j for j in range(entry + 1, n) if highs[j] >= zh), None)
        reached = reach is not None
        dipped = below is not None and (not reached or below < reach)

        end_look = reach if reached else n - 1
        min_low = lows[entry:end_look + 1].min()
        dip_pct = (min_low - zl) / zl * 100

        if reached and not dipped:
            kind, status = "clean", "✅ Reached high"
        elif reached and dipped:
            kind, status = "dip", "🟡 Reached high after closing below low"
        elif below is not None:
            kind, status = "failed", "❌ Closed below low, not recovered"
        else:
            kind, status = "open", "⏳ Open (still waiting)"

        rows.append({
            **base,
            "Pullback Date": str(dates[entry].date()),
            "Days Zone to Entry": (dates[entry] - dates[end]).days,
            "Entry Close": round(closes[entry], 2),
            "Upside From Entry %": round((zh - closes[entry]) / closes[entry] * 100, 1),
            "Closed Below Low": str(dates[below].date()) if dipped else "No",
            "Deepest Dip vs Low %": round(min(dip_pct, 0), 1),
            "Days to Reach High": (dates[reach] - dates[entry]).days if reached else "-",
            "Result": status,
            "_kind": kind,
        })
    return pd.DataFrame(rows)

def summarise(zones):
    """Counts + suggested journal value (Y / N / Unsure)."""
    t = zones[zones["_kind"].isin(["clean", "dip", "failed", "open"])]
    clean = int((t["_kind"] == "clean").sum())
    dip = int((t["_kind"] == "dip").sum())
    failed = int((t["_kind"] == "failed").sum())
    open_ = int((t["_kind"] == "open").sum())
    reached = clean + dip
    resolved = reached + failed

    if resolved < 3:
        verdict = "Unsure"
        why = f"Only {resolved} finished zones. Too few to judge."
    else:
        rate = reached / resolved * 100
        if rate >= 70:
            verdict, why = "Y", f"{reached} of {resolved} finished zones reached the zone high ({rate:.0f}%)."
        elif rate < 50:
            verdict, why = "N", f"Only {reached} of {resolved} finished zones reached the zone high ({rate:.0f}%)."
        else:
            verdict, why = "Unsure", f"{reached} of {resolved} reached the high ({rate:.0f}%). Mixed record."
    return dict(clean=clean, dip=dip, failed=failed, open=open_, reached=reached,
                resolved=resolved, verdict=verdict, why=why)

def market_split(zones):
    """Success rate when Nifty was up vs down at the time the zone formed."""
    t = zones[zones["_kind"].isin(["clean", "dip", "failed"])]
    out = []
    for state in ["Up", "Down"]:
        s = t[t["Nifty > 200DMA"] == state]
        if len(s):
            hit = int(s["_kind"].isin(["clean", "dip"]).sum())
            out.append({"Nifty at zone formation": state, "Finished zones": len(s),
                        "Reached high": hit, "Success %": round(hit / len(s) * 100)})
    return pd.DataFrame(out)

# ---- UI ----
import streamlit as st
import yfinance as yf

st.set_page_config(layout="wide", page_title="V20 History Checker")

st.title("🔎 V20 History Checker")
st.write(
    "Checks **one stock's own V20 track record**: every run of green candles worth **20%+**, "
    "what happened after price pulled back into the zone, and whether Nifty was above its "
    "200 DMA at the time. Fills your two Trade Journal checkpoints: "
    "**Own V20 history (Y/N/Unsure)** and **Market supportive?**"
)
st.caption("[MY RULE] checkpoints, not taught by Vivek sir. Verify zone dates on TradingView before relying on them.")

symbol = st.text_input("Ticker (NSE example: HONAUT.NS)", "HONAUT.NS").strip().upper()

with st.sidebar:
    st.header("Tuning")
    min_gain = st.slider("Minimum zone gain (%)", 15.0, 40.0, 20.0, step=1.0)
    entry_pct = st.slider("Entry depth: price must touch the lowest X% of the zone", 10, 100, 25, step=5,
                          help="25 means price must reach the bottom quarter of the zone (measured up from the zone low). 100 means any touch inside the zone counts, which is very generous.")
    no_limit = st.checkbox("No maximum wait", value=False)
    max_wait_days = st.slider("Maximum wait: days from zone to entry [MY RULE]", 30, 730, 180, step=30,
                              disabled=no_limit,
                              help="If price takes longer than this to come back to the zone low, it is treated as a different setup and not counted.")
    years = st.selectbox("History to check", ["10 years", "5 years", "15 years", "Max"], index=0)

@st.cache_data(show_spinner=False)
def load(sym):
    stock = yf.Ticker(sym)
    df = stock.history(period="max")
    nifty = yf.Ticker("^NSEI").history(period="max")
    return df, nifty

if st.button("Run V20 History Check"):
    try:
        with st.spinner(f"Loading {symbol} and Nifty..."):
            raw, nifty_raw = load(symbol)
        if raw.empty:
            st.error("No data found. Check the ticker (NSE stocks end in .NS).")
            st.stop()

        df = clean_index(raw)[["Open", "High", "Low", "Close"]].dropna()
        nifty = clean_index(nifty_raw)

        # Nifty above/below its 200 DMA, for every stock trading date
        nifty["SMA200"] = nifty["Close"].rolling(200).mean()
        flag = (nifty["Close"] > nifty["SMA200"]).where(nifty["SMA200"].notna())
        nifty_up = flag.reindex(df.index, method="ffill")
        nifty_up = nifty_up.map(lambda x: np.nan if pd.isna(x) else bool(x))

        if years != "Max":
            cutoff = df.index[-1] - pd.DateOffset(years=int(years.split()[0]))
            df = df[df.index >= cutoff]

        max_wait = None if no_limit else max_wait_days
        zones = analyse_zones(df, min_gain, nifty_up, entry_pct, max_wait)
        if zones.empty:
            st.info("No V20 zones (20%+ green runs) found in this period.")
            st.stop()

        s = summarise(zones)
        last = float(df["Close"].iloc[-1])
        n_now = nifty.dropna(subset=["SMA200"]).iloc[-1]
        mkt_now = "Y" if n_now["Close"] > n_now["SMA200"] else "N"

        st.subheader(f"{symbol} | last close ₹{last:,.2f} | {df.index[0].date()} to {df.index[-1].date()}")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Zones with a pullback", s["clean"] + s["dip"] + s["failed"] + s["open"])
        c2.metric("Reached high", s["reached"], help=f"{s['clean']} cleanly, {s['dip']} after closing below the low")
        c3.metric("Failed", s["failed"])
        c4.metric("Still open", s["open"])

        st.success(f"Own V20 history: **{s['verdict']}**. {s['why']}")
        st.info(f"Market supportive today (Nifty above its 200 DMA): **{mkt_now}**")

        st.markdown("**Zone-by-zone (newest first)**")
        show = zones.drop(columns=["_kind"]).iloc[::-1].reset_index(drop=True)
        st.dataframe(show, use_container_width=True)

        ms = market_split(zones)
        if not ms.empty:
            st.markdown("**Does the market checkpoint matter for this stock?**")
            st.dataframe(ms, use_container_width=True, hide_index=True)

        line = (f"V20 history ({years}, {min_gain:.0f}%+ zones, entry in lowest {entry_pct}% of zone, max wait {'none' if max_wait is None else str(max_wait) + 'd'}): {s['resolved']} finished, "
                f"{s['reached']} reached high ({s['dip']} after closing below low), "
                f"{s['failed']} failed, {s['open']} open. "
                f"Own history: {s['verdict']}. Market supportive: {mkt_now}.")
        st.markdown("**Copy into your Trade Journal note:**")
        st.code(line, language=None)

        st.caption(
            "Zones where price never touched the lower part of the zone are shown but not counted. A zone counts as 'finished' once it "
            "reached its high or closed below its low. Check any odd zone on TradingView, "
            "yfinance can have bad data around splits."
        )
    except Exception as e:
        st.error(f"Something went wrong: {e}")
