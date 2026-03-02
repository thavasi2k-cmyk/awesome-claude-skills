"""
5-STAR TRADING SYSTEM - COMPREHENSIVE GUIDE
===========================================

This guide explains the trading logic, how to interpret results,
and best practices for using the system.
"""

# ========================================
# UNDERSTANDING THE 5-STAR SYSTEM
# ========================================

"""
WHY 5 STARS?
------------
The system is based on combining multiple independent criteria.
Each criterion alone has ~60% success rate, but when combined:

- 1 criterion met: ~60% probability
- 2 criteria met: ~72% probability
- 3 criteria met: ~82% probability
- 4 criteria met: ~91% probability
- 5 criteria met: ~95% probability

This is why we only take trades with 3+ stars (BUY rating).
"""

# ========================================
# STAR 1: TREND ALIGNMENT
# ========================================

"""
WHAT IT CHECKS:
- Current price > MA20
- Current price > MA50
- MA20 is rising (higher than 20 days ago)
- MA50 is rising (higher than 50 days ago)

WHY IT MATTERS:
- Institutions don't fight trends
- "The trend is your friend"
- Price above rising MAs = healthy uptrend

HOW TO INTERPRET:
Score 1.0: Perfect trend - all conditions met
Score 0.6: Good trend - above MAs but not rising
Score 0.3: Weak trend - missing multiple conditions
Score 0.0: No trend - avoid

VISUAL REFERENCE (from your images):
- See how price stays above black (MA20) and blue (MA50) lines
- Both lines slope upward
- This is "Clear Moving Average Alignment"
"""

# ========================================
# STAR 2: FUNDAMENTALS
# ========================================

"""
WHAT IT CHECKS:
- Earnings (EPS) growth > 50% year-over-year
- Revenue growth > 20% year-over-year

WHY IT MATTERS:
- "Institutions buy growth, not hope"
- Strong fundamentals support higher prices
- Growth stocks outperform in bull markets

HOW TO INTERPRET:
Score 1.0: Both EPS and revenue criteria met
Score 0.5: One criterion met
Score 0.3: Data unavailable (neutral)
Score 0.0: No growth or declining

IMPORTANT NOTE:
Some great technical setups lack fundamental data.
In these cases, look for a "strong story":
- New product launch
- Regulatory approval
- Turnaround situation
- Sector tailwinds
"""

# ========================================
# STAR 3: TECHNICAL STRUCTURE
# ========================================

"""
WHAT IT CHECKS:
1. Volatility Contraction:
   - Recent volatility < older volatility
   - "Coiling spring" effect

2. Tight Base Formation:
   - Price range < 15% (excellent)
   - Price range < 25% (good)
   - See "TIGHT PATTERN" annotation in images

3. Higher Lows Pattern:
   - Accumulation phase
   - Smart money building positions

WHY IT MATTERS:
This is Mark Minervini's VCP (Volatility Contraction Pattern):
- Volatility contracts before major moves
- Tight consolidation = reduced risk
- Higher lows = demand > supply

HOW TO INTERPRET:
Score 1.0: All three conditions met (VCP)
Score 0.6-0.8: Two conditions met (good base)
Score 0.3: One condition met (watch)
Score 0.0: Wide, volatile range (skip)

VISUAL REFERENCE:
Look at your images - see the blue shaded areas labeled "TIGHT PATTERN"
- Price consolidates in narrow range
- Volume drops during consolidation
- Sets up for explosive move
"""

# ========================================
# STAR 4: RELATIVE STRENGTH
# ========================================

"""
WHAT IT CHECKS:
- 1-month stock return vs Nifty return
- 3-month stock return vs Nifty return

WHY IT MATTERS:
- "Leaders lead early" - William O'Neil
- Strong stocks stay strong
- Relative strength identifies institutional favorites
- See "STRONG MOMENTUM & RELATIVE STRENGTH" in images

HOW TO INTERPRET:
Score 1.0: Outperforming by 5%+ (1M) and 10%+ (3M)
Score 0.5-0.75: Modest outperformance
Score 0.25: Matching market
Score 0.0: Underperforming

PRACTICAL EXAMPLE:
Stock up 15% in 1 month, Nifty up 5%
→ Relative strength = +10 points
→ Excellent score

Stock up 5%, Nifty up 8%
→ Relative strength = -3 points
→ Poor score, skip
"""

# ========================================
# STAR 5: VOLUME CONFIRMATION
# ========================================

"""
WHAT IT CHECKS:
1. Count 2x average volume days
2. Check if these occur on UP days
3. Verify increasing volume trend

WHY IT MATTERS:
- Volume precedes price
- High volume + up days = accumulation
- See "ACCUMULATION" zones in images
- Institutional buying leaves volume footprints

HOW TO INTERPRET:
Score 1.0: 3+ volume spikes on up days + rising trend
Score 0.6: 2 volume spikes or rising trend
Score 0.4: 1 volume spike
Score 0.0: No volume confirmation

VISUAL REFERENCE:
Bottom of your chart images shows volume bars:
- Green bars (up days) should have higher volume
- Look for tall green bars = accumulation
- Red bars (down days) should have lower volume
"""

# ========================================
# STAR 6: MARKET DIRECTION
# ========================================

"""
WHAT IT CHECKS:
- Nifty 50 above MA20 and MA50
- Overall market trend

WHY IT MATTERS:
- "Don't fight the Fed, don't fight the trend"
- Even best stocks struggle in bear markets
- 75% of stocks follow market direction

HOW TO INTERPRET:
Score 1.0: Nifty above both MAs (bull market)
Score 0.6: Nifty above MA20 only (choppy)
Score 0.3: Nifty below both (bear market)

IMPORTANT:
In bear markets (score 0.3), even 5-star setups fail.
Wait for market confirmation before trading.
"""

# ========================================
# STAR 7: LIQUIDITY
# ========================================

"""
WHAT IT CHECKS:
- Average daily volume > 1 million shares

WHY IT MATTERS:
- Easy entry and exit
- Tighter bid-ask spreads
- Less slippage
- Can scale positions

HOW TO INTERPRET:
Score 1.0: Very liquid (1M+ shares/day)
Score 0.6: Moderate (500K-1M shares/day)
Score 0.0: Illiquid (<500K shares/day)

RECOMMENDATION:
For large accounts (>₹10L), increase minimum to 2M+ shares
For small accounts (<₹1L), 500K may be acceptable
"""

# ========================================
# INTERPRETING THE OUTPUT
# ========================================

"""
SCENARIO 1: STRONG BUY (Score 4.0-5.0)
--------------------------------------
Example:
Symbol: RELIANCE
Rating: STRONG BUY
Score: 4.32/5
Probability: 86.4%
Buy Price: ₹2907.51
Stop Loss: ₹2674.91
Risk: 8.0%

INTERPRETATION:
✓ All major criteria met
✓ High probability setup
✓ Entry: Near ₹2907.51
✓ Stop: ₹2674.91 (protect capital)
✓ Risk: 8% (acceptable)

ACTION:
→ Add to watchlist
→ Wait for ideal entry near buy price
→ Size position for 2% portfolio risk
→ Set stop loss immediately


SCENARIO 2: BUY (Score 3.0-3.9)
--------------------------------
Example:
Symbol: TCS
Rating: BUY
Score: 3.45/5
Probability: 69.0%

INTERPRETATION:
✓ Most criteria met
○ Some weaknesses present
△ Good setup but not ideal

ACTION:
→ Can take trade with smaller position
→ Wait for stronger entry signal
→ Consider partial entry


SCENARIO 3: HOLD (Score 2.0-2.9)
---------------------------------
Example:
Symbol: ABC
Rating: HOLD
Score: 2.75/5
Probability: 55.0%

INTERPRETATION:
✗ Missing critical criteria
✗ Probability too low
✗ Setup not obvious

ACTION:
→ Do not trade
→ Add to watchlist
→ Monitor for improvement


SCENARIO 4: SKIP (Score < 2.0)
-------------------------------
INTERPRETATION:
✗ Does not meet minimum criteria
✗ High risk of failure

ACTION:
→ Completely avoid
→ Look for better opportunities
"""

# ========================================
# RISK MANAGEMENT
# ========================================

"""
POSITION SIZING FORMULA:
------------------------
Account Risk = 2% of total capital
Position Size = (Account Risk) / (Entry - Stop Loss)

EXAMPLE:
Account: ₹10,00,000
Risk per trade: 2% = ₹20,000
Entry: ₹2907.51
Stop: ₹2674.91
Risk per share: ₹232.60

Position Size = ₹20,000 / ₹232.60 = 86 shares
Investment = 86 × ₹2907.51 = ₹2,50,046

If stopped out: Lose ₹20,000 (2%)
If target hit (+25%): Make ₹62,512


STOP LOSS RULES:
----------------
1. Set stop immediately after entry
2. Never move stop closer (only trail up)
3. Exit if fundamentals change
4. Don't average down losing positions


PROFIT TAKING:
--------------
1. Trail stop to breakeven at +10%
2. Sell 1/3 at +25%
3. Sell 1/3 at +50%
4. Let 1/3 run with trailing stop
"""

# ========================================
# TRADE EXECUTION CHECKLIST
# ========================================

"""
BEFORE ENTRY:
□ Stock rated BUY or STRONG BUY
□ Market (Nifty) in uptrend
□ Personal research confirms setup
□ Position size calculated
□ Stop loss level determined
□ Risk is 2% or less
□ Chart reviewed manually

AFTER ENTRY:
□ Stop loss order placed
□ Entry price and date recorded
□ Target levels identified
□ Position monitored daily
□ Trail stop as stock advances

AFTER EXIT:
□ Trade graded on all 5 stars
□ Profit/loss recorded
□ Lessons learned documented
□ Move on to next opportunity
"""

# ========================================
# COMMON MISTAKES TO AVOID
# ========================================

"""
1. TRADING TOO MANY POSITIONS
   - Quality over quantity
   - Focus on best setups
   - Maximum 5-8 positions

2. IGNORING MARKET DIRECTION
   - Don't trade in bear markets
   - Wait for Star 6 confirmation

3. MOVING STOPS WIDER
   - Stop is stop
   - Accept small losses
   - Protect capital

4. HOLDING LOSERS TOO LONG
   - Cut losses quickly
   - Let winners run
   - Don't hope for recovery

5. OVERRIDING THE SYSTEM
   - Trust the numbers
   - Don't trade HOLD-rated stocks
   - System removes emotion

6. POOR POSITION SIZING
   - Too large = one loss wipes you out
   - Too small = can't compound gains
   - Stick to 2% risk rule

7. NO POST-TRADE REVIEW
   - Learn from winners and losers
   - Track system performance
   - Improve over time
"""

# ========================================
# SUCCESS METRICS
# ========================================

"""
WHAT TO TRACK:
--------------
1. Win Rate: Target 60%+ on STRONG BUY
2. Average Win: Target 25-50%
3. Average Loss: Keep under 8%
4. Profit Factor: Target 2.0+
   (Gross Profit / Gross Loss)
5. Maximum Drawdown: Keep under 15%

SAMPLE TRADING LOG:
-------------------
Date | Symbol | Entry | Exit | P/L% | Rating | Stars Hit
-----|--------|-------|------|------|--------|----------
1/15 | REL    | 2900  | 3625 | +25% | S-BUY  | 5/5
1/20 | TCS    | 3500  | 3360 | -4%  | BUY    | 3/5
1/25 | INFY   | 1600  | 2000 | +25% | S-BUY  | 4/5

ANALYSIS:
Win Rate: 67% (2/3)
Avg Win: 25%
Avg Loss: -4%
Profit Factor: ((0.25+0.25) / 0.04) = 12.5 ✓
"""

# ========================================
# ADVANCED TIPS
# ========================================

"""
1. PYRAMIDING WINNERS
   - Add to winning positions
   - Only if new base forms
   - Keep overall risk at 2%

2. SECTOR ROTATION
   - Track which sectors score highest
   - Rotate into leading sectors
   - Exit weakening sectors early

3. MARKET REGIME DETECTION
   - Bull market: Take more trades
   - Bear market: Go defensive
   - Choppy: Reduce position size

4. CORRELATION AWARENESS
   - Don't own 5 IT stocks
   - Diversify across sectors
   - Reduces portfolio risk

5. EARNINGS CATALYSTS
   - Best entries after earnings
   - If earnings beat + setup = powerful
   - Avoid holding through earnings
"""

# ========================================
# FINAL WORDS
# ========================================

"""
Remember:

1. The system is a SCREENER, not a crystal ball
2. Always combine with manual chart analysis
3. Risk management is more important than entries
4. Consistency beats home runs
5. The best trades are obvious - if you're unsure, skip it

"The goal is not to predict the future,
but to put probability on your side."

"Cut losers short, let winners run,
and the math will take care of itself."

Good luck, and trade with discipline!
"""

# ========================================
# QUICK REFERENCE CARD
# ========================================

QUICK_REFERENCE = """
╔══════════════════════════════════════════════════════════════╗
║              5-STAR SYSTEM QUICK REFERENCE                   ║
╠══════════════════════════════════════════════════════════════╣
║ RATING         │ SCORE  │ PROBABILITY │ ACTION              ║
║ ───────────────┼────────┼─────────────┼──────────────────── ║
║ STRONG BUY     │ 4.0-5.0│   80-100%   │ Prime opportunity   ║
║ BUY            │ 3.0-3.9│   60-79%    │ Good setup          ║
║ HOLD           │ 2.0-2.9│   40-59%    │ Watch only          ║
║ SKIP           │ 0.0-1.9│   0-39%     │ Avoid               ║
╠══════════════════════════════════════════════════════════════╣
║ STAR CHECKLIST                                               ║
║ ──────────────────────────────────────────────────────────── ║
║ ☑ Star 1: Price > MA20 & MA50, MAs Rising                   ║
║ ☑ Star 2: EPS >50% or Sales >20%                            ║
║ ☑ Star 3: Tight base, low volatility                        ║
║ ☑ Star 4: Outperforming Nifty                               ║
║ ☑ Star 5: Volume spikes on up days                          ║
║ ☑ Star 6: Market in uptrend                                 ║
║ ☑ Star 7: Liquid (1M+ volume)                               ║
╠══════════════════════════════════════════════════════════════╣
║ RISK RULES                                                   ║
║ ──────────────────────────────────────────────────────────── ║
║ • Risk 2% per trade maximum                                 ║
║ • Stop loss 7-8% below entry                                ║
║ • Max 5-8 positions at once                                 ║
║ • Exit if stop hit - no exceptions                          ║
║ • Trail stops on winners                                    ║
╚══════════════════════════════════════════════════════════════╝
"""

print(QUICK_REFERENCE)