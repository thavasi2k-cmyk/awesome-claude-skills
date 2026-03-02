"""
Multi-Source Sentiment Analyzer
Fetches sentiment from X.com, Reddit, and Yahoo Finance
"""

import yfinance as yf
import praw
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
from datetime import datetime, timedelta
from ntscraper import Nitter  # Replacing snscrape
import warnings
warnings.filterwarnings('ignore')

# Initialize FinBERT for sentiment analysis
print("Loading FinBERT model...")
tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")
model = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert")
print("✓ Model loaded\n")

# Reddit API Configuration
# Get your credentials from: https://www.reddit.com/prefs/apps
REDDIT_CLIENT_ID = "YOUR_CLIENT_ID"  # Replace with your client ID
REDDIT_CLIENT_SECRET = "YOUR_CLIENT_SECRET"  # Replace with your secret
REDDIT_USER_AGENT = "SentimentAnalyzer/1.0"

def get_sentiment_score(text_list):
    """
    Analyze sentiment using FinBERT
    Returns: Score between -1 (negative) and +1 (positive)
    """
    if not text_list or len(text_list) == 0:
        return 0.0, "Neutral"
    
    # Filter out empty strings
    text_list = [t for t in text_list if t and len(t.strip()) > 0]
    if not text_list:
        return 0.0, "Neutral"
    
    try:
        inputs = tokenizer(text_list, return_tensors="pt", padding=True, truncation=True, max_length=512)
        with torch.no_grad():
            outputs = model(**inputs)
        
        # Get probabilities
        predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
        
        # FinBERT outputs: [positive, negative, neutral]
        positive_scores = predictions[:, 0]
        negative_scores = predictions[:, 1]
        
        # Calculate overall sentiment (-1 to +1)
        sentiment_score = (positive_scores.mean() - negative_scores.mean()).item()
        
        # Classify
        if sentiment_score > 0.3:
            sentiment_label = "Bullish 🟢"
        elif sentiment_score < -0.3:
            sentiment_label = "Bearish 🔴"
        else:
            sentiment_label = "Neutral 🟡"
        
        return sentiment_score, sentiment_label
    
    except Exception as e:
        print(f"Sentiment analysis error: {e}")
        return 0.0, "Error"


def fetch_twitter_sentiment(stock_symbol, company_name, limit=50):
    """
    Fetch tweets about the stock using snscrape
    """
    print(f"  → Fetching from X.com...")
    tweets = []
    
    try:
        # Search query
        query = f"({stock_symbol} OR {company_name}) (stock OR share OR trading) lang:en since:{(datetime.now() - timedelta(days=7)).strftime('%Y-%m-%d')}"
        
        # Scrape tweets
        for i, tweet in enumerate(sntwitter.TwitterSearchScraper(query).get_items()):
            if i >= limit:
                break
            tweets.append({
                'text': tweet.rawContent,
                'date': tweet.date,
                'likes': tweet.likeCount,
                'retweets': tweet.retweetCount,
                'source': 'Twitter/X'
            })
        
        if tweets:
            # Analyze sentiment
            tweet_texts = [t['text'] for t in tweets]
            score, label = get_sentiment_score(tweet_texts)
            
            return {
                'source': 'Twitter/X',
                'count': len(tweets),
                'sentiment_score': round(score, 3),
                'sentiment_label': label,
                'sample_posts': tweet_texts[:3]
            }
        else:
            return {
                'source': 'Twitter/X',
                'count': 0,
                'sentiment_score': 0.0,
                'sentiment_label': 'No data',
                'sample_posts': []
            }
    
    except Exception as e:
        print(f"    ✗ Twitter error: {e}")
        return {
            'source': 'Twitter/X',
            'count': 0,
            'sentiment_score': 0.0,
            'sentiment_label': 'Error',
            'sample_posts': []
        }


def fetch_reddit_sentiment(stock_symbol, company_name, limit=50):
    """
    Fetch Reddit posts and comments about the stock
    """
    print(f"  → Fetching from Reddit...")
    posts = []
    
    try:
        # Initialize Reddit
        reddit = praw.Reddit(
            client_id=REDDIT_CLIENT_ID,
            client_secret=REDDIT_CLIENT_SECRET,
            user_agent=REDDIT_USER_AGENT
        )
        
        # Search in relevant subreddits
        subreddits = ['wallstreetbets', 'stocks', 'investing', 'IndiaInvestments', 'IndianStockMarket']
        
        for subreddit_name in subreddits:
            try:
                subreddit = reddit.subreddit(subreddit_name)
                
                # Search for the stock
                for submission in subreddit.search(f"{stock_symbol} OR {company_name}", time_filter='week', limit=10):
                    posts.append({
                        'text': f"{submission.title} {submission.selftext}",
                        'score': submission.score,
                        'comments': submission.num_comments,
                        'source': f'r/{subreddit_name}'
                    })
                    
                    if len(posts) >= limit:
                        break
                
                if len(posts) >= limit:
                    break
            
            except Exception as e:
                print(f"    ⚠ Subreddit {subreddit_name} error: {e}")
                continue
        
        if posts:
            # Analyze sentiment
            post_texts = [p['text'] for p in posts if len(p['text'].strip()) > 0]
            score, label = get_sentiment_score(post_texts)
            
            return {
                'source': 'Reddit',
                'count': len(posts),
                'sentiment_score': round(score, 3),
                'sentiment_label': label,
                'sample_posts': post_texts[:3]
            }
        else:
            return {
                'source': 'Reddit',
                'count': 0,
                'sentiment_score': 0.0,
                'sentiment_label': 'No data',
                'sample_posts': []
            }
    
    except Exception as e:
        print(f"    ✗ Reddit error: {e}")
        print("    ℹ Make sure you've set up Reddit API credentials!")
        return {
            'source': 'Reddit',
            'count': 0,
            'sentiment_score': 0.0,
            'sentiment_label': 'Error',
            'sample_posts': []
        }


def fetch_yahoo_sentiment(stock_symbol):
    print(f"  → Fetching from Yahoo Finance...")
    try:
        # Use a session with a browser-like header
        session = requests.Session()
        session.headers.update({'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'})
        
        ticker_ns = f"{stock_symbol}.NS"
        ticker_obj = yf.Ticker(ticker_ns, session=session) # Pass the session here
        news_items = ticker_obj.news
        
        if news_items and len(news_items) > 0:
            headlines = []
            for item in news_items[:10]:
                if isinstance(item, dict) and 'title' in item:
                    headlines.append(item['title'])
            
            if headlines:
                score, label = get_sentiment_score(headlines)
                
                return {
                    'source': 'Yahoo Finance',
                    'count': len(headlines),
                    'sentiment_score': round(score, 3),
                    'sentiment_label': label,
                    'sample_posts': headlines[:3]
                }
        
        return {
            'source': 'Yahoo Finance',
            'count': 0,
            'sentiment_score': 0.0,
            'sentiment_label': 'No data',
            'sample_posts': []
        }
    
    except Exception as e:
        print(f"    ✗ Yahoo Finance error: {e}")
        return {
            'source': 'Yahoo Finance',
            'count': 0,
            'sentiment_score': 0.0,
            'sentiment_label': 'Error',
            'sample_posts': []
        }


def analyze_stock_sentiment(stock_symbol, company_name=None):
    """
    Main function to analyze sentiment from all sources
    """
    if company_name is None:
        company_name = stock_symbol
    
    print(f"\n{'='*80}")
    print(f"Analyzing Sentiment for: {stock_symbol} ({company_name})")
    print('='*80)
    
    # Fetch from all sources
    results = []
    
    # Yahoo Finance (most reliable)
    yahoo_data = fetch_yahoo_sentiment(stock_symbol)
    results.append(yahoo_data)
    
    # Reddit
    reddit_data = fetch_reddit_sentiment(stock_symbol, company_name)
    results.append(reddit_data)
    
    # Twitter/X
    twitter_data = fetch_twitter_sentiment(stock_symbol, company_name)
    results.append(twitter_data)
    
    # Calculate overall sentiment
    total_posts = sum([r['count'] for r in results])
    
    if total_posts > 0:
        # Weighted average by post count
        weighted_score = sum([r['sentiment_score'] * r['count'] for r in results]) / total_posts
        
        if weighted_score > 0.3:
            overall_label = "Bullish 🟢"
        elif weighted_score < -0.3:
            overall_label = "Bearish 🔴"
        else:
            overall_label = "Neutral 🟡"
    else:
        weighted_score = 0.0
        overall_label = "No Data Available"
    
    # Print summary table
    print("\n" + "-"*80)
    print("SENTIMENT SUMMARY")
    print("-"*80)
    
    summary_df = pd.DataFrame([
        {
            'Source': r['source'],
            'Posts': r['count'],
            'Score': r['sentiment_score'],
            'Sentiment': r['sentiment_label']
        }
        for r in results
    ])
    
    print(summary_df.to_string(index=False))
    
    print("\n" + "-"*80)
    print(f"OVERALL SENTIMENT: {overall_label} (Score: {weighted_score:.3f})")
    print(f"Total Posts Analyzed: {total_posts}")
    print("-"*80)
    
    # Print sample posts from each source
    print("\n" + "="*80)
    print("SAMPLE POSTS/HEADLINES")
    print("="*80)
    
    for result in results:
        if result['sample_posts'] and len(result['sample_posts']) > 0:
            print(f"\n{result['source']}:")
            print("-" * 40)
            for i, post in enumerate(result['sample_posts'], 1):
                print(f"{i}. {post[:200]}{'...' if len(post) > 200 else ''}")
    
    return {
        'symbol': stock_symbol,
        'overall_score': weighted_score,
        'overall_sentiment': overall_label,
        'total_posts': total_posts,
        'source_breakdown': results
    }


def analyze_multiple_stocks(stock_list):
    """
    Analyze sentiment for multiple stocks
    """
    all_results = []
    
    for stock_info in stock_list:
        if isinstance(stock_info, dict):
            symbol = stock_info['symbol']
            company = stock_info.get('company', symbol)
        else:
            symbol = stock_info
            company = stock_info
        
        result = analyze_stock_sentiment(symbol, company)
        all_results.append(result)
    
    # Create comparison table
    print("\n\n" + "="*80)
    print("MULTI-STOCK SENTIMENT COMPARISON")
    print("="*80 + "\n")
    
    comparison_df = pd.DataFrame([
        {
            'Stock': r['symbol'],
            'Overall Sentiment': r['overall_sentiment'],
            'Score': round(r['overall_score'], 3),
            'Total Posts': r['total_posts'],
            'Yahoo': next((s['sentiment_label'] for s in r['source_breakdown'] if s['source'] == 'Yahoo Finance'), 'N/A'),
            'Reddit': next((s['sentiment_label'] for s in r['source_breakdown'] if s['source'] == 'Reddit'), 'N/A'),
            'Twitter': next((s['sentiment_label'] for s in r['source_breakdown'] if s['source'] == 'Twitter/X'), 'N/A'),
        }
        for r in all_results
    ])
    
    print(comparison_df.to_string(index=False))
    
    # Save to CSV
    comparison_df.to_csv('sentiment_analysis.csv', index=False)
    print("\n✓ Results saved to: sentiment_analysis.csv")
    
    return all_results


if __name__ == "__main__":
    print("\n" + "="*80)
    print("MULTI-SOURCE SENTIMENT ANALYZER")
    print("Sources: X.com (Twitter) | Reddit | Yahoo Finance")
    print("="*80)
    
    # Stock list with company names for better search results
    stocks = [
    # --- NIFTY 50 STOCKS ---
    {'symbol': 'ASIANPAINT', 'company': 'Asian Paints'}

]
    
    # Analyze all stocks
    results = analyze_multiple_stocks(stocks)
    
    print("\n" + "="*80)
    print("Analysis Complete!")
    print("="*80)