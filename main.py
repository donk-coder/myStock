from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
import akshare as ak
import pandas as pd
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
import random
import time
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Union
import logging
from pydantic import BaseModel
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="A股均线金叉筛选系统", version="1.0.0")

# 静态文件服务
app.mount("/static", StaticFiles(directory="static"), name="static")

# 随机User-Agent列表（更新到最新版本）
USER_AGENTS = [
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36',
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/118.0.0.0 Safari/537.36',
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:120.0) Gecko/20100101 Firefox/120.0',
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:119.0) Gecko/20100101 Firefox/119.0',
    'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
    'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.1 Safari/605.1.15',
    'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
]

# 创建会话池以复用连接和应用反爬策略
session_pool = []
for _ in range(5):
    session = requests.Session()
    session.headers.update({
        'User-Agent': random.choice(USER_AGENTS),
        'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
        'Accept-Language': 'zh-CN,zh;q=0.9,en;q=0.8',
        'Accept-Encoding': 'gzip, deflate, br',
        'Connection': 'keep-alive',
        'Upgrade-Insecure-Requests': '1',
        'Cache-Control': 'no-cache',
        'Pragma': 'no-cache'
    })
    # 增强重试策略，专门处理连接问题
    retry_strategy = Retry(
        total=5,
        backoff_factor=2,
        status_forcelist=[429, 500, 502, 503, 504, 520, 521, 522, 523, 524],
        allowed_methods=["HEAD", "GET", "OPTIONS"],
        raise_on_status=False
    )
    adapter = HTTPAdapter(
        max_retries=retry_strategy,
        pool_connections=10,
        pool_maxsize=20
    )
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    # 设置超时时间
    session.timeout = (30, 60)  # 连接超时30秒，读取超时60秒
    session_pool.append(session)

class StockInfo(BaseModel):
    """股票信息模型"""
    code: str
    name: str
    current_price: float
    change_pct: float
    golden_cross_date: str
    short_ma: float
    long_ma: float

class ScanRequest(BaseModel):
    """扫描请求模型"""
    short_period: int = 5
    long_period: int = 10
    days_limit: int = 60

def calculate_ma(prices: pd.Series, period: int) -> pd.Series:
    """计算移动平均线"""
    return prices.rolling(window=period, min_periods=period).mean()

def check_golden_cross(df: pd.DataFrame, short_period: int, long_period: int):
    """检查是否形成金叉
    
    Args:
        df: 股票历史数据
        short_period: 短期均线周期
        long_period: 长期均线周期
    
    Returns:
        如果形成金叉返回相关信息，否则返回None
    """
    if len(df) < max(short_period, long_period) + 1:
        return None
    
    # 计算均线
    df['short_ma'] = calculate_ma(df['收盘'], short_period)
    df['long_ma'] = calculate_ma(df['收盘'], long_period)
    
    # 去除NaN值
    df = df.dropna()
    
    if len(df) < 2:
        return None
    
    # 获取最后两个交易日的数据
    last_day = df.iloc[-1]
    prev_day = df.iloc[-2]
    
    # 判断金叉：前一日短期均线<=长期均线，当日短期均线>长期均线
    if (prev_day['short_ma'] <= prev_day['long_ma'] and 
        last_day['short_ma'] > last_day['long_ma']):
        
        return {
            'golden_cross_date': last_day['日期'].strftime('%Y-%m-%d'),
            'current_price': float(last_day['收盘']),
            'change_pct': float(last_day['涨跌幅']),
            'short_ma': float(last_day['short_ma']),
            'long_ma': float(last_day['long_ma'])
        }
    
    return None

def get_stock_data(stock_code: str, days_limit: int = 60, max_retries: int = 5):
    """获取单只股票的历史数据
    
    Args:
        stock_code: 股票代码
        days_limit: 获取天数限制
        max_retries: 最大重试次数
    
    Returns:
        股票历史数据DataFrame或None
    """
    for attempt in range(max_retries):
        try:
            # 增强反爬机制
            # 1. 随机延迟（进一步增加延迟时间以应对连接中断）
            base_delay = random.uniform(5.0, 8.0)  # 基础延迟5-8秒
            additional_delay = random.uniform(0, 3.0) * attempt  # 重试时递增延迟
            time.sleep(base_delay + additional_delay)
            
            # 2. 随机选择会话
            session = random.choice(session_pool)
            
            # 3. 随机更新User-Agent
            if random.random() < 0.3:  # 30%概率更新User-Agent
                session.headers.update({'User-Agent': random.choice(USER_AGENTS)})
            
            # 计算开始日期
            end_date = datetime.now().strftime('%Y%m%d')
            start_date = (datetime.now() - timedelta(days=days_limit + 30)).strftime('%Y%m%d')
            
            # 获取股票历史数据
            df = ak.stock_zh_a_hist(symbol=stock_code, period="daily", 
                                   start_date=start_date, end_date=end_date, adjust="qfq")
            
            if df is None or len(df) == 0:
                return None
                
            # 确保日期列为datetime类型
            df['日期'] = pd.to_datetime(df['日期'])
            
            # 按日期排序
            df = df.sort_values('日期').reset_index(drop=True)
            
            # 只保留最近的days_limit天数据
            df = df.tail(days_limit)
            
            return df
            
        except (ConnectionError, requests.exceptions.ConnectionError, 
                requests.exceptions.ChunkedEncodingError, 
                requests.exceptions.Timeout) as e:
            # 专门处理连接相关错误
            if attempt < max_retries - 1:
                wait_time = random.uniform(2.0, 5.0) * (attempt + 1)
                logger.warning(f"股票 {stock_code} 连接错误 (尝试 {attempt + 1}/{max_retries}): {str(e)}，{wait_time:.1f}秒后重试")
                time.sleep(wait_time)
            else:
                logger.error(f"股票 {stock_code} 连接失败 (已重试 {max_retries} 次): {str(e)}")
        except Exception as e:
            if attempt < max_retries - 1:
                # 如果不是最后一次尝试，等待后重试
                wait_time = random.uniform(1.0, 3.0) * (attempt + 1)
                logger.warning(f"获取股票 {stock_code} 数据失败 (尝试 {attempt + 1}/{max_retries}): {str(e)}，{wait_time:.1f}秒后重试")
                time.sleep(wait_time)
            else:
                logger.error(f"获取股票 {stock_code} 数据失败 (已重试 {max_retries} 次): {str(e)}")
    
    return None

def process_single_stock(stock_info: tuple, short_period: int, long_period: int, days_limit: int):
    """处理单只股票
    
    Args:
        stock_info: (股票代码, 股票名称)
        short_period: 短期均线周期
        long_period: 长期均线周期
        days_limit: 数据天数限制
    
    Returns:
        如果形成金叉返回StockInfo，否则返回None
    """
    stock_code, stock_name = stock_info
    
    try:
        # 获取股票数据
        df = get_stock_data(stock_code, days_limit)
        if df is None:
            return None
        
        # 检查金叉
        golden_cross_info = check_golden_cross(df, short_period, long_period)
        if golden_cross_info is None:
            return None
        
        return StockInfo(
            code=stock_code,
            name=stock_name,
            current_price=golden_cross_info['current_price'],
            change_pct=golden_cross_info['change_pct'],
            golden_cross_date=golden_cross_info['golden_cross_date'],
            short_ma=golden_cross_info['short_ma'],
            long_ma=golden_cross_info['long_ma']
        )
        
    except Exception as e:
        logger.error(f"处理股票 {stock_code} 失败: {str(e)}")
        return None

@app.get("/", response_class=HTMLResponse)
async def read_root():
    """返回主页面"""
    with open("templates/index.html", "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())

@app.get("/api/stock-list")
async def get_stock_list():
    """获取A股股票列表"""
    try:
        # 获取A股股票列表
        stock_list = ak.stock_zh_a_spot_em()
        
        # 提取代码和名称
        stocks = []
        for _, row in stock_list.iterrows():
            stocks.append({
                "code": row['代码'],
                "name": row['名称']
            })
        
        return {"stocks": stocks}  # 返回全部股票列表
        
    except Exception as e:
        logger.error(f"获取股票列表失败: {str(e)}")
        raise HTTPException(status_code=500, detail="获取股票列表失败")

@app.post("/api/scan-golden-cross")
async def scan_golden_cross(request: ScanRequest):
    """扫描金叉股票"""
    try:
        logger.info(f"开始扫描金叉股票，参数：短期={request.short_period}，长期={request.long_period}")
        
        # 获取A股股票列表
        stock_list = ak.stock_zh_a_spot_em()
        
        # 提取股票代码和名称
        stocks = [(row['代码'], row['名称']) for _, row in stock_list.iterrows()]
        
        # 处理全部股票（如需测试可以添加 stocks = stocks[:200] 限制数量）
        
        golden_cross_stocks = []
        
        # 使用线程池并发处理（进一步降低并发数以应对连接问题）
        with ThreadPoolExecutor(max_workers=5) as executor:
            # 提交所有任务
            future_to_stock = {
                executor.submit(process_single_stock, stock, request.short_period, 
                              request.long_period, request.days_limit): stock 
                for stock in stocks
            }
            
            # 收集结果
            completed_count = 0
            for future in as_completed(future_to_stock):
                completed_count += 1
                if completed_count % 50 == 0:
                    logger.info(f"已处理 {completed_count}/{len(stocks)} 只股票")
                
                try:
                    result = future.result()
                    if result is not None:
                        golden_cross_stocks.append(result)
                        logger.info(f"发现金叉股票: {result.code} {result.name}")
                except Exception as e:
                    stock = future_to_stock[future]
                    logger.error(f"处理股票 {stock[0]} 时出错: {str(e)}")
        
        logger.info(f"扫描完成，共发现 {len(golden_cross_stocks)} 只金叉股票")
        
        # 按涨跌幅排序
        golden_cross_stocks.sort(key=lambda x: x.change_pct, reverse=True)
        
        return {
            "success": True,
            "count": len(golden_cross_stocks),
            "stocks": [stock.dict() for stock in golden_cross_stocks]
        }
        
    except Exception as e:
        logger.error(f"扫描金叉股票失败: {str(e)}")
        raise HTTPException(status_code=500, detail=f"扫描失败: {str(e)}")

@app.get("/api/stock-kline/{stock_code}")
async def get_stock_kline(stock_code: str, days: int = 60):
    """获取股票K线数据"""
    try:
        df = get_stock_data(stock_code, days)
        if df is None:
            raise HTTPException(status_code=404, detail="股票数据不存在")
        
        # 计算5日和10日均线
        df['ma5'] = calculate_ma(df['收盘'], 5)
        df['ma10'] = calculate_ma(df['收盘'], 10)
        df['ma20'] = calculate_ma(df['收盘'], 20)
        
        # 转换为前端需要的格式
        kline_data = []
        ma5_data = []
        ma10_data = []
        ma20_data = []
        dates = []
        
        for _, row in df.iterrows():
            date_str = row['日期'].strftime('%Y-%m-%d')
            dates.append(date_str)
            
            # K线数据 [开盘, 收盘, 最低, 最高]
            kline_data.append([
                float(row['开盘']),
                float(row['收盘']),
                float(row['最低']),
                float(row['最高'])
            ])
            
            # 均线数据
            ma5_data.append(float(row['ma5']) if not pd.isna(row['ma5']) else None)
            ma10_data.append(float(row['ma10']) if not pd.isna(row['ma10']) else None)
            ma20_data.append(float(row['ma20']) if not pd.isna(row['ma20']) else None)
        
        return {
            "dates": dates,
            "kline": kline_data,
            "ma5": ma5_data,
            "ma10": ma10_data,
            "ma20": ma20_data
        }
        
    except Exception as e:
        logger.error(f"获取股票 {stock_code} K线数据失败: {str(e)}")
        raise HTTPException(status_code=500, detail="获取K线数据失败")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)