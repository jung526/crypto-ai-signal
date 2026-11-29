import hmac
import time
from datetime import datetime, timezone, timedelta
import requests
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title='CRYPTO AI SIGNAL V2.1', page_icon='📈', layout='wide')
KST = timezone(timedelta(hours=9))
BASE = 'https://api.bitget.com'
CATEGORY = 'USDT-FUTURES'
FRAMES = {'15분': ('15m', 900), '1시간': ('1H', 3600), '4시간': ('4H', 14400)}
COINS = ['BTC','XRP','ETH','SOL','BNB','DOGE','ADA','SUI','LINK','AVAX','LTC','BCH','TRX','DOT','AAVE','NEAR','OP','SEI','ARB','TON']
try:
    password = str(st.secrets.get('APP_PASSWORD',''))
except Exception:
    password = ''
if not password:
    st.error('Secrets에 APP_PASSWORD를 설정하세요.')
    st.stop()
if not st.session_state.get('authenticated',False):
    st.title('🔐 CRYPTO AI SIGNAL')
    entered = st.text_input('앱 비밀번호',type='password')
    if st.button('로그인'):
        if hmac.compare_digest(entered.encode(),password.encode()):
            st.session_state.authenticated = True
            st.rerun()
        else:
            st.error('비밀번호 오류')
    st.stop()

def api(path, **params):
    r = requests.get(BASE+path,params={'category':CATEGORY,**params},timeout=8)
    r.raise_for_status()
    j=r.json()
    if j.get('code')!='00000':
        raise RuntimeError(j.get('msg','API 오류'))
    d=j.get('data')
    return d.get('list',[]) if isinstance(d,dict) else (d or [])

def num(v):
    try: return float(v)
    except (ValueError,TypeError): return np.nan

def fmt(v):
    return f'{v:,.8g}' if np.isfinite(v) else '조회 불가'

@st.cache_data(ttl=4,show_spinner=False)
def tickers():
    return {r['symbol']:r for r in api('/api/v3/market/tickers') if r.get('symbol')}

@st.cache_data(ttl=28,show_spinner=False)
def candles(symbol,interval):
    data=api('/api/v3/market/candles',symbol=symbol,interval=interval,limit='240')
    x=pd.DataFrame([r[:7] for r in data],columns=['ts','open','high','low','close','volume','turnover'])
    x=x.apply(pd.to_numeric,errors='coerce').dropna().sort_values('ts').drop_duplicates('ts')
    return x

def indicators(x):
    x=x.copy(); c=x.close; d=c.diff()
    g=d.clip(lower=0).ewm(alpha=1/14,adjust=False,min_periods=14).mean()
    l=(-d.clip(upper=0)).ewm(alpha=1/14,adjust=False,min_periods=14).mean()
    x['RSI']=100-100/(1+g/l.replace(0,np.nan))
    x.loc[(l==0)&(g>0),'RSI']=100
    x.loc[(l==0)&(g==0),'RSI']=50
    x['EMA20']=c.ewm(span=20,adjust=False).mean()
    x['EMA50']=c.ewm(span=50,adjust=False).mean()
    x['MACD']=c.ewm(span=12,adjust=False).mean()-c.ewm(span=26,adjust=False).mean()
    x['signal']=x.MACD.ewm(span=9,adjust=False).mean()
    x['ATR']=pd.concat([x.high-x.low,(x.high-c.shift()).abs(),(x.low-c.shift()).abs()],axis=1).max(axis=1).ewm(alpha=1/14,adjust=False).mean()
    x['vol_ratio']=x.volume/x.volume.shift().rolling(20).mean().replace(0,np.nan)
    return x

def analyze(symbol):
    result={}; errors=[]
    for name,(interval,seconds) in FRAMES.items():
        try:
            raw=candles(symbol,interval)
            x=raw[raw.ts+seconds*1000<=time.time()*1000]
            if len(x)<60: raise ValueError('봉 데이터 부족')
            x=indicators(x); r=x.iloc[-1]
            score=sum(int(a>b)-int(a<b) for a,b in [(r.close,r.EMA20),(r.EMA20,r.EMA50),(r.MACD,r.signal)])+int(r.RSI>=55)-int(r.RSI<=45)
            result[name]={'score':score,'RSI':r.RSI,'EMA20':r.EMA20,'EMA50':r.EMA50,'MACD':r.MACD,'거래량 배율':r.vol_ratio,'ATR':r.ATR,'지지 참고':x.low.tail(20).min(),'저항 참고':x.high.tail(20).max(),'종가':r.close,'ts':r.ts}
        except Exception as e: errors.append(f'{name}: {e}')
    direction='데이터 부족'; bias=np.nan
    if len(result)==3:
        scores=[result[k]['score'] for k in FRAMES]
        bias=50+10*sum(s*w for s,w in zip(scores,[.25,.35,.4]))
        direction='롱 관심' if all(s>=2 for s in scores) else '숏 관심' if all(s<=-2 for s in scores) else '관망'
    return result,direction,bias,errors

@st.cache_data(ttl=28,show_spinner=False)
def derivatives(symbol):
    vals=[]
    for path,key,mult in [('open-interest','openInterest',1),('current-fund-rate','fundingRate',100)]:
        try:
            d=api('/api/v3/market/'+path,symbol=symbol)
            vals.append(num(d[0].get(key))*mult if d else np.nan)
        except Exception: vals.append(np.nan)
    return vals

st.title('📈 CRYPTO AI SIGNAL V2.1')
st.caption('Bitget USDT 선물 | 15분 · 1시간 · 4시간 | 자동매매 없음')
with st.sidebar:
    auto=st.toggle('자동 갱신',value=True)
    selected=st.selectbox('분석 종목',COINS)
    chart_tf=st.selectbox('차트 시간봉',list(FRAMES))
    if st.button('새로고침'):
        st.cache_data.clear(); st.rerun()
    if st.button('로그아웃'):
        st.session_state.authenticated=False; st.rerun()
symbol=selected+'USDT'
if not hasattr(st,'fragment'):
    st.error('Streamlit 1.37 이상이 필요합니다. requirements.txt를 업데이트하세요.')
    st.stop()

@st.fragment(run_every=5 if auto else None)
def live():
    try:
        data=tickers()
        st.subheader('실시간 시세 (5초 조회)')
        for col,coin in zip(st.columns(3),['BTC','XRP','ETH']):
            t=data.get(coin+'USDT',{})
            col.metric(coin,fmt(num(t.get('lastPrice') or t.get('lastPr') or t.get('last'))))
        t=data.get(symbol,{})
        st.metric(symbol,fmt(num(t.get('lastPrice') or t.get('lastPr') or t.get('last'))))
        st.caption('조회 시각 KST '+datetime.now(KST).strftime('%Y-%m-%d %H:%M:%S'))
    except Exception as e: st.error(f'시세 조회 실패: {e}')
live()

@st.fragment(run_every=30 if auto else None)
def technical():
    st.subheader(symbol+' 상세 분석')
    result,direction,bias,errors=analyze(symbol)
    oi,funding=derivatives(symbol)
    a,b=st.columns(2); a.metric('OI',fmt(oi)); b.metric('펀딩비',fmt(funding)+'%' if np.isfinite(funding) else '조회 불가')
    st.write('종합 판단: **'+direction+'** · 방향성 지수 '+fmt(bias))
    table=[]
    for k,r in result.items():
        table.append({'시간봉':k,'방향':'롱 우세' if r['score']>=2 else '숏 우세' if r['score']<=-2 else '중립',**{c:round(float(r[c]),6) for c in ['RSI','EMA20','EMA50','MACD','거래량 배율','지지 참고','저항 참고']}})
    if table: st.dataframe(pd.DataFrame(table),hide_index=True,use_container_width=True)
    for e in errors: st.warning(e)
    try:
        import plotly.graph_objects as go
        raw=indicators(candles(symbol,FRAMES[chart_tf][0])).tail(100)
        ts=pd.to_datetime(raw.ts,unit='ms',utc=True).dt.tz_convert(KST)
        fig=go.Figure(go.Candlestick(x=ts,open=raw.open,high=raw.high,low=raw.low,close=raw.close,name='가격'))
        for k in ['EMA20','EMA50']: fig.add_scatter(x=ts,y=raw[k],name=k,mode='lines')
        fig.update_layout(height=360,margin=dict(l=5,r=5,t=10,b=5),xaxis_rangeslider_visible=False)
        st.plotly_chart(fig,use_container_width=True)
    except ImportError:
        raw=candles(symbol,FRAMES[chart_tf][0]).tail(100).copy()
        raw.index=pd.to_datetime(raw.ts,unit='ms',utc=True).dt.tz_convert(KST)
        st.line_chart(raw.close); st.caption('캔들 차트는 plotly 설치 필요')
    except Exception as e: st.warning(f'차트 조회 실패: {e}')
    if direction in ['롱 관심','숏 관심']:
        r=result['15분']; p=r['종가']; atr=r['ATR']; long=direction=='롱 관심'
        stop=min(p-1.5*atr,r['지지 참고']) if long else max(p+1.5*atr,r['저항 참고'])
        risk=abs(p-stop); sign=1 if long else -1
        targets=[p+sign*risk*1.5,p+sign*risk*2.5]
        if risk>0 and min(p,stop,*targets)>0:
            st.subheader('가격 시나리오 (완료된 15분봉 기준)')
            st.write({'진입 참고':fmt(p),'손절 참고':fmt(stop),'1차 목표':fmt(targets[0]),'2차 목표':fmt(targets[1])})
            st.caption(f'손절 거리 {risk/p*100:.2f}% · 수수료 및 슬리피지 미반영')
    else: st.info('시간봉 방향 불일치 또는 데이터 부족: 진입 시나리오 보류')
    st.caption('분석 갱신 KST '+datetime.now(KST).strftime('%H:%M:%S')+' · 완료된 봉 기준')
technical()

st.subheader('주요 코인 스캔')
scan=st.multiselect('스캔 종목',COINS,default=['BTC','XRP','ETH','SOL','SUI'])
if st.button('스캔 실행'):
    output=[]
    for coin in scan:
        with st.spinner(coin+' 분석 중'):
            _,direction,bias,errors=analyze(coin+'USDT')
            output.append({'코인':coin,'신호':direction,'방향성':bias,'오류':'; '.join(errors)})
    st.session_state.scan_output=output
    st.session_state.scan_time=datetime.now(KST).strftime('%Y-%m-%d %H:%M:%S')
if 'scan_output' in st.session_state:
    st.caption('스캔 시각 KST '+st.session_state.scan_time)
    st.dataframe(pd.DataFrame(st.session_state.scan_output),hide_index=True)
st.caption('방향성 지수는 검증된 확률이 아닙니다. 화면이 열려 있을 때만 자동 갱신됩니다. OI 증감 및 외부 알림은 미구현입니다. 레버리지 거래는 손절 전에 청산될 수 있습니다.')
