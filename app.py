import hmac
import time
from datetime import datetime, timezone, timedelta
import requests
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title='CRYPTO AI SIGNAL V5.4', page_icon='📈', layout='wide')
KST = timezone(timedelta(hours=9))
BASE = 'https://api.bitget.com'
CATEGORY = 'USDT-FUTURES'
FRAMES = {'5분': ('5m',300), '15분': ('15m', 900), '30분': ('30m', 1800), '1시간': ('1H', 3600), '4시간': ('4H', 14400)}
COINS = ['ETH','ADA']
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
    return f'{v:,.8f}'.rstrip('0').rstrip('.') if np.isfinite(v) else '조회 불가'

@st.cache_data(ttl=0.8,show_spinner=False)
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
    lo=x.RSI.rolling(14).min(); hi=x.RSI.rolling(14).max()
    x['StochK']=(100*(x.RSI-lo)/(hi-lo).replace(0,np.nan)).rolling(3).mean()
    x['StochD']=x.StochK.rolling(3).mean()
    x['Tenkan']=(x.high.rolling(9).max()+x.low.rolling(9).min())/2
    x['Kijun']=(x.high.rolling(26).max()+x.low.rolling(26).min())/2
    x['CloudA']=((x.Tenkan+x.Kijun)/2).shift(26)
    x['CloudB']=((x.high.rolling(52).max()+x.low.rolling(52).min())/2).shift(26)
    up=x.high.diff(); down=-x.low.diff()
    plus=up.where((up>down)&(up>0),0).ewm(alpha=1/14,adjust=False).mean()
    minus=down.where((down>up)&(down>0),0).ewm(alpha=1/14,adjust=False).mean()
    x['ADX']=(100*(plus-minus).abs()/(plus+minus).replace(0,np.nan)).ewm(alpha=1/14,adjust=False,min_periods=14).mean()
    mid=c.rolling(20).mean(); sd=c.rolling(20).std()
    x['BBupper']=mid+2*sd; x['BBlower']=mid-2*sd
    x['prior_high']=x.high.shift().rolling(20).max(); x['prior_low']=x.low.shift().rolling(20).min()
    return x

def ada_filter(d,r,mode):
    if mode=='기존': return True
    if mode=='추세 강화': return bool(r['ADX']>=25)
    if mode=='돌파': return bool(r['ADX']>=20 and (r['종가']>r['prior_high'] if d==1 else r['종가']<r['prior_low']))
    if mode=='복합': return ada_filter(d,r,'눌림목') and ada_filter(d,r,'추세 강화')
    if mode=='눌림목': return bool(r['ADX']>=20 and abs(r['종가']-r['EMA20'])<=r['ATR'] and d*(r['종가']-r['EMA20'])>=0)
    return False

def divergence(x, seconds):
    # A pivot is only known after two subsequent completed candles.
    events=[]
    for col,sign,label in [('low',-1,'상승'),('high',1,'하락')]:
        v=x[col].to_numpy(); r=x.RSI.to_numpy()
        piv=[i for i in range(max(2,len(x)-60),len(x)-2)
             if sign*v[i]>max(sign*v[i-2],sign*v[i-1],sign*v[i+1],sign*v[i+2])]
        for a,b in zip(piv,piv[1:]):
            if b<len(x)-8 or not np.isfinite(r[a]+r[b]): continue
            if sign*(v[b]-v[a])>0 and sign*(r[b]-r[a])<0:
                detected=float(x.ts.iloc[b+2])/1000+seconds
                # Confirmation means a completed close beyond the intervening swing,
                # not a guarantee of a reversal.
                level=float(x.high.iloc[a:b+1].max() if sign==-1 else x.low.iloc[a:b+1].min())
                after=x.iloc[b+2:]
                hit=after[after.close>level] if sign==-1 else after[after.close<level]
                invalid=bool((after.low<v[b]).any() if sign==-1 else (after.high>v[b]).any())
                state='무효' if invalid else '확인' if not hit.empty else '후보'
                events.append(dict(label=label,state=state,detected=detected,level=level,pivot_ts=float(x.ts.iloc[b]),pivot_price=float(v[b]),detected_price=float(x.close.iloc[b+2])))
    return max(events,key=lambda e:e['detected']) if events else None

LONG_COLOR='#DC2626'
SHORT_COLOR='#2563EB'
def signal_color(value):
    if '보류' in str(value): return '#D97706'
    return LONG_COLOR if '롱' in str(value) else SHORT_COLOR if '숏' in str(value) else '#64748B'
def entry_block(result, direction):
    event=result.get('5분',{}).get('event')
    return bool(event and event['state']!='무효' and ((direction.startswith('롱') and event['label']=='하락') or (direction.startswith('숏') and event['label']=='상승')))

def styled_signals(df, column):
    style=df.style
    fn=style.map if hasattr(style,'map') else style.applymap
    return fn(lambda v: 'color: '+signal_color(v)+'; font-weight: bold',subset=[column]).format(precision=2,na_rep='—')

def rules(symbol):
    return {'ADAUSDT':(53,67,1.25,3)}.get(symbol,(52,68,1.15,2))

def quality(d,rsi,vol,symbol):
    low,high,minimum,_=rules(symbol)
    return bool(np.isfinite(rsi) and np.isfinite(vol) and vol>=minimum and (low<=rsi<=high if d==1 else 100-high<=rsi<=100-low))

def swing_filter(d,r,h,wall):
    out=[]
    if not (d*r['score']>=2 and d*h['score']>=1): out.append('방향 불일치')
    if not (d*r['cross']>0 or d*r['stoch_cross']>0): out.append('새 반전 신호 대기')
    if not r['ADX']>=20: out.append('ADX 20 미만')
    if not r['거래량 배율']>=1.1: out.append('거래량 부족')
    if not (48<=r['RSI']<=70 if d==1 else 30<=r['RSI']<=52): out.append('RSI 범위')
    if not (h['종가']>=h['구름 상단'] if d==1 else h['종가']<=h['구름 하단']): out.append('15분 구름대')
    if not d*wall['score']>=0: out.append('30분 역추세')
    return out

def reasons(result,d,symbol,base='5분'):
    if not all(k in result for k in (base,'15분','30분')): return ['데이터 부족']
    out=swing_filter(d,result[base],result['15분'],result['30분'])
    if entry_block(result,'롱 관심' if d==1 else '숏 관심'): out.append('반대 다이버전스')
    return out

def market_state(result):
    a=result.get('1시간',{}).get('score'); b=result.get('4시간',{}).get('score')
    if a is None or b is None: return '데이터 부족'
    return '상승 추세' if min(a,b)>=2 else '하락 추세' if max(a,b)<=-2 else '혼조·횡보 후보'

def scenario(result,direction):
    r=result.get('5분',{})
    if not r or not direction.startswith(('롱','숏')): return None
    return price_plan(1 if direction.startswith('롱') else -1,r['종가'],r['ATR'],0,0)

def price_plan(d,p,atr,support,resistance, risk=.004, reward=.008):
    if not np.isfinite(p) or p<=0: return None
    return p,p*(1-d*risk),[p*(1+d*k) for k in (reward,reward*1.5,reward*2)],p*.999,p*1.001

def analyze(symbol):
    result={}; errors=[]
    for name,(interval,seconds) in FRAMES.items():
        try:
            raw=candles(symbol,interval)
            x=raw[raw.ts+seconds*1000<=time.time()*1000]
            if len(x)<80: raise ValueError('봉 데이터 부족')
            x=indicators(x); r=x.iloc[-1]
            score=sum(int(a>b)-int(a<b) for a,b in [(r.close,r.EMA20),(r.EMA20,r.EMA50),(r.MACD,r.signal)])+int(r.RSI>=55)-int(r.RSI<=45)
            event=divergence(x,seconds)
            result[name]={'cross':int(x.MACD.iloc[-2]<=x.signal.iloc[-2] and r.MACD>r.signal)-int(x.MACD.iloc[-2]>=x.signal.iloc[-2] and r.MACD<r.signal),'stoch_cross':int(x.StochK.iloc[-2]<=x.StochD.iloc[-2] and r.StochK>r.StochD)-int(x.StochK.iloc[-2]>=x.StochD.iloc[-2] and r.StochK<r.StochD),'event':event,'다이버전스':event['label']+' '+event['state'] if event else '없음','score':score,'StochK':r.StochK,'StochD':r.StochD,'구름 상단':max(r.CloudA,r.CloudB),'구름 하단':min(r.CloudA,r.CloudB),'RSI':r.RSI,'EMA20':r.EMA20,'EMA50':r.EMA50,'MACD':r.MACD,'거래량 배율':r.vol_ratio,'ATR':r.ATR,'지지 참고':x.low.tail(20).min(),'저항 참고':x.high.tail(20).max(),'종가':r.close,'ADX':r.ADX,'BBupper':r.BBupper,'BBlower':r.BBlower,'prior_high':r.prior_high,'prior_low':r.prior_low,'ts':r.ts}
        except Exception as e: errors.append(f'{name}: {e}')
    direction='데이터 부족'; bias=np.nan
    if len(result)==len(FRAMES):
        scores=[result[k]['score'] for k in FRAMES]
        bias=50+10*sum(v*w for v,w in zip(scores,[.35,.25,.20,.15,.05]))
        d=1 if scores[0]>=2 else -1 if scores[0]<=-2 else 0
        direction='관망'
        if d:
            direction=('롱' if d==1 else '숏')+(' 진입 대기' if reasons(result,d,symbol) else ' 관심')
    return result,direction,bias,errors

@st.cache_data(ttl=25,show_spinner=False)
def snapshot():
    return {coin:analyze(coin+'USDT') for coin in COINS}

@st.cache_data(ttl=28,show_spinner=False)
def derivatives(symbol):
    vals=[]
    for path,key,mult in [('open-interest','openInterest',1),('current-fund-rate','fundingRate',100)]:
        try:
            d=api('/api/v3/market/'+path,symbol=symbol)
            vals.append(num(d[0].get(key))*mult if d else np.nan)
        except Exception: vals.append(np.nan)
    return vals

@st.cache_data(ttl=30,show_spinner=False)
def long_short(symbol):
    r=requests.get(BASE+'/api/v3/market/futures-account-long-short',params={'symbol':symbol,'period':'5m'},timeout=8)
    r.raise_for_status(); j=r.json()
    if j.get('code')!='00000': raise ValueError(str(j.get('code'))+': '+str(j.get('msg')))
    if not j.get('data'): raise ValueError('API 응답 데이터 없음')
    d=max(j['data'],key=lambda x:num(x.get('ts',0)))
    a,b=num(d.get('longAccountRatio')),num(d.get('shortAccountRatio'))
    if not np.isfinite(a+b) or a<0 or b<0 or a+b<=0: raise ValueError('계정 비율 필드 누락 또는 비정상')
    return f'롱 {100*a/(a+b):.2f}% / 숏 {100*b/(a+b):.2f}%'

st.title('📈 CRYPTO AI SIGNAL V5.4')
st.caption('Bitget USDT 선물 | 5분 · 15분 · 30분 · 1시간 · 4시간 | 자동매매 없음')
with st.sidebar:
    auto=st.toggle('자동 갱신',value=True)
    sound=st.toggle('신호 소리 알림',value=False)
    chart_tf=st.selectbox('차트 시간봉',list(FRAMES))
    if st.button('새로고침'):
        st.cache_data.clear(); st.rerun()
    if st.button('로그아웃'):
        st.session_state.authenticated=False; st.rerun()
selected=st.radio('분석 종목',COINS,horizontal=True)
symbol=selected+'USDT'
if not hasattr(st,'fragment'):
    st.error('Streamlit 1.37 이상이 필요합니다. requirements.txt를 업데이트하세요.')
    st.stop()

@st.fragment(run_every=1 if auto else None)
def live():
    try:
        data=tickers()
        st.subheader('실시간 시세 (1초 조회)')
        cols=st.columns(2)
        for col,coin in zip(cols,COINS):
            t=data.get(coin+'USDT',{})
            col.metric(coin,fmt(num(t.get('lastPrice') or t.get('lastPr') or t.get('last'))))
        st.caption('조회 시각 KST '+datetime.now(KST).strftime('%Y-%m-%d %H:%M:%S'))
    except Exception as e: st.error(f'시세 조회 실패: {e}')
live()

def technical(snap):
    st.subheader(symbol+' 상세 분석')
    result,direction,bias,errors=snap[selected]
    oi,funding=derivatives(symbol)
    a,b=st.columns(2); a.metric('OI',f'{oi:,.2f}' if np.isfinite(oi) else '조회 불가'); b.metric('펀딩비',fmt(funding)+'%' if np.isfinite(funding) else '조회 불가')
    hist=st.session_state.setdefault('oi_history',{}).setdefault(symbol,[])
    now=time.time()
    if np.isfinite(oi) and oi>0 and (not hist or now-hist[-1][0]>=25):
        hist.append((now,oi,funding))
    hist[:]=[v for v in hist if now-v[0]<=3900]
    for minutes in (15,30,60):
        candidates=[v for v in hist if abs(v[0]-(now-minutes*60))<=45]
        old=min(candidates,key=lambda v:abs(v[0]-(now-minutes*60))) if candidates else None
        st.write(f'OI {minutes}분 변화: '+(f'{(oi/old[1]-1)*100:+.3f}%' if old and np.isfinite(oi) else '기록 수집 중'))
    if len(hist)>1 and np.isfinite(funding) and np.isfinite(hist[-2][2]):
        st.caption(f'펀딩비 직전 기록 대비 {funding-hist[-2][2]:+.5f}%p')
    try:
        ratio=long_short(symbol)
        long_pct=float(ratio.split(' / ')[0].split()[1].rstrip('%'))
        if long_pct>=80 or long_pct<=20: st.warning('계정 비율 쏠림 경고 (80% 기준, 반전 보장 없음)')
        st.markdown('롱/숏 계정 비율: <span style="color:#DC2626">'+ratio.split(' / ')[0]+'</span> / <span style="color:#2563EB">'+ratio.split(' / ')[1]+'</span>',unsafe_allow_html=True)
    except Exception as e:
        st.caption(f'롱/숏 비율 조회 불가: {e}')
    try:
        raw=candles(symbol,'15m'); closed=raw[raw.ts+900000<=now*1000]
        change=(closed.close.iloc[-1]/closed.close.iloc[-2]-1)*100
        if abs(change)>=1: st.warning(f'15분봉 급변: {change:+.2f}%')
    except Exception: pass
    for name,frame in result.items():
        if frame['거래량 배율']>=2: st.warning(f"{name} 거래량 급증: {frame['거래량 배율']:.2f}배")
    if entry_block(result,direction): st.warning('종합 진입 판단: 신규 진입 보류')
    shown_direction='신규 진입 보류' if entry_block(result,direction) else direction
    st.markdown(f'추세 판단: <strong style="color:{signal_color(shown_direction)}">{shown_direction}</strong> · 방향성 지수 {fmt(bias)}',unsafe_allow_html=True)
    for name,frame in result.items():
        event=frame['event']
        if not event: continue
        if event['state']=='무효':
            st.caption(f"{name} {event['label']} 다이버전스 무효화")
            continue
        age=max(0,int((now-event['detected'])/60))
        stamp=datetime.fromtimestamp(event['detected'],KST).strftime('%m-%d %H:%M')
        bearish=event['label']=='하락'
        fast=result.get('15분',{}).get('score',0)
        slow=result.get('30분',{}).get('score',0)
        aligned=(fast<=-2 and slow<=-2) if bearish else (fast>=2 and slow>=2)
        action=('롱 추격 주의' if bearish else '숏 추격 주의')
        st.warning(f"{name} {event['label']} 다이버전스 {event['state']} | 감지 KST {stamp} ({age}분 전) | {action} | 확인 기준 {fmt(event['level'])} | 15분·30분 방향 {'일치' if aligned else '확인 대기'}")
        st.caption(f"감지 당시 종가 대비 최근 완료봉 변화: {(frame['종가']/event['detected_price']-1)*100:+.2f}%")
    st.caption('후보는 피벗 2개와 RSI 비교, 확인은 이후 완료봉의 중간 스윙 돌파 기준입니다. 반전 보장이 아닙니다.')
    table=[]
    for k,r in result.items():
        table.append({'시간봉':k,'다이버전스':r['다이버전스'],'방향':'롱 우세' if r['score']>=2 else '숏 우세' if r['score']<=-2 else '중립',**{c:round(float(r[c]),6) for c in ['RSI','ADX','BBupper','BBlower','StochK','StochD','EMA20','EMA50','MACD','구름 상단','구름 하단','거래량 배율','지지 참고','저항 참고']}})
    if table: st.dataframe(styled_signals(pd.DataFrame(table),"방향"),hide_index=True,use_container_width=True)
    for e in errors: st.warning(e)
    try:
        import plotly.graph_objects as go
        raw=indicators(candles(symbol,FRAMES[chart_tf][0])).tail(100)
        ts=pd.to_datetime(raw.ts,unit='ms',utc=True).dt.tz_convert(KST)
        fig=go.Figure(go.Candlestick(x=ts,open=raw.open,high=raw.high,low=raw.low,close=raw.close,name='가격',increasing_line_color=LONG_COLOR,increasing_fillcolor=LONG_COLOR,decreasing_line_color=SHORT_COLOR,decreasing_fillcolor=SHORT_COLOR))
        for k in ['EMA20','EMA50','CloudA','CloudB']: fig.add_scatter(x=ts,y=raw[k],name=k,mode='lines')
        event=result.get(chart_tf,{}).get('event')
        if event and event['state']!='무효':
            fig.add_scatter(x=[pd.to_datetime(event['pivot_ts'],unit='ms',utc=True).tz_convert(KST)],y=[event['pivot_price']],mode='markers+text',text=[event['label']+' '+event['state']],textposition='top center',marker=dict(size=15,symbol='triangle-up' if event['label']=='상승' else 'triangle-down',color=LONG_COLOR if event['label']=='상승' else SHORT_COLOR),name='다이버전스 피벗')
        fig.update_layout(height=360,margin=dict(l=5,r=5,t=10,b=5),xaxis_rangeslider_visible=False)
        st.plotly_chart(fig,use_container_width=True)
    except ImportError:
        raw=candles(symbol,FRAMES[chart_tf][0]).tail(100).copy()
        raw.index=pd.to_datetime(raw.ts,unit='ms',utc=True).dt.tz_convert(KST)
        st.line_chart(raw.close); st.caption('캔들 차트는 plotly 설치 필요')
    except Exception as e: st.warning(f'차트 조회 실패: {e}')
    opposite=result.get('5분',{}).get('event')
    blocked=entry_block(result,direction)
    if blocked: st.warning('5분봉 반대 다이버전스: 신규 진입 시나리오 보류')
    if direction.startswith(('롱','숏')) and '5분' in result:
        r=result['5분']; d=1 if direction.startswith('롱') else -1
        pending=reasons(result,d,symbol)
        st.write('시장 상태: '+market_state(result))
        if pending: st.info('진입 대기 사유: '+ ' / '.join(pending))
        plan=scenario(result,direction)
        if plan:
            p,stop,targets,lo,hi=plan
            st.subheader('조건부 예상 가격 (진입 대기)' if pending else '추천 진입 · 손절 · 익절 가격 (USDT)')
            st.caption('다음 5분봉 종료 시 재평가: '+pd.to_datetime(r['ts']+600000,unit='ms',utc=True).tz_convert(KST).strftime('%H:%M KST'))
            st.markdown(f'<strong style="color:{signal_color(direction)}">{direction}</strong>',unsafe_allow_html=True)
            st.table(pd.DataFrame({'항목':['추천 진입가','진입 구간','손절가','1차 익절','2차 익절','3차 익절','지지선','저항선'],'가격':[fmt(p),fmt(lo)+' ~ '+fmt(hi),fmt(stop),*[fmt(t) for t in targets],fmt(r['지지 참고']),fmt(r['저항 참고'])]}))
            st.caption(f'손절 거리 {abs(p-stop)/p*100:.2f}% · 목표 손익비 1:1.25 / 1:2 / 1:3 (비용 전)')
            try:
                t=tickers().get(symbol,{})
                current=num(t.get('lastPrice') or t.get('lastPr') or t.get('last'))
                if not np.isfinite(current): st.warning('현재가 확인 불가: 진입 보류')
                elif pending: st.info('조건 미충족: 현재 가격과 관계없이 진입 대기')
                elif lo<=current<=hi: st.success('현재가 진입 구간 내 · 체결 보장 없음')
                else: st.warning('진입 구간 이탈 · 추격 진입 보류')
            except Exception: st.warning('현재가 확인 불가: 진입 보류')
        else: st.warning('손절 거리 과다 또는 가격 데이터 부족: 진입 보류')
    elif not blocked: st.info('시간봉 방향 불일치 또는 데이터 부족: 진입 시나리오 보류')
    st.caption('분석 갱신 KST '+datetime.now(KST).strftime('%H:%M:%S')+' · 완료된 봉 기준')
def scan_all(snap):
    st.subheader('주요 코인 자동 스캔')
    output=[]
    for coin in COINS:
        frames,direction,bias,errors=snap[coin]
        event=frames.get('5분',{}).get('event')
        plan=scenario(frames,direction)
        pending=reasons(frames,1 if direction.startswith('롱') else -1,coin+'USDT') if direction.startswith(('롱','숏')) else []
        if entry_block(frames,direction): direction='롱 진입 대기' if direction.startswith('롱') else '숏 진입 대기'
        if direction in ('롱 관심','숏 관심') and not plan: direction='신규 진입 보류'
        output.append({'대기 사유':' / '.join(pending) or ('가격 계획 불가' if not plan else '—'),'시장':market_state(frames),'진입가':fmt(plan[0]) if plan else '—','손절가':fmt(plan[1]) if plan else '—','1차 익절':fmt(plan[2][0]) if plan else '—','코인':coin,'신호':direction,'방향성':bias,'5분 다이버전스':event['label']+' '+event['state'] if event else '없음','오류':'; '.join(errors)})
        # Collect OI history for both coins, even when not selected.
        oi,funding=derivatives(coin+'USDT'); now=time.time()
        hist=st.session_state.setdefault('oi_history',{}).setdefault(coin+'USDT',[])
        if np.isfinite(oi) and oi>0 and (not hist or now-hist[-1][0]>=25): hist.append((now,oi,funding))
        hist[:]=[v for v in hist if now-v[0]<=3900]
    st.dataframe(styled_signals(pd.DataFrame(output)[['코인','신호','진입가','손절가','1차 익절','방향성','5분 다이버전스','시장','대기 사유','오류']],'신호'),hide_index=True)
    st.caption('대기 상태의 가격은 조건부 예상값이며 진입 허가가 아닙니다.')
    st.caption('스캔 KST '+datetime.now(KST).strftime('%H:%M:%S'))
    signals={r['코인']:r['신호'] for r in output}
    old=st.session_state.get('scan_signals',{})
    changed=[k for k,v in signals.items() if v in ('롱 관심','숏 관심') and old.get(k)!=v]
    st.session_state.scan_signals=signals
    if sound and changed:
        import io,wave
        buf=io.BytesIO()
        with wave.open(buf,'wb') as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
            w.writeframes((np.sin(2*np.pi*880*np.arange(6400)/16000)*9000).astype('<i2').tobytes())
        st.audio(buf.getvalue(),format='audio/wav',autoplay=True)
        st.warning('새 관심 신호: '+', '.join(changed))
@st.fragment(run_every=30 if auto else None)
def combined():
    snap=snapshot()
    technical(snap)
    scan_all(snap)
combined()
st.caption('소리 자동재생은 브라우저 설정에 따라 차단될 수 있습니다. OI는 앱 세션 기록이며 과거 데이터는 소급하지 않습니다. 방향성 지수는 확률이 아닙니다. 외부 알림은 미구현입니다.')

@st.cache_data(ttl=3600,show_spinner=False)
def historical(sym, interval, sec, start, end):
    rows=[]; step=sec*1000; cursor=end
    while cursor>start:
        left=max(start,cursor-100*step)
        data=api('/api/v3/market/history-candles',symbol=sym,interval=interval,startTime=str(left),endTime=str(cursor),limit='100')
        rows.extend(r[:7] for r in data)
        cursor=left
        time.sleep(.08)
    x=pd.DataFrame(rows,columns=['ts','open','high','low','close','volume','turnover']).apply(pd.to_numeric,errors='coerce').dropna().sort_values('ts').drop_duplicates('ts')
    x=x[(x.ts>=start)&(x.ts+step<=end)].reset_index(drop=True)
    expected=np.arange(start,end,step)
    if not np.array_equal(x.ts.to_numpy(),expected):
        raise ValueError(f'{interval}: 과거 데이터 누락 ({len(x)}/{len(expected)}봉). 결과 산출 중단')
    return x

TEST_BASES = {'5분': ('5m',300), **FRAMES}
def test_frames(base):
    return {base: TEST_BASES[base], **FRAMES}

@st.cache_data(ttl=3600,show_spinner=False)
def load_test_frames(sym,days,end,base="15분"):
    frames={}
    start=end-days*86400000
    for name,(interval,seconds) in test_frames(base).items():
        step=seconds*1000
        frames[name]=indicators(historical(sym,interval,seconds,(start//step-240)*step,end//step*step))
    return frames

def backtest(sym, fee, slip, days, end, mode="기존", frames=None, exit_mode="1차 전량", trail_atr=2., first_weight=.3, base="15분", risk=.004, reward=.008):
    specs=test_frames(base)
    step=specs[base][1]*1000
    test_start=end-days*86400000
    if frames is None:
        frames=load_test_frames(sym,days,end,base)
    times={k:v.ts.to_numpy()+specs[k][1]*1000 for k,v in frames.items()}
    event_cache={}
    score_arrays={}
    for name,z in frames.items():
        score_arrays[name]=sum((z[a]>z[b]).astype(int)-(z[a]<z[b]).astype(int) for a,b in [('close','EMA20'),('EMA20','EMA50'),('MACD','signal')])+(z.RSI>=55).astype(int)-(z.RSI<=45).astype(int)
    x=frames[base]; trades=[]; pos=None; last_signal=None; last_exit=-100
    for i in range(max(80,int(np.searchsorted(x.ts.to_numpy(),test_start))-1),len(x)-1):
        r=x.iloc[i]; nxt=x.iloc[i+1]; end=r.ts+step
        scores=[]; event=None
        for name,(_,sec) in FRAMES.items():
            j=int(np.searchsorted(times[name],end,side="right"))
            if j<80: break
            scores.append(int(score_arrays[name].iloc[j-1]))
        j=int(np.searchsorted(times[base],end,side='right'))
        if j>=80:
            if j not in event_cache: event_cache[j]=divergence(frames[base].iloc[max(0,j-240):j],specs[base][1])
            event=event_cache[j]
        direction=0
        if len(scores)==len(FRAMES):
            def pack(name):
                j=int(np.searchsorted(times[name],end,side='right'))-1
                z=frames[name]; v=z.iloc[j]; prev=z.iloc[j-1]
                return {'score':int(score_arrays[name].iloc[j]),'cross':int(prev.MACD<=prev.signal and v.MACD>v.signal)-int(prev.MACD>=prev.signal and v.MACD<v.signal),'stoch_cross':int(prev.StochK<=prev.StochD and v.StochK>v.StochD)-int(prev.StochK>=prev.StochD and v.StochK<v.StochD),'ADX':v.ADX,'거래량 배율':v.vol_ratio,'RSI':v.RSI,'종가':v.close,'구름 상단':max(v.CloudA,v.CloudB),'구름 하단':min(v.CloudA,v.CloudB)}
            rr,hh,ww=pack(base),pack('15분'),pack('30분')
            for d in (1,-1):
                if not swing_filter(d,rr,hh,ww): direction=d; break
        if sym=='ADAUSDT' and direction and not ada_filter(direction,{'ADX':r.ADX,'종가':r.close,'EMA20':r.EMA20,'ATR':r.ATR,'prior_high':r.prior_high,'prior_low':r.prior_low},mode): direction=0
        if sym=='ADAUSDT' and mode in ['밴드 반등','RSI 반전','MACD 전환','MACD+RSI','MACD+거래량','MACD+ADX']:
            prev=x.iloc[i-1]; direction=0
            if len(scores)==len(FRAMES):
                for side in (1,-1):
                    if side*scores[4]<0: continue
                    if mode=='밴드 반등': hit=(prev.close<prev.BBlower and r.close>=r.BBlower) if side==1 else (prev.close>prev.BBupper and r.close<=r.BBupper)
                    elif mode=='RSI 반전': hit=(prev.RSI<30<=r.RSI) if side==1 else (prev.RSI>70>=r.RSI)
                    else: hit=side*(prev.MACD-prev.signal)<=0 and side*(r.MACD-r.signal)>0
                    if mode=='MACD+RSI': hit=hit and (50<=r.RSI<=70 if side==1 else 30<=r.RSI<=50)
                    if mode=='MACD+거래량': hit=hit and r.vol_ratio>=1.25
                    if mode=='MACD+ADX': hit=hit and r.ADX>=25
                    if hit and r.vol_ratio>=1: direction=side; break
        if event and event['state']!='무효' and ((direction==1 and event['label']=='하락') or (direction==-1 and event['label']=='상승')): direction=0
        if pos is None and direction and i-last_exit>=3:
            plan=price_plan(direction,r.close,r.ATR,x.low.iloc[i-19:i+1].min(),x.high.iloc[i-19:i+1].max(),risk,reward)
            if plan:
                ref,stop,targets,lo,hi=plan
                p=float(nxt.open)*(1+direction*slip)
                if lo<=p<=hi and direction*(p-stop)>0 and direction*(targets[0]-p)>0:
                    chosen_exit=('2차 전량' if direction*scores[3]>=3 and direction*scores[4]>=3 and r.ADX>=25 else '1차 전량') if exit_mode=='시장 적응' else exit_mode
                    pos=(direction,p,stop,targets[0],nxt.ts) if chosen_exit=="1차 전량" else {"d":direction,"p":p,"stop":stop,"initial":stop,"targets":targets,"ts":nxt.ts,"remaining":1.0,"ret":0.0,"stage":0,"atr":float(r.ATR),"exit_mode":chosen_exit}
        last_signal=direction
        if isinstance(pos,dict):
            q=pos; d=q['d']; p=q['p']; stop=q['stop']; active_exit=q['exit_mode']
            def fill(price,weight):
                actual=price*(1-d*slip)
                q['ret']+=weight*(d*(actual-p)/p-fee*(1+actual/p))
                q['remaining']-=weight
                return actual
            reason=None; actual=None
            if (nxt.low<=stop if d==1 else nxt.high>=stop):
                actual=fill(min(stop,nxt.open) if d==1 else max(stop,nxt.open),q['remaining']); reason='손절/추적 종료'
            elif active_exit=='추세 반전' and q['stage'] and d*(r.MACD-r.signal)<0:
                actual=fill(nxt.open,q['remaining']); reason='추세 반전'
            else:
                levels=[q['targets'][1]] if active_exit=='2차 전량' else [q['targets'][2]] if active_exit=='3차 전량' else q['targets'][:1] if active_exit in ('추적 손절','추세 반전') else q['targets']
                weights=[1.] if active_exit in ('2차 전량','3차 전량') else [first_weight] if active_exit in ('추적 손절','추세 반전') else [.3,.3,.4]
                while q['stage']<len(levels):
                    k=q['stage']; target=levels[k]
                    if not (nxt.high>=target if d==1 else nxt.low<=target): break
                    actual=fill(target,min(weights[k],q['remaining'])); q['stage']+=1
                    if q['remaining']<1e-9: reason='목표'; break
                if not reason and q['stage']:
                    # New stops apply only from the next candle; no intrabar lookahead.
                    be=p*(d+fee)/(d-fee)/(1-d*slip)
                    candidate=be
                    if active_exit=='추적 손절': candidate=max(be,nxt.high-trail_atr*q['atr']) if d==1 else min(be,nxt.low+trail_atr*q['atr'])
                    q['stop']=max(stop,candidate) if d==1 else min(stop,candidate)
            if reason:
                trades.append({'진입 KST':pd.to_datetime(q['ts'],unit='ms',utc=True).tz_convert(KST).strftime('%m-%d %H:%M'),'방향':'롱' if d==1 else '숏','진입가':p,'손절가':q['initial'],'1차 목표가':q['targets'][0],'청산가(모의 종료)':actual,'순손익(%)':q['ret']*100,'종료':reason})
                pos=None; last_exit=i
        elif pos:
            d,p,stop,target,entry_ts=pos
            hit_stop=nxt.low<=stop if d==1 else nxt.high>=stop
            hit_target=nxt.high>=target if d==1 else nxt.low<=target
            if hit_stop or hit_target:
                exit_price=(min(stop,nxt.open) if d==1 else max(stop,nxt.open)) if hit_stop else target
                exit_price*=1-d*slip
                ret=d*(exit_price-p)/p-fee*(1+exit_price/p)
                trades.append({'진입 KST':pd.to_datetime(entry_ts,unit='ms',utc=True).tz_convert(KST).strftime('%m-%d %H:%M'),'방향':'롱' if d==1 else '숏','진입가':p,'손절가':stop,'1차 목표가':target,'청산가(모의 종료)':exit_price,'순손익(%)':ret*100,'종료':'손절' if hit_stop else '목표'})
                pos=None; last_exit=i
    return pd.DataFrame(trades),pos is not None,int((x.ts>=test_start).sum())

st.subheader('과거 신호 백테스트 V5.4')
st.caption('선택 시간봉 완료봉 기준 1·7·30일. 단기 전략: 선택 봉 및 15분·30분 방향 필터, 손절 0.4%, 목표 0.8/1.2/1.6% · 신규 반전 및 추세 필터 · 종료 후 3봉 간격. 실시간은 5분봉 기준. 초기 지표용 과거 봉 별도 조회. 다음 봉 시가가 추천 구간 안일 때만 진입 (슬리피지 포함), 1차 목표 전량 종료, 동일 봉 손절·목표 도달 시 손절 우선. 펀딩비·레버리지·강제청산 미반영. 미종료 거래 제외. 장기 조회는 수 분 이상 걸릴 수 있습니다.')
days=st.selectbox('검증 기간 (일)',[1,7,30],index=1)
base=st.selectbox('백테스트 진입 시간봉',['5분','15분','30분','1시간'],index=0)
base_sec=TEST_BASES[base][1]
coins=st.multiselect('검증 종목',COINS,default=COINS,key='coins48')
fee=st.number_input('편도 수수료 (%)',0.0,1.0,0.06,0.01,key='bt_fee')
slip=st.number_input('편도 슬리피지 (%)',0.0,1.0,0.02,0.01,key='bt_slip')
if st.button('백테스트 실행',disabled=not coins):
    end=int(time.time()//base_sec)*base_sec*1000
    st.session_state.pop('bt53',None)
    results={}; errors=[]
    started=time.monotonic()
    bar=st.progress(0)
    status=st.empty()
    for i,coin in enumerate(coins):
        status.info(f'{i+1}/{len(coins)} {coin} 검증 중 · '+(f'예상 남은 시간 {(time.monotonic()-started)/i*(len(coins)-i):.0f}초' if i else '예상 시간 계산 대기'))
        with st.spinner(f'{coin} 과거 데이터 수집 및 검증 중'):
            try: results[coin]=backtest(coin+'USDT',fee/100,slip/100,days,end,base=base)
            except Exception as e: errors.append(f'{coin}: {e}')
        bar.progress((i+1)/len(coins))
    status.success(f'검증 종료: 성공 {len(results)} / 실패 {len(errors)} · {time.monotonic()-started:.0f}초')
    st.session_state['bt53']=(results,errors,days,fee,slip,end,base)
if 'bt53' in st.session_state:
    results,errors,d,f,s,end,b=st.session_state['bt53']
    if (d,f,s,b,set(results)|{e.split(':')[0] for e in errors}) != (days,fee,slip,base,set(coins)):
        st.warning('아래는 이전 실행 결과입니다. 현재 설정으로 다시 실행하세요.')
    st.caption(f'{d}일 · {b}봉 | 편도 수수료 {f}% / 슬리피지 {s}% | 종료 {pd.to_datetime(end,unit="ms",utc=True).tz_convert(KST)}')
    for e in errors: st.error(e)
    summary=[]; curves={}
    for coin,(trades,opened,n) in results.items():
        row={'코인':coin,'봉 수':n,'종료 거래':len(trades),'미종료':int(opened)}
        if not trades.empty:
            r=trades['순손익(%)']; curve=np.r_[0,r.cumsum().to_numpy()]; curves[coin]=pd.Series(curve)
            wins=r[r>0]; losses=r[r<0]
            row.update({'승률(%)':100*(r>0).mean(),'순손익 합계(%)':r.sum(),'최대 낙폭(%p)':float((np.maximum.accumulate(curve)-curve).max()),'Profit Factor':wins.sum()/abs(losses.sum()) if len(losses) else np.nan,'평균 손익비':wins.mean()/abs(losses.mean()) if len(wins) and len(losses) else np.nan})
            for side in ['롱','숏']:
                part=trades.loc[trades['방향']==side,'순손익(%)']; row[side+' 승률(%)']=100*(part>0).mean() if len(part) else np.nan
        summary.append(row)
        with st.expander(f'{coin} 거래 상세'):
            st.dataframe(trades,hide_index=True)
            if not trades.empty: st.download_button(f'{coin} CSV 저장',trades.to_csv(index=False).encode('utf-8-sig'),file_name=f'{coin}_backtest.csv',key='csv_'+coin)
    if summary: st.dataframe(pd.DataFrame(summary).round(2),hide_index=True)
    if curves:
        st.caption('거래 순번별 누적 순손익 (고정 명목금액, 비복리). 낙폭은 종료 거래 기준이며 장중 미실현 손실 제외.')
        st.line_chart(pd.DataFrame(curves))
    st.caption('과거 결과는 미래 성과를 보장하지 않습니다. 실제 앱과 지표 초기화 구간 차이가 있을 수 있습니다.')


st.subheader('ADA 실험 전략 비교')
st.caption('기존 실시간 전략은 유지합니다. 아래는 추가 필터 실험이며 자동으로 실시간 전략에 적용하지 않습니다. 동일 기간 비교는 독립 검증이 아닙니다.')
ada_date=st.date_input('ADA 비교 종료일 (한국시간)',value=pd.Timestamp.now(tz=KST).date(),max_value=pd.Timestamp.now(tz=KST).date())
if st.button('ADA 전략 13종 비교 실행'):
    try:
        cutoff=int(time.time()//base_sec)*base_sec*1000 if ada_date==pd.Timestamp.now(tz=KST).date() else int(pd.Timestamp(ada_date,tz=KST).timestamp()*1000)
        with st.spinner('ADA 데이터 수집 및 전략 비교 중'):
            data=load_test_frames('ADAUSDT',days,cutoff,base)
            rows=[]
            for mode,exit_kind in [(m,'1차 전량') for m in ['기존','추세 강화','돌파','눌림목','복합','밴드 반등','RSI 반전','MACD 전환','MACD+RSI','MACD+거래량','MACD+ADX']]+[('MACD 전환','분할 익절'),('MACD 전환','추적 손절')]:
                trades,opened,n=backtest('ADAUSDT',fee/100,slip/100,days,cutoff,mode,data,exit_mode=exit_kind,base=base)
                r=trades['순손익(%)'] if len(trades) else pd.Series(dtype=float)
                curve=np.r_[0,r.cumsum().to_numpy()]
                row={'전략':mode if exit_kind=='1차 전량' else mode+' / '+exit_kind,'거래':len(r),'미종료':int(opened),'승률(%)':100*(r>0).mean() if len(r) else np.nan,'순손익 합계(%)':r.sum(),'최대 낙폭(%p)':(np.maximum.accumulate(curve)-curve).max()}
                for side in ['롱','숏']:
                    part=trades.loc[trades['방향']==side,'순손익(%)'] if len(trades) else r
                    row[side+' 거래']=len(part); row[side+' 승률(%)']=100*(part>0).mean() if len(part) else np.nan; row[side+' 순손익(%)']=part.sum()
                rows.append(row)
            st.session_state['ada_compare52']=(pd.DataFrame(rows),days,fee,slip,cutoff,base)
    except Exception as e: st.error(str(e))
if 'ada_compare52' in st.session_state:
    table,dd,ff,ss,tt,bb=st.session_state['ada_compare52']
    if (dd,ff,ss,bb)!=(days,fee,slip,base): st.warning('이전 실행 결과입니다. 다시 실행하세요.')
    st.caption(f'{dd}일 · {bb}봉 · 편도 비용 {ff}% + {ss}% · 종료 {pd.to_datetime(tt,unit="ms",utc=True).tz_convert(KST)}')
    st.dataframe(table.round(2),hide_index=True)


st.subheader('ETH 익절 전략 18종 비교')
st.caption('시장 적응: 진입 시 1시간·4시간 방향 점수 각각 3 이상(해당 방향), ADX 25 이상이면 2차 전량, 아니면 1차 전량. 진입 조건 동일. 분할 30/30/40%, 추적은 1차 20/30/50% 후 진입 ATR 1.5/2/2.5/3배 거리. 변경 손절은 다음 봉부터 적용. 미종료 거래 전체 제외. 비교 전략은 실시간에 자동 적용되지 않습니다.')
from datetime import timedelta
cutoff_date=st.date_input('비교 종료일 (한국시간 자정, 오늘은 현재 완료봉)',value=pd.Timestamp.now(tz=KST).date(),max_value=pd.Timestamp.now(tz=KST).date())
if st.button('ETH 익절 전략 18종 비교 실행'):
    st.session_state.pop('eth52',None)
    try:
        cutoff=min(int(time.time()//base_sec)*base_sec*1000,int(pd.Timestamp(cutoff_date,tz=KST).timestamp()*1000)) if cutoff_date!=pd.Timestamp.now(tz=KST).date() else int(time.time()//base_sec)*base_sec*1000
        with st.spinner('ETH 전략 비교 중'):
            data=load_test_frames('ETHUSDT',days,cutoff,base); rows=[]
            for mode,atr,weight in [(m,2.,.3) for m in ['1차 전량','2차 전량','3차 전량','분할 익절','추세 반전','시장 적응']]+[('추적 손절',a,w) for a in [1.5,2.,2.5,3.] for w in [.2,.3,.5]]:
                t,opened,n=backtest('ETHUSDT',fee/100,slip/100,days,cutoff,frames=data,exit_mode=mode,trail_atr=atr,first_weight=weight,base=base)
                r=t['순손익(%)'] if len(t) else pd.Series(dtype=float); curve=np.r_[0,r.cumsum().to_numpy()]; losses=r[r<0]; wins=r[r>0]
                rows.append({'전략':f'ATR {atr:g} / {weight:.0%}' if mode=='추적 손절' else mode,'거래':len(r),'미종료':int(opened),'승률(%)':100*(r>0).mean() if len(r) else np.nan,'순손익 합계(%)':r.sum(),'평균 순손익(%)':r.mean(),'최대 낙폭(%p)':(np.maximum.accumulate(curve)-curve).max(),'PF':wins.sum()/abs(losses.sum()) if len(losses) else np.nan})
                for side in ['롱','숏']:
                    part=t.loc[t['방향']==side,'순손익(%)'] if len(t) else r
                    rows[-1][side+' 거래']=len(part); rows[-1][side+' 승률(%)']=100*(part>0).mean() if len(part) else np.nan; rows[-1][side+' 순손익(%)']=part.sum()
            st.session_state['eth52']=(pd.DataFrame(rows),days,fee,slip,cutoff,base)
    except Exception as e: st.error(str(e))
if 'eth52' in st.session_state:
    table,dd,ff,ss,tt,bb=st.session_state['eth52']
    if (dd,ff,ss,bb)!=(days,fee,slip,base): st.warning('이전 실행 결과입니다. 다시 실행하세요.')
    st.caption(f'{dd}일 · {bb}봉 · 편도 비용 {ff}% + {ss}% · 종료 {pd.to_datetime(tt,unit="ms",utc=True).tz_convert(KST)}')
    st.dataframe(table.round(2),hide_index=True)


st.subheader('단기 손절·익절 4종 비교')
st.caption('동일 종료 시각과 진입 조건. 실험용 고정 비율이며 자동 적용하지 않습니다.')
if st.button('손절·익절 4종 비교 실행'):
    rows=[]
    cutoff=int(time.time()//base_sec)*base_sec*1000
    for coin in coins:
        try:
            with st.spinner(coin+' 비교 중'):
                data=load_test_frames(coin+'USDT',days,cutoff,base)
                for risk,reward in [(.004,.005),(.003,.006),(.004,.008),(.005,.012)]:
                    t,o,n=backtest(coin+'USDT',fee/100,slip/100,days,cutoff,frames=data,base=base,risk=risk,reward=reward)
                    r=t['순손익(%)'] if len(t) else pd.Series(dtype=float)
                    c=np.r_[0,r.cumsum().to_numpy()]
                    rows.append({'코인':coin,'손절(%)':risk*100,'익절(%)':reward*100,'거래':len(r),'미종료':int(o),'승률(%)':100*(r>0).mean() if len(r) else np.nan,'순손익 합계(%)':r.sum(),'최대 낙폭(%p)':(np.maximum.accumulate(c)-c).max()})
        except Exception as e: st.error(f'{coin}: {e}')
    st.session_state['swing54']=(pd.DataFrame(rows),days,base,fee,slip,cutoff)
if 'swing54' in st.session_state:
    table,dd,bb,ff,ss,tt=st.session_state['swing54']
    st.caption(f'{dd}일 · {bb}봉 · 비용 {ff}% + {ss}% · 종료 {pd.to_datetime(tt,unit="ms",utc=True).tz_convert(KST)}')
    st.dataframe(table.round(2),hide_index=True)
