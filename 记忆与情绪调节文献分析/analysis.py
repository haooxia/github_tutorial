from pathlib import Path
import json, time, urllib.parse, urllib.request, xml.etree.ElementTree as ET
import numpy as np, pandas as pd, networkx as nx
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer, ENGLISH_STOP_WORDS
from sklearn.decomposition import NMF, TruncatedSVD
from sklearn.metrics import silhouette_score

ROOT=Path(__file__).resolve().parent
RAW=ROOT/'raw'; RAW.mkdir(exist_ok=True)
RESULT=ROOT/'results'; RESULT.mkdir(exist_ok=True)
BASE='https://eutils.ncbi.nlm.nih.gov/entrez/eutils/'
QUERY='("autobiographical memory"[Title/Abstract] OR "autobiographical memories"[Title/Abstract]) AND ("emotion regulation"[Title/Abstract] OR "emotional regulation"[Title/Abstract] OR "regulation of emotion"[Title/Abstract] OR "regulate emotions"[Title/Abstract] OR "mood regulation"[Title/Abstract]) AND english[Language] AND ("2017/01/01"[Date - Publication] : "2026/12/07"[Date - Publication])'
def get(endpoint,params):
    url=BASE+endpoint+'?'+urllib.parse.urlencode(params)
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url,timeout=60) as r: return r.read()
        except Exception:
            if attempt==3: raise
            time.sleep(2**attempt)

def download():
    data=get('esearch.fcgi',dict(db='pubmed',term=QUERY,retmode='json',retmax=10000,tool='memory_topic_analysis'))
    (RAW/'esearch.json').write_bytes(data)
    search=json.loads(data)['esearchresult']; ids=search['idlist']; print('Matches:',search['count'],flush=True)
    if int(search['count'])>len(ids): raise RuntimeError('Search truncated; partition by year')
    for start in range(0,len(ids),100):
        time.sleep(.4)
        blob=get('efetch.fcgi',dict(db='pubmed',id=','.join(ids[start:start+100]),retmode='xml',tool='memory_topic_analysis'))
        (RAW/f'efetch_{start//100+1:03}.xml').write_bytes(blob)
    (RAW/'query.txt').write_text(QUERY+'\n',encoding='utf-8')

def parse():
    records=[]
    for path in sorted(RAW.glob('efetch_*.xml')):
      for a in ET.parse(path).getroot().findall('.//PubmedArticle'):
        pmid=a.findtext('./MedlineCitation/PMID'); art=a.find('./MedlineCitation/Article')
        if art is None: continue
        title=''.join(art.find('ArticleTitle').itertext()) if art.find('ArticleTitle') is not None else ''
        abstract=' '.join(((x.get('Label')+': ') if x.get('Label') else '')+''.join(x.itertext()) for x in art.findall('./Abstract/AbstractText'))
        date=art.find('./Journal/JournalIssue/PubDate'); year=date.findtext('Year') if date is not None else None
        if not year and date is not None: year=(date.findtext('MedlineDate') or '')[:4]
        doi=next((x.text for x in a.findall('.//ArticleId') if x.get('IdType')=='doi'),'')
        if year and year.isdigit(): records.append(dict(pmid=pmid,year=int(year),title=title,abstract=abstract,doi=doi or '',journal=art.findtext('./Journal/Title') or '',url='https://pubmed.ncbi.nlm.nih.gov/'+pmid+'/'))
    df=pd.DataFrame(records).drop_duplicates('pmid'); df.to_csv(ROOT/'papers_all.csv',index=False,encoding='utf-8-sig')
    return df[(df.abstract.str.len()>0)&df.year.between(2017,2026)].copy()

def analyze(df):
    stop=set(ENGLISH_STOP_WORDS)|{'autobiographical','memory','memories','emotion','emotional','regulation','study','studies','results','participants','using','used','research','findings','conclusions','background','methods','aim','conclusion','objective','abstract','doi','copyright','rights','reserved'}
    vec=TfidfVectorizer(stop_words=sorted(stop),min_df=2,max_df=.85,ngram_range=(1,2),max_features=2500,token_pattern=r'(?u)\b[a-zA-Z][a-zA-Z-]{2,}\b')
    X=vec.fit_transform((df.title+' '+df.abstract).tolist()); model=NMF(n_components=5,init='nndsvda',random_state=42,max_iter=1000); W=model.fit_transform(X); H=model.components_; terms=vec.get_feature_names_out(); labels=W.argmax(axis=1)
    df['topic']=labels+1
    for i in range(5): df[f'topic_{i+1}_weight']=W[:,i]
    df.to_csv(RESULT/'papers_topics.csv',index=False,encoding='utf-8-sig')
    top={str(i+1):[str(terms[x]) for x in H[i].argsort()[-12:][::-1]] for i in range(5)}
    (RESULT/'topic_keywords.json').write_text(json.dumps(top,indent=2,ensure_ascii=False),encoding='utf-8')
    weights=pd.DataFrame(W,columns=[f'T{i+1}' for i in range(5)]); weights['year']=df.year.to_numpy(); annual=weights.groupby('year').mean().reindex(range(2017,2027)); annual.to_csv(RESULT/'annual_mean_weights.csv',encoding='utf-8-sig')
    counts=df.groupby(['year','topic']).size().unstack(fill_value=0).reindex(index=range(2017,2027),columns=range(1,6),fill_value=0); counts.to_csv(RESULT/'annual_topic_counts.csv',encoding='utf-8-sig')
    xy=TruncatedSVD(n_components=2,random_state=42).fit_transform(X); pd.DataFrame({'pmid':df.pmid,'x':xy[:,0],'y':xy[:,1],'topic':labels+1}).to_csv(RESULT/'projection.csv',index=False,encoding='utf-8-sig')
    plt.style.use('seaborn-v0_8-whitegrid'); fig,ax=plt.subplots(figsize=(9,6));
    for i in range(5):
      mask=labels==i; ax.scatter(xy[mask,0],xy[mask,1],s=30,alpha=.7,label='T'+str(i+1))
    ax.set(title='Paper topics in TF-IDF space',xlabel='SVD component 1',ylabel='SVD component 2'); ax.legend(); fig.tight_layout(); fig.savefig(RESULT/'topic_clusters.png',dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5));
    for i in range(5): ax.plot(annual.index,annual.iloc[:,i],marker='o',label='T'+str(i+1))
    ax.set(title='Mean NMF topic weight by publication year',xlabel='Year (2026 incomplete)',ylabel='Mean topic weight'); ax.legend(ncol=5); fig.tight_layout(); fig.savefig(RESULT/'annual_trends.png',dpi=180); plt.close(fig)
    cv=CountVectorizer(stop_words=sorted(stop),min_df=2,binary=True,token_pattern=r'(?u)\b[a-zA-Z][a-zA-Z-]{2,}\b'); B=cv.fit_transform(df.title+' '+df.abstract); names=cv.get_feature_names_out(); freq=np.asarray(B.sum(axis=0)).ravel(); ids=freq.argsort()[-25:]; C=(B[:,ids].T@B[:,ids]).toarray(); G=nx.Graph()
    for j,idx in enumerate(ids): G.add_node(names[idx],frequency=int(freq[idx]))
    for j in range(len(ids)):
      for k in range(j+1,len(ids)):
        if C[j,k]>=max(3,int(len(df)*.025)): G.add_edge(names[ids[j]],names[ids[k]],weight=int(C[j,k]))
    pd.DataFrame([{'term1':a,'term2':b,'documents':d['weight']} for a,b,d in G.edges(data=True)]).to_csv(RESULT/'keyword_edges.csv',index=False,encoding='utf-8-sig')
    pos=nx.spring_layout(G,seed=42,weight='weight'); fig,ax=plt.subplots(figsize=(11,9)); nx.draw_networkx_edges(G,pos,ax=ax,alpha=.25,width=[d['weight']/8 for _,_,d in G.edges(data=True)]); nx.draw_networkx_nodes(G,pos,ax=ax,node_size=[120+G.nodes[n]['frequency']*12 for n in G],node_color='#79aab1',alpha=.8); nx.draw_networkx_labels(G,pos,ax=ax,font_size=9); ax.set_title('Keyword co-occurrence (same document)'); ax.axis('off'); fig.tight_layout(); fig.savefig(RESULT/'keyword_network.png',dpi=180); plt.close(fig)
    print('N=',len(df),'years=',df.year.value_counts().sort_index().to_dict(),'topics=',df.topic.value_counts().sort_index().to_dict()); print(json.dumps(top,indent=2)); print('annual',annual.round(3).to_string())
    (RESULT/'metrics.json').write_text(json.dumps({'n':len(df),'years':df.year.value_counts().sort_index().to_dict(),'topic_counts':df.topic.value_counts().sort_index().to_dict(),'reconstruction_error':float(model.reconstruction_err_),'silhouette_cosine':float(silhouette_score(X,labels,metric='cosine')) if len(set(labels))>1 else None},ensure_ascii=False,indent=2,default=int),encoding='utf-8')
if __name__=='__main__':
    if not (RAW/'esearch.json').exists(): download()
    analyze(parse())
