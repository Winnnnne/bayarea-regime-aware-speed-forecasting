import sys, json, urllib.parse, urllib.request
def q(query, rows=3):
    u='https://api.crossref.org/works?rows=%d&select=title,container-title,volume,issue,page,DOI,issued,type,author&query.bibliographic=%s'%(rows,urllib.parse.quote(query))
    r=json.load(urllib.request.urlopen(urllib.request.Request(u,headers={'User-Agent':'refcheck/1.0'}),timeout=30))
    for it in r['message']['items']:
        a=', '.join(x.get('family','') for x in it.get('author',[])[:4])
        print(' -',it['title'][0][:90],'|',(it.get('container-title') or [''])[0][:70],'|v',it.get('volume'),'i',it.get('issue'),'p',it.get('page'),'|',it['issued']['date-parts'][0][0],'|',it['DOI'],'|',a)
for line in sys.stdin:
    line=line.strip()
    if line: print('##',line); 
    if line:
        try: q(line)
        except Exception as e: print('ERR',e)
