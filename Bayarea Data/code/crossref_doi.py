import sys, json, urllib.request, time
for d in sys.argv[1:]:
    try:
        r=json.load(urllib.request.urlopen(urllib.request.Request('https://api.crossref.org/works/'+d,headers={'User-Agent':'refcheck/1.0'}),timeout=30))['message']
        a=', '.join(x.get('family','') for x in r.get('author',[])[:5])
        print(d,'|',r['title'][0][:100],'|',(r.get('container-title') or [''])[0][:60],'| v',r.get('volume'),'i',r.get('issue'),'p',r.get('page') or r.get('article-number'),'|',r['issued']['date-parts'][0][0],'|',a)
    except Exception as e: print(d,'ERR',e)
    time.sleep(1.5)
