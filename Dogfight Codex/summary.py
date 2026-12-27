"""Read a score.py CSV and print per-opponent round and pooled shot statistics."""
import sys,csv,statistics,collections
for path in sys.argv[1:]:
    groups=collections.defaultdict(list)
    with open(path) as f:
        for row in csv.DictReader(f):
            groups[row['enemy']].append(row)
    for enemy,rows in groups.items():
        sums={k:sum(int(r[k]) for r in rows) for k in ['hits_a','hits_b','shots_a','shots_b']}
        w=collections.Counter(r['winner'] for r in rows)
        h=sums['hits_a'];s=sums['shots_a']
        print(enemy,len(rows),'W-L-D',w['0'],w['1'],w['-1'],'hits/shots',h,s,round(100*h/s,2),
              'taken',sums['hits_b'],'median',statistics.median(float(r['seconds']) for r in rows),
              'reasons',dict(collections.Counter(r['reason'] for r in rows)))
