import urllib.request, json, time
from pathlib import Path

HERE = Path(__file__).resolve().parent

hours = ['0800','0900','1000','1100','1200','1300','1400','1500','1600','1700','1800']
params = ['wstar','hbl','hglider','sfcshf','sfctemp','sfcdewpt','blwindspd','blwinddir','zsfclcl','stars']
days = [('', 'day0'), ('+1', 'day1')]

IX0, IX1 = 198, 265
IY0, IY1 = 60, 127

out = {'ix0': IX0, 'ix1': IX1, 'iy0': IY0, 'iy1': IY1, 'dates': {}, 'data': {'day0': {}, 'day1': {}}}
opener = urllib.request.build_opener()
opener.addheaders = [('User-Agent', 'Mozilla/5.0 CambridgeRaspViewer/1.0'), ('Connection', 'keep-alive')]

ok = 0
fails_in_a_row = 0
t0 = time.time()
for d_code, d_key in days:
    for hr in hours:
        out['data'][d_key][hr] = {}
        for p in params:
            url = f'https://cdn19.mrsap.org/UK2{d_code}/FCST/{p}.curr.{hr}lst.d2.data'
            try:
                with opener.open(url, timeout=8) as resp:
                    lines = resp.read().decode('utf-8', errors='ignore').splitlines()
                mult = 1.0
                start = 4
                for i, l in enumerate(lines[:8]):
                    if l.startswith('Day=') and d_key not in out['dates']:
                        ps = l.split()
                        out['dates'][d_key] = f'{ps[1]}-{int(ps[2]):02d}-{int(ps[3]):02d}'
                    if 'Mult=' in l:
                        ps = l.split()
                        for j, tok in enumerate(ps):
                            if tok == 'Mult=' and j+1 < len(ps):
                                mult = float(ps[j+1])
                        start = i + 1
                sub = []
                for row_idx in range(IY0, IY1):
                    vals = lines[start + row_idx].split()[IX0:IX1]
                    sub.append([round(float(v)/mult, 2) if abs(float(v)) < 90000 else None for v in vals])
                out['data'][d_key][hr][p] = sub
                ok += 1
                fails_in_a_row = 0
            except Exception as e:
                fails_in_a_row += 1
                if fails_in_a_row >= 3:
                    # RASP's server is not answering: stop instead of hammering it, and keep the previous file
                    raise SystemExit(f'RASP server not answering after {ok} files ({e}); nothing saved')
            time.sleep(1.0)   # one request a second: this is someone else's free service

with open(HERE / 'cambridge_rasp_uk2.json', 'w') as f:
    json.dump(out, f, separators=(',', ':'))
print(f"Fetched {ok}/{len(days)*len(hours)*len(params)} RASP UK2 Cambridge crops in {time.time()-t0:.1f}s -> dates={out['dates']}")
