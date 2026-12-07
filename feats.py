import re
ENT = {'amp':'&','lt':'<','gt':'>','quot':'"','apos':"'",'nbsp':' '}
def clean(t):
    t = re.sub(r'&#(\d+);', lambda m: chr(int(m.group(1))) if int(m.group(1)) < 0x110000 else ' ', t)
    t = re.sub(r'&([a-z]+);', lambda m: ENT.get(m.group(1), ' '), t)
    t = t.lower()
    t = re.sub(r'https?://\S+|www\.\S+', ' url ', t)
    t = re.sub(r'@\w+', ' user ', t)
    t = re.sub(r"[^a-z0-9'\s]", ' ', t)
    t = t.replace("'", '')
    t = re.sub(r'\brt\b', ' ', t)
    return t.split()
def words(t):
    tk = clean(t)
    return tk + [tk[i] + ' ' + tk[i+1] for i in range(len(tk)-1)]
def chars(t):
    out = []
    for w in clean(t):
        w = ' ' + w + ' '
        L = len(w)
        for n in range(2, 6):
            if L < n:
                if n == 2: pass
                break
            for i in range(L - n + 1):
                out.append(w[i:i+n])
    return out
